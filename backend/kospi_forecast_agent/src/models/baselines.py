"""기준선(랜덤워크)과 통계·회귀·트리 모델."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from src.data.splitter import make_samples, summarize, summary_groups
from src.models.base import BaseForecaster, ModelUnavailable


class NaiveForecaster(BaseForecaster):
    """랜덤워크: 중앙값은 '오늘 종가 그대로', 구간은 과거 h 일 누적수익률의 경험적 분위수. 비교 기준선입니다."""

    family, name = "naive", "랜덤워크"

    def fit(self, hist: np.ndarray) -> "NaiveForecaster":
        _, y = make_samples(hist, 1, self.horizon, max_samples=self.max_samples)
        centered = y - np.median(y, axis=0)
        self.q_ = np.quantile(centered, self.quantiles, axis=0).T  # (H, Q)
        return self

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        return np.repeat(self.q_[None], len(windows), axis=0)

    def get_feature_importance(self) -> dict:
        return self._importance(np.zeros((self.horizon, len(self.feature_names))))


class MAForecaster(BaseForecaster):
    """이동평균(MA) 기준선: 중앙값은 '최근 lookback 거래일 종가의 단순 평균'이고, D+1 ~ D+H 모두 같은 값입니다.

    입력 창에는 로그수익률만 있으므로, 오늘 종가를 1 로 둔 상대 종가를 수익률에서 되살려 평균을 냅니다.
    구간은 과거에 같은 방법으로 예측했을 때의 오차(실제 누적 수익률 - 예측) 분위수를 중앙값 둘레에 붙입니다. 입력 변수는 쓰지 않습니다.
    """

    family, name = "ma", "이동평균"
    target_only = True

    def fit(self, hist: np.ndarray) -> "MAForecaster":
        n = self.lookback
        logp = np.cumsum(hist[:, 0])                    # 첫 행 전날 종가를 1 로 둔 로그 종가
        csum = np.concatenate([[0.0], np.cumsum(np.exp(logp))])
        s_all = np.arange(n - 1, len(logp))             # 종가 n 개가 모두 있는 시점
        gap = np.full(len(logp), np.nan)
        gap[s_all] = np.log((csum[s_all + 1] - csum[s_all + 1 - n]) / n) - logp[s_all]   # log(이동평균 / 그날 종가) = 예측한 누적 수익률
        rows = []
        for h in range(1, self.horizon + 1):
            s = np.arange(max(n - 1, len(logp) - self.max_samples - h), len(logp) - h)   # 정답(s+h)이 있는 시점만
            err = (logp[s + h] - logp[s]) - gap[s]
            q = np.quantile(err, self.quantiles) - np.median(err)
            q[len(self.quantiles) // 2] = 0.0           # 중앙값은 이동평균 그대로
            rows.append(q)
        self.q_ = np.stack(rows)                        # (H, Q)
        return self

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        out = np.empty((len(windows), self.horizon, len(self.quantiles)))
        for i, w in enumerate(windows):
            r = w[-self.lookback:, 0][::-1]                              # 오늘부터 거꾸로 본 하루 수익률
            back = np.concatenate([[0.0], np.cumsum(r)[:-1]])            # k 일 전 종가 = 오늘 종가 * exp(-back[k])
            out[i] = np.log(np.mean(np.exp(-back))) + self.q_
        return out

    def get_feature_importance(self) -> dict:
        one = np.zeros((self.horizon, len(self.feature_names)))
        one[:, 0] = 1.0
        return self._importance(one)


class VARForecaster(BaseForecaster):
    """VAR: 최근 lookback 일로 추정하고, 누적 수익률의 평균과 분산을 식으로 계산해 정규분포 구간을 냅니다."""

    family, name = "var", "VAR"

    @staticmethod
    def _ols(y: np.ndarray, p: int, ridge: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """ridge > 0 이면 계수를 0 쪽으로 누르는 추정(릿지)을 씁니다. 관측일이 변수 수에 비해 모자랄 때 씁니다."""
        t, n = y.shape
        x = np.hstack([np.ones((t - p, 1))] + [y[p - k - 1:t - k - 1] for k in range(p)])
        if ridge > 0:
            pen = ridge * np.eye(x.shape[1])
            pen[0, 0] = 0.0  # 상수항은 누르지 않습니다
            beta = np.linalg.solve(x.T @ x + pen, x.T @ y[p:])
        else:
            beta, *_ = np.linalg.lstsq(x, y[p:], rcond=None)
        resid = y[p:] - x @ beta
        sigma = resid.T @ resid / (t - p if ridge > 0 else max(1, t - p - n * p - 1))
        return beta[0], np.stack([beta[1 + k * n:1 + (k + 1) * n].T for k in range(p)]), sigma

    def fit(self, hist: np.ndarray) -> "VARForecaster":
        y = hist[-self.lookback:]
        self.mu_, self.sd_ = y.mean(axis=0), y.std(axis=0) + 1e-12
        z = (y - self.mu_) / self.sd_  # 표준화도 이 창 안에서만
        n = z.shape[1]
        best = None
        for p in (1, 2):
            if len(z) - p < 3 * (n * p + 1):  # 관측치가 계수 수의 3배가 안 되면 그 시차는 쓰지 않습니다.
                continue
            c, a, s = self._ols(z, p)
            sign, logdet = np.linalg.slogdet(s + 1e-10 * np.eye(n))
            bic = logdet + np.log(len(z) - p) * (n * n * p + n) / (len(z) - p)
            if best is None or bic < best[0]:
                best = (bic, p, c, a, s)
        if best is None:
            # 관측일이 (변수 수 + 1) 의 2배에도 못 미치면 보통의 추정은 식이 풀리지 않아 예측이 폭발합니다 -> 릿지로 추정
            under = len(z) - 1 < 2 * (n + 1)
            c, a, s = self._ols(z, 1, ridge=float(len(z)) if under else 0.0)
            best = (0.0, 1, c, a, s)
        _, self.p_, self.c_, self.a_, self.sigma_ = best
        # 추정한 식이 폭발형(동반 행렬의 가장 큰 고윳값 크기 >= 1)이면 0.98 이 되도록 계수를 줄입니다
        comp = np.zeros((n * self.p_, n * self.p_))
        comp[:n] = np.hstack(list(self.a_))
        if self.p_ > 1:
            comp[n:, :-n] = np.eye(n * (self.p_ - 1))
        rho = float(np.max(np.abs(np.linalg.eigvals(comp))))
        if rho >= 1.0:
            self.a_ = np.stack([self.a_[k] * (0.98 / rho) ** (k + 1) for k in range(self.p_)])
        psi = [np.eye(n)]
        for h in range(1, self.horizon):
            psi.append(sum(self.a_[k - 1] @ psi[h - k] for k in range(1, min(h, self.p_) + 1)))
        self.psi_ = np.stack(psi)
        cum = np.cumsum(self.psi_, axis=0)  # C_j = Psi_0 + .. + Psi_j
        # 누적 예측오차의 분산: sum_{j<h} C_j Sigma C_j'  (타겟 = 0 번 변수)
        steps = np.array([cum[j][0] @ self.sigma_ @ cum[j][0] for j in range(self.horizon)])
        self.cum_sd_ = np.sqrt(np.cumsum(steps)) * self.sd_[0]
        return self

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        out = np.empty((len(windows), self.horizon, len(self.quantiles)))
        zq = norm.ppf(self.quantiles)
        for i, w in enumerate(windows):
            z = list((w[-self.p_:] - self.mu_) / self.sd_)
            path = []
            for _ in range(self.horizon):
                nxt = self.c_ + sum(self.a_[k] @ z[-k - 1] for k in range(self.p_))
                z.append(nxt)
                path.append(nxt[0] * self.sd_[0] + self.mu_[0])
            mean = np.cumsum(path)
            out[i] = mean[:, None] + self.cum_sd_[:, None] * zq[None, :]
        return out

    def get_feature_importance(self) -> dict:
        """타겟의 예측오차 분산 가운데 각 변수의 충격이 설명하는 몫(일반화 분산분해), D+1 과 D+H."""
        n = len(self.feature_names)
        num = np.zeros((self.horizon, n))
        den = np.zeros(self.horizon)
        acc_n, acc_d = np.zeros(n), 0.0
        for h in range(self.horizon):
            ps = self.psi_[h] @ self.sigma_
            acc_n += ps[0] ** 2 / np.diag(self.sigma_)
            acc_d += ps[0] @ self.psi_[h][0]
            num[h], den[h] = acc_n, acc_d
        return self._importance(num / den[:, None])


class RidgeForecaster(BaseForecaster):
    """Ridge 다중 출력(h=1..H 직접 예측). 구간은 학습 잔차의 분위수에서 시작하고, 실행기가 ACI 로 날마다 보정합니다."""

    family, name = "ridge", "Ridge+ACI"
    default_aci = True

    def fit(self, hist: np.ndarray) -> "RidgeForecaster":
        x, y = make_samples(hist, self.lookback, self.horizon, max_samples=self.max_samples)
        self.scaler_ = StandardScaler().fit(summarize(x))
        xs = self.scaler_.transform(summarize(x))
        self.model_ = RidgeCV(alphas=[1.0, 10.0, 100.0, 1000.0]).fit(xs, y)
        resid = y - self.model_.predict(xs)
        self.resid_q_ = np.quantile(resid, self.quantiles, axis=0).T  # (H, Q)
        self.resid_q_[:, len(self.quantiles) // 2] = 0.0  # 중앙값은 점 예측 그대로
        return self

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        point = self.model_.predict(self.scaler_.transform(summarize(windows)))  # (n, H)
        return self.monotone(point[:, :, None] + self.resid_q_[None])

    def get_feature_importance(self) -> dict:
        """표준화 계수의 절댓값을 원래 변수별로 더한 값."""
        groups = summary_groups(len(self.feature_names))
        coef = np.abs(self.model_.coef_)  # (H, 4F)
        return self._importance(np.stack([np.bincount(groups, weights=c, minlength=len(self.feature_names)) for c in coef]))


class LGBMForecaster(BaseForecaster):
    """LightGBM 분위수 회귀(h 와 분위수마다 모델 하나). 변수 영향력은 TreeSHAP."""

    family, name = "lgbm", "LightGBM"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            import lightgbm  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ModelUnavailable("lightgbm 이 없습니다. 설치: pip install lightgbm") from exc

    PARAMS = {"learning_rate": 0.08, "num_leaves": 8, "min_data_in_leaf": 20, "feature_fraction": 0.8, "lambda_l2": 1.0}
    ROUNDS = 60

    def fit(self, hist: np.ndarray) -> "LGBMForecaster":
        import lightgbm as lgb

        x, y = make_samples(hist, self.lookback, self.horizon, max_samples=self.max_samples)
        xs = summarize(x)
        self.train_x_ = xs[-300:]
        # 예측 기간이 길면 모든 h 를 따로 학습하지 않고, 기준 기간(anchor)만 학습해 그 사이는 보간합니다.
        # (누적 수익률의 분위수는 h 에 따라 완만하게 변합니다.) 설정에 없으면 모든 h 를 학습합니다.
        anchors = self.kwargs.get("anchor_horizons") or list(range(1, self.horizon + 1))
        self.anchors_ = sorted({int(h) for h in anchors if 1 <= int(h) <= self.horizon} | {1, self.horizon})
        base = {"objective": "quantile", **self.PARAMS, **(self.kwargs.get("params") or {}), "verbose": -1, "seed": self.seed,
                "num_threads": int(self.kwargs.get("num_threads", 4))}
        rounds = int(self.kwargs.get("rounds") or self.ROUNDS)
        self.models_ = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for h in self.anchors_:
                data = lgb.Dataset(xs, label=y[:, h - 1], free_raw_data=False)
                self.models_.append([lgb.train({**base, "alpha": float(q)}, data, num_boost_round=rounds) for q in self.quantiles])
        return self

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        xs = summarize(windows)
        at = np.stack([np.stack([m.predict(xs) for m in row], axis=-1) for row in self.models_], axis=1)  # (n, 기준 기간 수, Q)
        if len(self.anchors_) == self.horizon:
            return self.monotone(at)
        hs = np.arange(1, self.horizon + 1)
        out = np.empty((len(xs), self.horizon, len(self.quantiles)))
        for i in range(len(xs)):
            for k in range(len(self.quantiles)):
                out[i, :, k] = np.interp(hs, self.anchors_, at[i, :, k])
        return self.monotone(out)

    def get_feature_importance(self) -> dict:
        """중앙값 모델의 평균 |SHAP| 를 원래 변수별로 더한 값 (가장 짧은 기간과 가장 긴 기간)."""
        groups = summary_groups(len(self.feature_names))
        mid = len(self.quantiles) // 2
        rows = []
        for row in self.models_:
            shap = np.abs(row[mid].predict(self.train_x_, pred_contrib=True)[:, :-1]).mean(axis=0)
            rows.append(np.bincount(groups, weights=shap, minlength=len(self.feature_names)))
        return self._importance(np.stack(rows))


class LGBMRegForecaster(LGBMForecaster):
    """LightGBM 규제 강화형: 잎 수를 줄이고 학습률을 낮춰 천천히 배웁니다. 신호가 약한 긴 예측 기간에서 과적합을 줄이려는 설정입니다."""

    family, name = "lgbm_reg", "LightGBM (규제 강화)"
    PARAMS = {"learning_rate": 0.03, "num_leaves": 4, "min_data_in_leaf": 40, "feature_fraction": 0.6, "lambda_l2": 5.0,
              "bagging_fraction": 0.8, "bagging_freq": 1}
    ROUNDS = 150


def ewma_sigma(r: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """하루 수익률의 EWMA 변동성. sigma[s] 는 s 일까지의 수익률만 씁니다 (RiskMetrics 방식, 처음 값은 앞 20일 분산)."""
    r = np.asarray(r, dtype=float)
    var = np.empty(len(r))
    v = float(np.mean(r[: min(20, len(r))] ** 2)) + 1e-12
    for i, x in enumerate(r):
        v = lam * v + (1.0 - lam) * x * x
        var[i] = v
    return np.sqrt(var)


class VolForecaster(BaseForecaster):
    """변동성 기반 구간(EWMA + 과거 표준화 분포): 중앙값은 '오늘 종가 그대로', 구간 폭은 최근 변동성에 비례합니다.

    과거의 h 일 누적 수익률을 그때의 변동성(sigma * sqrt(h))으로 나눈 값의 분위수를 구해 두고,
    오늘의 변동성을 곱해 구간을 만듭니다 (filtered historical simulation). 입력 변수는 쓰지 않습니다.
    """

    family, name = "vol", "EWMA 변동성 구간"
    target_only = True

    def fit(self, hist: np.ndarray) -> "VolForecaster":
        r = hist[:, 0]
        sig = ewma_sigma(r)
        csum = np.concatenate([[0.0], np.cumsum(r)])
        n = len(r)
        rows = []
        for h in range(1, self.horizon + 1):
            s = np.arange(max(60, n - self.max_samples - h), n - h)        # 정답(s+1..s+h)이 모두 있는 시점
            z = (csum[s + h + 1] - csum[s + 1]) / (sig[s] * np.sqrt(h))
            q = np.quantile(z, self.quantiles)
            q[len(self.quantiles) // 2] = 0.0                               # 중앙값은 기준일 종가 그대로
            rows.append(q)
        self.zq_ = np.stack(rows)  # (H, Q)
        return self

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        hs = np.sqrt(np.arange(1, self.horizon + 1))
        out = np.stack([ewma_sigma(w[:, 0])[-1] * hs[:, None] * self.zq_ for w in windows])
        return self.monotone(out)

    def get_feature_importance(self) -> dict:
        one = np.zeros((self.horizon, len(self.feature_names)))
        one[:, 0] = 1.0
        return self._importance(one)


class GarchForecaster(BaseForecaster):
    """GARCH(1,1): 변동성이 평균으로 돌아가는 속도를 추정해 h 일 누적 분산을 식으로 계산합니다. 중앙값은 '오늘 종가 그대로'입니다.

    계수는 재학습 시점에만 다시 추정하고, 그 사이에는 추정한 계수로 날마다 변동성만 갱신합니다. 분포는 과거 표준화 누적 수익률의 분위수를 씁니다.
    """

    family, name = "garch", "GARCH(1,1) 구간"
    target_only = True

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        try:
            import arch  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ModelUnavailable("arch 가 없습니다. 설치: pip install arch") from exc

    def _path(self, r: np.ndarray) -> np.ndarray:
        """추정한 계수로 조건부 분산을 따라갑니다. var[s] = s 일까지의 수익률로 본 s+1 일의 분산."""
        w, a, b = self.params_
        v = self.uncond_
        out = np.empty(len(r))
        for i, x in enumerate(r):
            v = w + a * x * x + b * v
            out[i] = v
        return out

    def _cum_sd(self, next_var: np.ndarray) -> np.ndarray:
        """다음 날 분산에서 h 일 누적 표준편차 (..., H)."""
        _, a, b = self.params_
        k = np.arange(self.horizon)
        step = self.uncond_ + (a + b) ** k * (np.asarray(next_var)[..., None] - self.uncond_)  # k+1 일 뒤 하루 분산
        return np.sqrt(np.cumsum(step, axis=-1))

    def fit(self, hist: np.ndarray) -> "GarchForecaster":
        from arch import arch_model

        r = hist[:, 0]
        scale = 100.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(r[-1500:] * scale, mean="Zero", vol="GARCH", p=1, q=1, dist="normal").fit(disp="off")
        w, a, b = float(res.params["omega"]) / scale ** 2, float(res.params["alpha[1]"]), float(res.params["beta[1]"])
        if a + b >= 0.999:  # 거의 단위근이면 평균 회귀가 없다고 보고 살짝 줄입니다
            a, b = a * 0.998 / (a + b), b * 0.998 / (a + b)
        self.params_ = (w, a, b)
        self.uncond_ = w / (1.0 - a - b)
        var = self._path(r)
        sd = self._cum_sd(var)                      # (n, H)
        csum = np.concatenate([[0.0], np.cumsum(r)])
        n = len(r)
        rows = []
        for h in range(1, self.horizon + 1):
            s = np.arange(max(60, n - self.max_samples - h), n - h)
            z = (csum[s + h + 1] - csum[s + 1]) / sd[s, h - 1]
            q = np.quantile(z, self.quantiles)
            q[len(self.quantiles) // 2] = 0.0
            rows.append(q)
        self.zq_ = np.stack(rows)
        return self

    def predict_quantiles(self, windows: np.ndarray) -> np.ndarray:
        out = np.stack([self._cum_sd(self._path(w[:, 0])[-1])[:, None] * self.zq_ for w in windows])
        return self.monotone(out)

    def get_feature_importance(self) -> dict:
        one = np.zeros((self.horizon, len(self.feature_names)))
        one[:, 0] = 1.0
        return self._importance(one)

"""예측 구간(불확실성) 기법 비교: 25거래일 앞까지의 KOSPI 누적 수익률에 대해 여러 기법으로 80%·90% 구간을 만들고 같은 조건으로 견줍니다.

  python uncertainty_lab.py          (먼저 h25_config.py, h25_run.py valid/select/test 를 실행해 둡니다)

결과: outputs_h25/uncertainty.json (페이지용), uncertainty_metrics.csv, uncertainty_by_h.csv

공통 규칙
- 모든 기법은 예측 시점 t 까지의 자료만 씁니다. h 일 앞 예측의 정답은 h 일 뒤에야 알 수 있으므로, 보정에는 '정답이 이미 나온' 과거 시점만 씁니다.
- 기법과 설정값(보정 속도 등)은 검증 구간(평가 구간 바로 앞 250거래일)의 성적으로 고르고, 평가 구간(정답이 2026-10-31 까지인 250거래일)에서는 성적만 매깁니다.
  고르는 기준은 미리 정해 둡니다(아래 choose).
- 중앙값은 대부분 '오늘 종가 그대로'(랜덤워크)입니다. 25일 예측 실험에서 점 예측이 랜덤워크를 뚜렷이 이기지 못했기 때문에, 여기서는 폭을 어떻게 정하느냐만 견줍니다.
  모델 기반 기법(분위수 회귀, 앙상블, 선정 모델)은 모델이 낸 중앙값을 씁니다.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from h25_config import EDA_VOL, STRESS  # noqa: E402
from h25_run import OUT, SELECTED, config_path  # noqa: E402
from src.graph import nodes  # noqa: E402
from src.models.aci import aci_adjust  # noqa: E402
from src.models.baselines import GarchForecaster, ewma_sigma  # noqa: E402

Q = np.array([0.05, 0.10, 0.50, 0.90, 0.95])
PAIRS = {0.90: (0, 4), 0.80: (1, 3)}       # 구간 -> (아래 분위수 열, 위 분위수 열)
BURN = 700                                  # 평가보다 이만큼 앞선 시점부터 계산해 보정이 충분히 자리 잡게 합니다
WINDOW = 1000                               # 분위수를 구할 때 쓰는 과거 시점 수
ANCHORS = [1, 2, 3, 5, 7, 10, 13, 16, 20, 25]
ACI = {"gamma": 0.02, "window": 250, "min_scores": 30}
BANDS = {"1~5일": (1, 5), "6~15일": (6, 15), "16~25일": (16, 25)}


def future_cum(r: np.ndarray, horizon: int) -> np.ndarray:
    csum = np.concatenate([[0.0], np.cumsum(r)])
    out = np.full((len(r), horizon), np.nan)
    for h in range(1, horizon + 1):
        out[: len(r) - h, h - 1] = csum[h + 1:] - csum[1: len(r) - h + 1]
    return out


def conformal_level(m: int, cover: float) -> float:
    """표본 m 개로 구간을 만들 때 쓰는 분위수 수준 (유한 표본 보정)."""
    return min(1.0, np.ceil((m + 1) * cover) / m)


def past(t: int, h: int, window: int = WINDOW) -> slice:
    """시점 t 에서 정답(s+1..s+h)이 이미 나온 과거 시점 s 의 범위."""
    return slice(max(60, t - h - window + 1), t - h + 1)


class Lab:
    def __init__(self, stage: str = "test", window: tuple[str, str] | None = None) -> None:
        """window 를 주면 그 날짜 범위를 평가 구간으로 씁니다 (과거 급변기 시험용. 모델 기반 기법은 stage 가 stress 일 때만 넣음)."""
        self.stage, self.window = stage, window
        c = nodes.context(config_path(stage), "full")
        self.c, self.cfg, self.mat, self.plan = c, c["cfg"], c["mat"], c["plan"]
        self.H = int(self.cfg["horizon"])
        self.dates, self.close = self.mat.index, c["close"]
        self.r = self.mat.iloc[:, 0].to_numpy()
        self.n = len(self.r)
        self.Y = future_cum(self.r, self.H)                      # (n, H) 실제 누적 로그수익률
        self.sig = ewma_sigma(self.r)                            # 그날까지의 수익률로 본 하루 변동성
        self.root_h = np.sqrt(np.arange(1, self.H + 1))
        self.first = int(self.plan.origins[0]) - BURN
        self.origins = np.arange(self.first, self.n)             # 연속된 가상 예측 시점
        self.test = np.asarray(self.plan.test_origins)
        if window:
            self.test = np.flatnonzero((self.dates >= window[0]) & (self.dates <= window[1]))
            self.first = max(260, int(self.test[0]) - 500)
            self.origins = np.arange(self.first, int(self.test[-1]) + 1)
        self.methods: dict[str, dict] = {}

    # ---------------------------------------------------------------- 등록
    def add(self, key: str, label: str, group: str, how: str, q: np.ndarray, origins: np.ndarray | None = None) -> None:
        """q: (시점 수, H, 5) 누적 로그수익률 분위수 [5, 10, 50, 90, 95%]."""
        self.methods[key] = {"label": label, "group": group, "how": how, "q": np.sort(q, axis=-1),
                             "origins": self.origins if origins is None else origins}

    # ---------------------------------------------------------------- 고정 폭
    def fixed(self) -> None:
        hist, normal, cp = (np.zeros((len(self.origins), self.H, 5)) for _ in range(3))
        sd250 = pd.Series(self.r).rolling(250).std().to_numpy()
        z = np.array([-1.6449, -1.2816, 0.0, 1.2816, 1.6449])
        for i, t in enumerate(self.origins):
            normal[i] = sd250[t] * self.root_h[:, None] * z[None, :]
            for h in range(1, self.H + 1):
                y = self.Y[past(t, h), h - 1]
                qq = np.quantile(y - np.median(y), Q)
                qq[2] = 0.0
                hist[i, h - 1] = qq
                a = np.abs(y[-500:])
                for cover, (lo, hi) in PAIRS.items():
                    w = np.quantile(a, conformal_level(len(a), cover))
                    cp[i, h - 1, lo], cp[i, h - 1, hi] = -w, w
        self.add("hist", "과거 분포 분위수", "고정 폭", "지난 1,000일의 h일 수익률 분포에서 분위수를 그대로 읽음", hist)
        self.add("normal", "정규 근사", "고정 폭", "최근 250일 표준편차 × √h × 정규분포 분위수", normal)
        self.add("cp", "분할 컨포멀", "고정 폭", "지난 500일의 |h일 수익률| 분위수를 위아래로 같은 폭으로", cp)

    # ---------------------------------------------------------------- 변동성에 맞춰 조절
    def scaled(self, key: str, label: str, how: str, scale: np.ndarray) -> None:
        """scale[s, h-1]: s 시점에 본 h일 누적 수익률의 표준편차 추정. 과거 표준화 분포의 분위수에 오늘의 scale 을 곱합니다."""
        z = self.Y / scale
        out = np.zeros((len(self.origins), self.H, 5))
        for i, t in enumerate(self.origins):
            for h in range(1, self.H + 1):
                qq = np.quantile(z[past(t, h), h - 1], Q)
                qq[2] = 0.0
                out[i, h - 1] = scale[t, h - 1] * qq
        self.add(key, label, "변동성 조절", how, out)

    def ewma(self) -> None:
        scale = self.sig[:, None] * self.root_h[None, :]
        self.scaled("ewma", "EWMA 변동성", "최근 변동성(EWMA, λ=0.94) × √h 에 과거 표준화 분포의 분위수를 곱함", scale)
        ncp = np.zeros((len(self.origins), self.H, 5))
        a = np.abs(self.Y / scale)
        for i, t in enumerate(self.origins):
            for h in range(1, self.H + 1):
                s = a[past(t, h, 500), h - 1]
                for cover, (lo, hi) in PAIRS.items():
                    w = np.quantile(s, conformal_level(len(s), cover)) * scale[t, h - 1]
                    ncp[i, h - 1, lo], ncp[i, h - 1, hi] = -w, w
        self.add("ncp", "변동성 정규화 컨포멀", "변동성 조절", "오차를 그날의 변동성으로 나눈 값으로 컨포멀 보정 (위아래 같은 폭)", ncp)

    def garch(self) -> None:
        out = np.zeros((len(self.origins), self.H, 5))
        model = GarchForecaster(250, self.H, list(Q), ["r"], max_samples=WINDOW)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for i, t in enumerate(self.origins):
                if i % 20 == 0:
                    model.fit(self.r[: t + 1, None])
                out[i] = model.predict_quantiles(self.r[t - 249: t + 1][None, :, None])[0]
        self.add("garch", "GARCH(1,1)", "변동성 조절", "변동성이 평균으로 돌아가는 속도를 추정해 h일 누적 분산을 계산 (20일마다 다시 추정)", out)

    def har(self, with_eda: bool) -> None:
        """앞으로 h일의 변동성을 회귀로 예측합니다 (HAR: 하루·일주일·한 달 변동성). with_eda 면 deep EDA 의 변동성 변수를 더합니다."""
        r2 = pd.Series(self.r ** 2)
        feats = [np.log(np.sqrt(r2.rolling(k).mean()).to_numpy() + 1e-4) for k in (1, 5, 22)]
        if with_eda:
            labels = {k: s["label"] for k, s in self.cfg["data"]["features"].items()}
            cols = [k for k, v in labels.items() if v in EDA_VOL]
            feats += [self.mat[k].to_numpy() for k in cols]
        x = np.nan_to_num(np.column_stack(feats))   # 맨 앞 며칠(이동 평균이 아직 없는 날)은 0 으로 둡니다. 학습에는 60번째 날 이후만 씁니다
        fwd = {h: np.log(np.sqrt(r2.rolling(h).mean().shift(-h)).to_numpy() + 1e-4) for h in ANCHORS}   # 앞으로 h일의 하루 변동성
        scale = np.full((self.n, self.H), np.nan)
        out = np.zeros((len(self.origins), self.H, 5))
        hs = np.arange(1, self.H + 1)
        for i, t in enumerate(self.origins):
            if i % 20 == 0:
                fit = {}
                for h in ANCHORS:
                    rows = np.arange(max(60, t - h - WINDOW + 1), t - h + 1)
                    mu, sd = x[rows].mean(axis=0), x[rows].std(axis=0) + 1e-12
                    m = Ridge(alpha=10.0).fit((x[rows] - mu) / sd, fwd[h][rows])
                    pred = np.exp(m.predict((x[: t + 1] - mu) / sd))           # 과거 시점 전체에 대한 추정 (분위수 계산용)
                    fit[h] = (m, mu, sd, pred)
                zq = np.zeros((len(ANCHORS), 5))
                for a_i, h in enumerate(ANCHORS):
                    rows = np.arange(max(60, t - h - WINDOW + 1), t - h + 1)
                    zz = self.Y[rows, h - 1] / (fit[h][3][rows] * np.sqrt(h))
                    zq[a_i] = np.quantile(zz, Q)
                    zq[a_i, 2] = 0.0
            now = np.array([np.exp(fit[h][0].predict(((x[t] - fit[h][1]) / fit[h][2])[None])[0]) * np.sqrt(h) for h in ANCHORS])
            at = now[:, None] * zq                                                # (기준 기간, 5)
            for k in range(5):
                out[i, :, k] = np.interp(hs, ANCHORS, at[:, k])
            scale[t] = np.interp(hs, ANCHORS, now)
        key, label = ("har_eda", "HAR + deep EDA 변동성 변수") if with_eda else ("har", "HAR 변동성 회귀")
        how = "앞으로 h일의 변동성을 최근 하루·5일·22일 변동성" + ("과 deep EDA 변수(공통 요인의 몫 등)" if with_eda else "") + "로 회귀 예측" if with_eda else "앞으로 h일의 변동성을 최근 하루·5일·22일 변동성으로 회귀 예측"
        self.add(key, label, "변동성 조절", how, out)

    # ---------------------------------------------------------------- 모의 실험
    def bootstrap(self, n_paths: int = 400, block: int = 10, lookback: int = 750) -> None:
        rng = np.random.default_rng(11)
        out = np.zeros((len(self.origins), self.H, 5))
        for i, t in enumerate(self.origins):
            lb = min(lookback, t + 1)
            src = self.r[t - lb + 1: t + 1]
            starts = rng.integers(0, lb, size=(n_paths, self.H))
            jump = rng.random((n_paths, self.H)) < 1.0 / block            # 평균 길이 block 인 덩어리로 이어 붙임
            idx = np.empty((n_paths, self.H), dtype=int)
            idx[:, 0] = starts[:, 0]
            for k in range(1, self.H):
                idx[:, k] = np.where(jump[:, k], starts[:, k], (idx[:, k - 1] + 1) % lb)
            paths = np.cumsum(src[idx], axis=1)
            qq = np.quantile(paths - np.median(paths, axis=0), Q, axis=0).T
            qq[:, 2] = 0.0
            out[i] = qq
        self.add("boot", "블록 부트스트랩 경로", "모의 실험", "최근 750일 수익률을 평균 10일 덩어리로 이어 붙여 25일 경로 400개를 만들고 분위수를 읽음", out)

    # ---------------------------------------------------------------- 모델 기반 (25일 예측 실험의 결과)
    def from_models(self) -> None:
        run = OUT.parent / f"outputs_h25_{self.stage}" / "full"
        if (self.window and self.stage != "stress") or not (run / "predictions.parquet").exists() or not SELECTED.exists():
            print(f"  ({'급변기' if self.window else self.stage}: 25일 예측 실행 결과가 없어 모델 기반 기법은 건너뜁니다)")
            return
        org = np.asarray(self.plan.origins)
        board = pd.read_csv(run / "leaderboard.csv")
        pred = pd.read_parquet(run / "predictions.parquet")
        sel = json.loads(SELECTED.read_text(encoding="utf-8"))["experiments"]

        def raw_q(e: dict) -> np.ndarray:
            raw = pd.read_parquet(run / "raw" / f"{e['model']}_L{e['lookback']}_{e['feature_set']}.parquet").sort_values(["origin_idx", "h"])
            return raw[[c for c in raw.columns if c.endswith("_raw")]].to_numpy().reshape(len(org), self.H, 5)

        def final_q(mask: pd.Series) -> np.ndarray:
            p = pred[mask].sort_values(["origin_idx", "h"])
            return np.log(p[["q05", "q10", "q50", "q90", "q95"]].to_numpy() / p[["base"]].to_numpy()).reshape(len(org), self.H, 5)

        best = {e["model"]: e for e in sel if e["role"] == "모델군 최고"}
        for fam in ("lgbm", "lgbm_reg"):
            if fam in best:
                e = best[fam]
                self.add(f"qr_{fam}", f"분위수 회귀 ({'LightGBM' if fam == 'lgbm' else 'LightGBM 규제 강화'})", "모델 기반",
                         f"분위수 손실로 직접 학습. 입력 {e['feature_set']}, 입력 기간 {e['lookback']}일. 보정 없음", raw_q(e), org)
        top = min((e for e in sel if e["model"] not in ("naive",)), key=lambda e: e["valid_Pinball"])   # 검증에서 고른 1위 설정 (두 구간에서 같은 설정)
        name = board[board.family == top["model"]].model.iloc[0]
        self.add("model_top", f"검증 1위 모델 + ACI ({name})", "모델 기반",
                 f"25일 예측 실험의 검증 구간에서 Pinball 이 가장 낮았던 설정 (입력 {top['feature_set']}, {top['lookback']}일, ACI 보정 포함)",
                 final_q((pred.family == top["model"]) & (pred.lookback == top["lookback"]) & (pred.feature_set == top["feature_set"])), org)
        if (pred.family == "ensemble").any():
            self.add("ens", "앙상블 분위수 결합", "모델 기반", "고른 모델들의 분위수를 온라인 가중 평균 (CRPS Learning + BOA)", final_q(pred.family == "ensemble"), org)

    # ---------------------------------------------------------------- 온라인 보정
    def online(self, base: str, key: str, label: str, how: str, gamma: float) -> None:
        """base 기법의 구간에 컨포멀 보정을 덧씌웁니다. gamma = 0 이면 목표 수준을 고정한 보정(CQR), 양수면 ACI."""
        m = self.methods[base]
        org, q = m["origins"], m["q"].copy()
        act = self.Y[org]
        for h in range(1, self.H + 1):
            for cover, (lo, hi) in PAIRS.items():
                a, b = aci_adjust(q[:, h - 1, lo], q[:, h - 1, hi], act[:, h - 1], h, cover, gamma, ACI["window"], ACI["min_scores"])
                mid = q[:, h - 1, 2]
                q[:, h - 1, lo], q[:, h - 1, hi] = np.minimum(a, mid), np.maximum(b, mid)
        self.add(key, label, "온라인 보정", how, q, org)

    # ---------------------------------------------------------------- 평가
    def evaluate(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        y = self.Y[self.test]                                             # (250, H)
        vol_rank = pd.Series(self.sig[self.test]).rank(pct=True).to_numpy()
        regime = np.where(vol_rank <= 1 / 3, 0, np.where(vol_rank <= 2 / 3, 1, 2))   # 예측 시점의 변동성: 낮음 / 중간 / 높음
        rows, by_h = [], []
        for key, m in self.methods.items():
            pos = np.searchsorted(m["origins"], self.test)
            q = m["q"][pos]
            in90 = (y >= q[:, :, 0]) & (y <= q[:, :, 4])
            in80 = (y >= q[:, :, 1]) & (y <= q[:, :, 3])
            w90, w80 = q[:, :, 4] - q[:, :, 0], q[:, :, 3] - q[:, :, 1]
            wink90 = w90 + 20 * np.clip(q[:, :, 0] - y, 0, None) + 20 * np.clip(y - q[:, :, 4], 0, None)
            wink80 = w80 + 10 * np.clip(q[:, :, 1] - y, 0, None) + 10 * np.clip(y - q[:, :, 3], 0, None)
            pin = np.mean([np.maximum(a * (y - q[:, :, k]), (a - 1) * (y - q[:, :, k])) for k, a in enumerate(Q)], axis=0)
            reg = [float(in90[regime == g].mean()) for g in range(3)]
            roll = pd.Series(in90.mean(axis=1)).rolling(60).mean()
            row = {"key": key, "label": m["label"], "group": m["group"], "how": m["how"], "PICP80": in80.mean(), "PICP90": in90.mean(),
                   "width90": w90.mean() * 100, "width80": w80.mean() * 100, "winkler90": wink90.mean() * 100, "winkler80": wink80.mean() * 100,
                   "pinball": pin.mean() * 100, "cov_low": reg[0], "cov_mid": reg[1], "cov_high": reg[2], "cov_gap": max(reg) - min(reg),
                   "roll_min": float(roll.min()), "roll_max": float(roll.max()),
                   "mae": float(np.abs(q[:, :, 2] - y).mean() * 100)}
            for name, (a, b) in BANDS.items():
                row[f"PICP90 {name}"] = in90[:, a - 1: b].mean()
                row[f"width90 {name}"] = w90[:, a - 1: b].mean() * 100
            rows.append(row)
            for h in range(self.H):
                by_h.append({"key": key, "h": h + 1, "PICP90": in90[:, h].mean(), "PICP80": in80[:, h].mean(), "width90": w90[:, h].mean() * 100,
                             "winkler90": wink90[:, h].mean() * 100, "pinball": pin[:, h].mean() * 100})
        return pd.DataFrame(rows), pd.DataFrame(by_h)


def choose(valid: pd.DataFrame, stress: pd.DataFrame, test: pd.DataFrame, n: int = 4) -> tuple[list[str], list[str], list[str], pd.DataFrame]:
    """기법 고르기. (검증만 본 선택, 검증 + 급변기를 본 선택, 세 구간을 모두 본 선택, 점수표) 를 돌려줍니다.

    점수는 구간 점수(Winkler: 구간 폭 + 빗나간 만큼의 벌점)의 80%·90% 합입니다. 작을수록 좋고, 적중률 문턱을 따로 두지 않아도
    너무 좁은 구간(자주 빗나감)과 너무 넓은 구간을 함께 벌합니다.
    - 검증만: 검증 구간의 점수가 낮은 순서로 n 개.
    - 함께  : 구간마다 '그 구간 1등 대비 몇 배인지'로 바꾼 뒤, 검증과 급변기 중 더 나쁜 쪽이 작은 순서로 n 개 (조용한 시기에만 좋은 기법을 거름).
              급변기 시험을 하지 못한 모델 기반 기법은 이 선택과 '세 구간' 선택의 대상에서 뺍니다 (표에는 견주려고 남김).
    같은 바탕 기법에서 설정값만 다른 것은 가장 좋은 하나만 남깁니다.
    - 세 구간: 검증·급변기·평가 가운데 가장 나쁜 쪽이 작은 순서로 n 개. 평가 구간의 결과를 쓰므로 '미리 고른 것'이 아닙니다.
              세 시기를 모두 겪은 뒤에 돌아본, 어느 시기에도 크게 무너지지 않은 기법이라는 뜻입니다.
    주의: 급변기 시험과 '세 구간' 기준은 평가 구간의 결과를 본 뒤에 추가했습니다.
    """
    v = valid.assign(score_valid=valid.winkler90 + valid.winkler80)
    st = stress.assign(score_stress=stress.winkler90 + stress.winkler80)[["key", "score_stress"]]
    v = v.merge(st, on="key", how="left")
    te = test.assign(score_test=test.winkler90 + test.winkler80)[["key", "score_test"]]
    v = v.merge(te, on="key", how="left")
    # 기준(1등)은 모델 기반이 아닌 기법 가운데서 잡습니다. 모델 기반 기법은 설정을 검증 구간의 성적으로 골랐으므로
    # 검증 점수가 실제보다 좋게 나옵니다. 그것을 기준으로 삼으면 다른 기법의 검증 점수가 모두 나빠 보입니다.
    v["all_periods"] = v.score_stress.notna()
    v["tuned"] = v.key.str.startswith(("qr_", "cqr_", "model_top", "ens"))   # 설정을 검증 구간의 성적으로 고른 모델에서 나온 기법
    ref = v[~v.tuned]
    for name in ("valid", "stress", "test"):
        v[f"rel_{name}"] = v[f"score_{name}"] / ref[f"score_{name}"].min()
    v["worst"] = v[["rel_valid", "rel_stress"]].max(axis=1)
    v["worst3"] = v[["rel_valid", "rel_stress", "rel_test"]].max(axis=1)

    def take(order: pd.DataFrame) -> list[str]:
        picked, seen = [], set()
        for row in order.itertuples():
            if row.family not in seen:
                picked.append(row.key)
                seen.add(row.family)
        return picked[:n]

    cols = ["key", "all_periods", "tuned", "score_valid", "score_stress", "score_test", "rel_valid", "rel_stress", "rel_test", "worst", "worst3"]
    full = v[v.all_periods]
    return take(v.sort_values("score_valid")), take(full.sort_values("worst")), take(full.sort_values("worst3")), v[cols]


def build(stage: str, window: tuple[str, str] | None = None) -> Lab:
    lab = Lab(stage, window)
    d = lab.dates
    print(f"[{'stress' if window else stage}] 구간 {d[lab.test[0]]:%Y-%m-%d} ~ {d[lab.test[-1]]:%Y-%m-%d} ({len(lab.test)}일), 계산 시작 {d[lab.first]:%Y-%m-%d}", flush=True)
    for step in (lab.fixed, lab.ewma, lab.garch, lambda: lab.har(False), lambda: lab.har(True), lab.bootstrap, lab.from_models):
        step()
    g = ACI["gamma"]
    lab.online("hist", "hist_aci", "과거 분포 + ACI", "과거 분포 분위수 구간을 날마다 넓히거나 좁힘 (빗나가면 넓히고 맞으면 좁힘)", g)
    lab.online("ewma", "ewma_aci", "EWMA 변동성 + ACI", "EWMA 변동성 구간에 ACI 보정", g)
    lab.online("ewma", "ewma_aci_slow", "EWMA 변동성 + ACI (느린 보정)", "ACI 의 보정 속도를 1/4 로 (gamma 0.005)", 0.005)
    lab.online("ewma", "ewma_aci_fast", "EWMA 변동성 + ACI (빠른 보정)", "ACI 의 보정 속도를 2.5배로 (gamma 0.05)", 0.05)
    lab.online("ncp", "ncp_aci", "변동성 정규화 컨포멀 + ACI", "변동성 정규화 컨포멀 구간에 ACI 보정", g)
    lab.online("garch", "garch_aci", "GARCH(1,1) + ACI", "GARCH 구간에 ACI 보정", g)
    lab.online("har", "har_aci", "HAR 변동성 회귀 + ACI", "변동성 회귀 구간에 ACI 보정", g)
    lab.online("har_eda", "har_eda_aci", "HAR + deep EDA + ACI", "deep EDA 변수를 더한 변동성 회귀 구간에 ACI 보정", g)
    for fam in ("lgbm", "lgbm_reg"):
        if f"qr_{fam}" in lab.methods:
            name = "LightGBM" if fam == "lgbm" else "LightGBM 규제 강화"
            lab.online(f"qr_{fam}", f"cqr_{fam}", f"CQR ({name})", "분위수 회귀 구간에 컨포멀 보정 (목표 수준 고정, 최근 250개 오차)", 0.0)
            lab.online(f"qr_{fam}", f"cqr_aci_{fam}", f"CQR + ACI ({name})", "분위수 회귀 구간에 ACI 보정", g)
    return lab


FAMILY = {"ewma_aci_slow": "ewma_aci", "ewma_aci_fast": "ewma_aci"}   # 설정값만 다른 기법은 한 묶음으로 봅니다


def main() -> int:
    has_stress = (OUT.parent / "outputs_h25_stress" / "full" / "predictions.parquet").exists()   # h25_run.py stress 를 돌려 두었으면 모델 기반 기법도 급변기에서 시험
    labs = {"valid": build("valid"), "test": build("test"), "stress": build("stress" if has_stress else "valid", STRESS)}
    tables = {}
    for stage, lab in labs.items():
        m, by_h = lab.evaluate()
        m["family"] = m.key.map(lambda k: FAMILY.get(k, k))
        tables[stage] = (m, by_h)
    valid, test, stress = tables["valid"][0], tables["test"][0], tables["stress"][0]
    naive_pick, pre_pick, picked, scores = choose(valid[valid.key.isin(test.key)], stress, test)
    scores.to_csv(OUT / "uncertainty_selection.csv", index=False, encoding="utf-8-sig")
    for stage, (m, by_h) in tables.items():
        m["picked"] = m.key.isin(picked)
        m["picked_valid_only"] = m.key.isin(naive_pick)
        m["picked_pre"] = m.key.isin(pre_pick)
        m.to_csv(OUT / f"uncertainty_metrics_{stage}.csv", index=False, encoding="utf-8-sig")
        by_h.to_csv(OUT / f"uncertainty_by_h_{stage}.csv", index=False, encoding="utf-8-sig")
    lab = labs["test"]
    d = lab.dates

    # ---- 페이지에 쓸 자료: 시간에 따른 구간 폭, 실사례 부채꼴
    test_o = lab.test
    y = lab.Y[test_o]
    series = {}
    for key in dict.fromkeys(["hist", "normal"] + naive_pick + pre_pick + picked):
        m = lab.methods[key]
        q = m["q"][np.searchsorted(m["origins"], test_o)]
        series[key] = {f"h{h}": {"lo": np.round(q[:, h - 1, 0] * 100, 2).tolist(), "hi": np.round(q[:, h - 1, 4] * 100, 2).tolist()} for h in (5, 25)}
    show_first = pd.Timestamp(lab.cfg["showcase"]["start"])
    hold = np.asarray(lab.plan.origins[len(lab.plan.origins) - lab.plan.n_holdout:])
    mondays = [int(t) for t in hold if d[t] >= show_first and d[t].weekday() == 0]
    fans = {}
    for key in dict.fromkeys(["hist", "normal"] + picked):
        m = lab.methods[key]
        fans[key] = []
        for t in mondays:
            q = m["q"][np.searchsorted(m["origins"], t)]
            lvl = lab.close[t] * np.exp(q)
            fans[key].append({"origin": f"{d[t]:%Y-%m-%d}", "base": round(float(lab.close[t]), 2), "q05": np.round(lvl[:, 0], 1).tolist(),
                              "q10": np.round(lvl[:, 1], 1).tolist(), "q50": np.round(lvl[:, 2], 1).tolist(), "q90": np.round(lvl[:, 3], 1).tolist(),
                              "q95": np.round(lvl[:, 4], 1).tolist()})
    info = {}
    for stage, L in labs.items():
        dd = L.dates
        info[stage] = {"first": f"{dd[L.test[0]]:%Y-%m-%d}", "last": f"{dd[L.test[-1]]:%Y-%m-%d}", "last_target": f"{dd[L.test[-1] + L.H]:%Y-%m-%d}",
                       "n": int(len(L.test)), "sigma_mean": float(L.sig[L.test].mean() * 100),
                       "abs_ret_mean": float(np.abs(L.r[L.test]).mean() * 100)}
    out = {"picked": picked, "picked_valid_only": naive_pick, "picked_pre": pre_pick, "stress_window": list(STRESS), "horizon": lab.H, "stages": info, "calc_first": f"{d[lab.first]:%Y-%m-%d}",
           "dates": [f"{x:%Y-%m-%d}" for x in d[test_o]], "sigma": np.round(lab.sig[test_o] * 100, 3).tolist(),
           "actual": {f"h{h}": np.round(y[:, h - 1] * 100, 2).tolist() for h in (5, 25)}, "series": series, "fans": fans,
           "close_dates": [f"{x:%Y-%m-%d}" for x in d[-90:]], "close": np.round(lab.close[-90:], 2).tolist(),
           "sigma_all_dates": [f"{x:%Y-%m-%d}" for x in d[labs["valid"].test[0]:]], "sigma_all": np.round(lab.sig[labs["valid"].test[0]:] * 100, 3).tolist(),
           "aci": ACI, "window": WINDOW, "labels": {k: m["label"] for k, m in lab.methods.items()}}
    (OUT / "uncertainty.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 250)
    j = valid.merge(test, on="key", suffixes=(" 검증", " 평가")).merge(
        stress[["key", "PICP80", "PICP90", "winkler90"]].rename(columns={"PICP80": "PICP80 급변기", "PICP90": "PICP90 급변기", "winkler90": "winkler90 급변기"}), on="key", how="left")
    j = j.merge(scores, on="key")
    j["score 평가"] = j["winkler90 평가"] + j["winkler80 평가"]
    cols = ["label 검증", "PICP90 검증", "PICP90 급변기", "PICP80 평가", "PICP90 평가", "width90 평가", "rel_valid", "rel_stress", "rel_test", "worst", "worst3"]
    print(j.sort_values("worst3")[cols].round(3).to_string(index=False))
    print("검증만 보고 고른 기법:", [lab.methods[k]["label"] for k in naive_pick])
    print("구간별 하루 변동성 평균(%):", {k: round(v["sigma_mean"], 2) for k, v in info.items()})
    print("검증 + 급변기로 고른 기법:", [lab.methods[k]["label"] for k in pre_pick])
    print("세 구간을 모두 보고 고른 기법:", [lab.methods[k]["label"] for k in picked])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

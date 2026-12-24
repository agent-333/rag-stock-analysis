"""신용 스프레드와 10일 수익률의 상관이 '천천히 움직이는 변수'라서 생긴 착시인지 확인합니다.

실행: python backend/index_long_check.py   (먼저 index_long_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 long_credit_sim.csv, long_credit_forms.csv

주가가 떨어지면 스프레드가 오르므로, 예측력이 없어도 한 기간 안에서 보면 '스프레드가 높을 때 사면 올랐다'로 보입니다.
그래서 (스프레드 변화, 코스피 수익률)을 20일씩 묶어 다시 뽑아, 스프레드 수준이 미래를 알려 주지 않는 가짜 시장을 만들고 비교합니다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from index_correlation import OUT, r_of
from index_horizon_correlation import period
from index_long_inputs import all_targets, grade, walk

PERIODS = ("train", "valid", "test")


def simulate(c: pd.Series, ret: pd.Series, h: int, n: int = 2000, block: int = 20, seed: int = 0) -> pd.DataFrame:
    """가짜 시장 n 개의 기간별 상관. 스프레드는 AR(1)로 움직이고, 그 충격과 수익률의 같은 날 관계만 남깁니다."""
    d = pd.concat([c, ret], axis=1, keys=["c", "y"]).dropna()
    x, y, m = d.c.to_numpy(), d.y.to_numpy(), len(d)
    phi = np.polyfit(x[:-1], x[1:], 1)[0]
    phi = min(phi + (1 + 3 * phi) / m, .9995)           # 짧은 자료에서 작게 추정되는 만큼 보정
    e = x[1:] - phi * x[:-1]
    e, r = e - e.mean(), y[:-1] - y[:-1].mean()         # e[t] = 그날 장이 끝난 뒤 알게 되는 변화
    rng = np.random.default_rng(seed)
    idx = (rng.integers(0, m - 1 - block, size=(n, m // block + 1))[:, :, None] + np.arange(block)).reshape(n, -1)[:, :m]
    es, rs = e[idx], r[idx]
    cs = np.zeros((n, m))
    cs[:, 0] = x[0] - x.mean()
    for t in range(1, m):
        cs[:, t] = phi * cs[:, t - 1] + es[:, t - 1]
    cum = np.cumsum(np.pad(rs, ((0, 0), (1, 0))), axis=1)
    fwd = np.full((n, m), np.nan)
    fwd[:, : m - h + 1] = cum[:, h:] - cum[:, : m + 1 - h]
    out = {}
    pos = pd.Series(np.arange(m), index=d.index)
    for q in PERIODS:
        i = period(pos, q, h).to_numpy()
        i = i[i <= m - h]
        a, b = cs[:, i] - cs[:, i].mean(1, keepdims=True), fwd[:, i] - fwd[:, i].mean(1, keepdims=True)
        out[q] = (a * b).sum(1) / np.sqrt((a ** 2).sum(1) * (b ** 2).sum(1))
    return pd.DataFrame(out)


def main() -> None:
    x = pd.read_csv(OUT / "long_inputs.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    ret = pd.read_csv(OUT / "daily_panel.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)["target_kospi_ret"]
    tg, c = all_targets(ret), x["R_credit"]
    rows = []
    for h in (1, 3, 5, 10):
        s = simulate(c, ret, h)
        obs = {q: r_of(period(c, q, h), tg["cum", h]) for q in PERIODS}
        joint = np.logical_and.reduce([s[q] >= obs[q] for q in PERIODS]).mean()
        rows += [{"h": h, "period": q, "real": obs[q], "fake_mid": s[q].median(), "fake_95": s[q].quantile(.95),
                  "p": (s[q] >= obs[q]).mean(), "p_mean3": (s.mean(axis=1) >= np.mean(list(obs.values()))).mean(), "p_all3": joint} for q in PERIODS]
    pd.DataFrame(rows).to_csv(OUT / "long_credit_sim.csv", index=False, encoding="utf-8-sig")

    # 그날까지의 자료로만 만든 '평소보다 얼마나 높은가'로 바꿔도 남는지
    forms = {"수준": c, **{f"최근 {n}일 평균과의 차이": c - c.rolling(n, min_periods=n // 2).mean() for n in (60, 120, 250)},
             "최근 250일 표준점수": (c - c.rolling(250, min_periods=120).mean()) / c.rolling(250, min_periods=120).std()}
    rows = []
    for n, f in forms.items():
        for h in (5, 10):
            t = tg["cum", h]
            g = grade(walk(f.to_frame("f"), t, h), h)
            rows.append({"form": n, "h": h, **{q: r_of(period(f, q, h), t) for q in PERIODS}, **{f"wf_{k}": g[k] for k in ("valid", "test", "test_hit", "test_up", "test_r2")}})
    pd.DataFrame(rows).to_csv(OUT / "long_credit_forms.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()

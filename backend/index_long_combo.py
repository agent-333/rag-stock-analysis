"""느린 변수를 두 개씩 조합해 1~10일 상관이 높은 변수를 찾고, 우연인지 확인합니다.

실행: python backend/index_long_combo.py   (먼저 index_long_inputs.py 를 실행해 둡니다)
결과: (DATA_DIR)/processed/index_corr/ 의 long_pairs.csv, long_pairs_null.csv, long_credit.csv, long_small_models.csv, long_band.csv

- 조합은 합(a+b), 차(a-b), 곱(a×b)입니다. 학습과 검증 상관 중 작은 쪽이 가장 큰 조합을 고르고, 테스트는 결과만 적습니다.
- 같은 고르기를 '밀어 놓은 가짜 목표'에도 되풀이해, 아무 관계가 없어도 나오는 점수와 비교합니다.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from index_correlation import OUT, block_ci, r_of, split, zscore
from index_horizon_correlation import BLOCK, H, period
from index_long_inputs import all_targets, grade, rank_z, walk

PERIODS = ("train", "valid", "test")
DIR5 = ["P1_ewy_premium", "P2_us_index", "P3_us_chip", "P4_us_fear", "P5_macro"]


def make_pairs(x: pd.DataFrame) -> pd.DataFrame:
    z = zscore(x)
    out = {c: z[c] for c in z}
    for a, b in itertools.combinations(z.columns, 2):
        out[f"{a} + {b}"], out[f"{a} - {b}"], out[f"{a} × {b}"] = z[a] + z[b], z[a] - z[b], z[a] * z[b]
    return pd.DataFrame(out).astype("float32")


def pair_search(c: pd.DataFrame, t: pd.Series, n_fake: int = 300) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(실제 상위 조합, 가짜 목표별로 같은 방법으로 고른 1등의 점수와 테스트 상관)."""
    t = t.dropna()
    c = c.loc[t.index]
    shifts = np.linspace(60, len(t) - 60, n_fake).astype(int)
    ys = pd.DataFrame(np.column_stack([t] + [np.roll(t, s) for s in shifts]), index=t.index)
    r = {q: rank_z(split(c, q).to_numpy()).T @ rank_z(split(ys, q).to_numpy()) for q in PERIODS}
    score = np.where(np.sign(r["train"]) == np.sign(r["valid"]), np.minimum(abs(r["train"]), abs(r["valid"])), 0)
    best = score.argmax(0)
    i = np.arange(len(best))
    null = pd.DataFrame({"score": score[best, i], "test": r["test"][best, i] * np.sign(r["train"][best, i])})
    top = pd.DataFrame({"variable": c.columns, **{q: r[q][:, 0] for q in PERIODS}, "score": score[:, 0]})
    top = top.sort_values("score", ascending=False).head(20)
    top["p_search"] = [(1 + (null.score[1:] >= s).sum()) / len(null) for s in top.score]
    return top, null[1:]


def credit_check(x: pd.DataFrame, tg: dict) -> pd.DataFrame:
    """신용 스프레드가 특정 사건이나 다른 변수 때문인지 봅니다."""
    c, rows = x["R_credit"], []
    for h in H:
        d = pd.concat([c, tg["cum", h], x["R_vkospi"]], axis=1, keys=["x", "y", "v"]).dropna()
        sp = lambda g: g["x"].corr(g["y"], method="spearman")
        row = {"h": h, **{q: sp(period(d, q, h)) for q in PERIODS}, **{f"pearson_{q}": r_of(period(d, q, h).x, d.y) for q in PERIODS}}
        te = split(d, "test")
        row |= dict(zip(("lo", "hi"), block_ci(te.x.rank(), te.y.rank(), block=BLOCK)))
        row |= {str(y): sp(g) for y, g in d.groupby(d.index.year)}
        row["test_no_apr2025"] = sp(te.drop(te.loc["2025-04-01":"2025-05-15"].index))
        row["train_no_2020"] = sp(split(d, "train").drop(d.loc["2020-02-15":"2020-06-30"].index))
        k = d.rank()
        rx, ry = [k[a] - np.polyval(np.polyfit(k.v, k[a], 1), k.v) for a in ("x", "y")]
        row["partial_vkospi"] = rx.corr(ry)
        rows.append(row)
    return pd.DataFrame(rows)


def band(x: pd.DataFrame, tg: dict) -> pd.DataFrame:
    """VKOSPI(전 거래일) × √h 로 만든 예상 범위에 실제 누적 수익률이 들어온 비율. 폭의 배수는 2016~2024 로 정합니다."""
    rows = []
    unit = np.exp(x["R_vkospi"]) / 100 / np.sqrt(252)
    for h in H:
        for name, u in (("VKOSPI 범위", unit * np.sqrt(h)), ("고정 범위", unit * 0 + 1)):
            d = pd.concat([u, tg["cum", h]], axis=1, keys=["u", "y"]).dropna()
            tr, te = d.loc[:"2024"].iloc[: 1 - h or None], split(d, "test")
            k = (tr.y.abs() / tr.u).quantile(.8)
            rows.append({"h": h, "name": name, "k": k, "inside": (te.y.abs() <= k * te.u).mean(), "width": (k * te.u).median(),
                         **{f"in{y}": (te.loc[y].y.abs() <= k * te.loc[y].u).mean() for y in ("2025", "2026")},
                         "last_width": k * u.dropna().iloc[-1]})
    return pd.DataFrame(rows)


def main() -> None:
    x = pd.read_csv(OUT / "long_inputs.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
    ret = pd.read_csv(OUT / "daily_panel.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)["target_kospi_ret"]
    tg = all_targets(ret)
    c = make_pairs(x)
    tops, nulls = [], []
    for kind, h in [("cum", 1), ("cum", 3), ("cum", 5), ("cum", 10), ("after", 10), ("size", 10)]:
        top, null = pair_search(c, tg[kind, h])
        tops.append(top.assign(target=kind, h=h))
        nulls.append(null.assign(target=kind, h=h))
    pd.concat(tops).to_csv(OUT / "long_pairs.csv", index=False, encoding="utf-8-sig")
    pd.concat(nulls).to_csv(OUT / "long_pairs_null.csv", index=False, encoding="utf-8-sig")
    credit_check(x, tg).to_csv(OUT / "long_credit.csv", index=False, encoding="utf-8-sig")

    sets = {"P1~P5": DIR5, "P1~P5 + 신용": DIR5 + ["R_credit"], "신용만": ["R_credit"]}
    size = {"VKOSPI만": ["R_vkospi"], "VKOSPI + 10일 변동폭": ["R_vkospi", "R_range10"],
            "변동성 5개": ["R_vkospi", "R_range10", "R_vol5", "R_vol20", "R_vol60"]}
    rows = []
    for h in H:
        rows += [{"target": k, "h": h, "name": n, **grade(walk(x[v], tg[k, h], h), h)} for k in ("cum", "after") if (k, h) in tg for n, v in sets.items()]
        rows += [{"target": "size", "h": h, "name": n, **grade(walk(x[v], tg["size", h], h), h)} for n, v in size.items()]
    pd.DataFrame(rows).to_csv(OUT / "long_small_models.csv", index=False, encoding="utf-8-sig")
    band(x, tg).to_csv(OUT / "long_band.csv", index=False, encoding="utf-8-sig")
    print(f"저장: {OUT} (조합 {c.shape[1]}개)")


if __name__ == "__main__":
    main()

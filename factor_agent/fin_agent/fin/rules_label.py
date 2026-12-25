"""규칙 라벨(off 모드). 기준표(rubric yaml)의 숫자 경계로 요소별 라벨을 낸다. LLM 없음.

모든 입력 경우가 5단계 라벨 또는 이유가 붙은 보류로 끝나야 한다(NaN·0사·분모 0 이하 포함).
"""
from __future__ import annotations

import math
from pathlib import Path

import yaml

HOLD = ("보류", None)


def load_rubric(p) -> dict:
    return yaml.safe_load(Path(p).read_text(encoding="utf-8"))


def _lab(rb, name):
    return name, rb["labels"][name]


def _bad(x) -> bool:
    try:
        return x is None or not math.isfinite(float(x))
    except (TypeError, ValueError):
        return True


def label_e1(i: dict, rb: dict):
    r = rb["E1"]
    n = i.get("paired_n") or 0
    if n == 0:
        return HOLD, "짝지은 회사 없음"
    g = i.get("profit_sum_yoy")
    if _bad(g):
        x = i.get("profit_delta_over_base_rev")
        if _bad(x):
            return HOLD, "이익 변화 값 없음"
        small, big = r["delta_rev_small"], r["delta_rev_big"]
        why = f"Δ이익/1년 전 매출 {x:+.2%} (1년 전 이익이 작아 증가율 대신)"
    else:
        x, small, big = g, r["growth_small"], r["growth_big"]
        why = f"이익 합계 전년 대비 {g:+.1%}"
    up, down = i.get("improved_n") or 0, i.get("worsened_n") or 0
    usable = bool(i.get("breadth_usable"))
    most = math.ceil(0.75 * n)
    why += f", 개선 {up}·악화 {down}·보합 {n - up - down} / {n}사" if usable else ", 확산 미사용(공시 진행 중)"
    if abs(x) < small:
        return _lab(rb, "중립"), why
    if x > 0:
        if x >= big:
            if usable and up >= most:
                return _lab(rb, "크게 좋음"), why
            return _lab(rb, "좋음"), why + (" → 크게 늘었으나 대부분 회사 개선은 아님" if usable else " → '크게'는 확산 확인 후")
        return _lab(rb, "좋음"), why
    if x <= -big:
        if usable and down >= most:
            return _lab(rb, "크게 나쁨"), why
        return _lab(rb, "나쁨"), why + (" → 크게 줄었으나 대부분 회사 악화는 아님" if usable else " → '크게'는 확산 확인 후")
    return _lab(rb, "나쁨"), why


def label_e3(i, rb):
    r = rb["E3"]
    x = i.get("margin_chg_pp")
    if _bad(x):
        return HOLD, "이익률 값 없음"
    m0 = (i.get("margin_year_ago") or 0.0) * 100
    small = max(r["small_pp"]["floor"], r["small_pp"]["share_of_base"] * m0) if m0 > 0 else r["small_pp"]["floor"]
    big = max(r["big_pp"]["floor"], r["big_pp"]["share_of_base"] * m0) if m0 > 0 else r["big_pp"]["floor"]
    why = f"영업이익률 {m0:.1f}% → {(i.get('margin_now') or 0) * 100:.1f}% ({x:+.1f}%p; 중립 ±{small:.1f}, 크게 {big:.1f})"
    if abs(x) < small:
        return _lab(rb, "중립"), why
    if x >= big:
        return _lab(rb, "크게 좋음"), why
    if x > 0:
        return _lab(rb, "좋음"), why
    if x <= -big:
        return _lab(rb, "크게 나쁨"), why
    return _lab(rb, "나쁨"), why


def label_e4(i, rb):
    r = rb["E4"]
    p = i.get("metric_pctl")
    m = i.get("valuation_metric", "per")
    v = i.get("metric_value_10d")
    if _bad(p) or _bad(v):
        return HOLD, "배수 또는 기준 분포 없음"
    if (i.get("base_n_days") or 0) < r["min_base_days"]:
        return HOLD, f"기준 일수 {i.get('base_n_days')}일 < {r['min_base_days']}일"
    name = {"per": "PER(TTM)", "pbr": "PBR"}[m]
    why = f"{name} {v:.2f}배(시총 10일 평균), 상반기 대비 백분위 {p:.0%}"
    cc, dc = i.get("cap_chg_20d_log"), i.get("ttm_chg_20d_log" if m == "per" else "equity_chg_20d_log")
    if not _bad(cc) and not _bad(dc):
        why += f"; 20일 변화 시총 {math.exp(cc) - 1:+.0%}, 분모 {math.exp(dc) - 1:+.0%}"
    if p <= r["pctl_cheap_big"]:
        return _lab(rb, "크게 좋음"), why
    if p <= r["pctl_cheap"]:
        return _lab(rb, "좋음"), why
    if p >= r["pctl_rich_big"]:
        return _lab(rb, "크게 나쁨"), why
    if p >= r["pctl_rich"]:
        return _lab(rb, "나쁨"), why
    return _lab(rb, "중립"), why


def label_e5(i, rb):
    r = rb["E5"]
    if (i.get("paired_n") or 0) < r["min_paired"]:
        return HOLD, f"짝지은 회사 {i.get('paired_n') or 0}곳 < {r['min_paired']}곳"
    if i.get("measure") == "log_ratio" and not _bad(i.get("log_ratio")):
        x, small, big = i["log_ratio"], r["log_small"], r["log_big"]
        why = (f"이익 배율 상위 2사 ×{1 + i['top2_profit_yoy']:.2f} vs 나머지 ×{1 + i['rest_profit_yoy']:.2f}"
               f" (차이 {math.exp(abs(x)) - 1:.0%}, {i.get('leader')} 쪽이 강함)")
    elif not _bad(i.get("delta_gap")):
        x, small, big = i["delta_gap"], r["delta_small"], r["delta_big"]
        why = (f"Δ이익/매출 상위 2사 {i['top2_delta_over_rev']:+.1%} vs 나머지 {i['rest_delta_over_rev']:+.1%}"
               f" (이익 0 이하 그룹이 있어 배율 대신)")
    else:
        return HOLD, "쏠림 값 없음"
    if abs(x) >= big:
        return _lab(rb, "나쁨"), why + " → 소수 주도"
    if abs(x) < small:
        return _lab(rb, "좋음"), why + " → 고르게"
    return _lab(rb, "중립"), why + " → 다소 다름"


FUNCS = {"E1": label_e1, "E3": label_e3, "E4": label_e4, "E5": label_e5}


def label_row(row: dict, rb: dict) -> dict:
    """입력 행 하나에 규칙 라벨을 붙인다. status=hold면 보류와 그 이유."""
    el = row["element"]
    if row.get("status") == "hold" or el not in FUNCS:
        (lab, sc), why = HOLD, row.get("hold_reason") or "보류"
    else:
        (lab, sc), why = FUNCS[el](row["inputs"], rb)
    return {"label_rule": lab, "score_rule": sc, "rule_reason": why}

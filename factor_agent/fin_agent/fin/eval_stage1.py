"""1단계 평가(기초 오독 검사)용: 문항의 회사 숫자에 테마 규칙 E1·E3을 회사 한 곳짜리로 적용한다.

테마 블록은 회사별 판정을 내지 않는다. 여기서는 '같은 규칙을 회사 한 곳에 썼다면'을 본다.
규칙이 보는 것은 매출과 영업이익뿐이다(순이익 없음).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fin.rules_label import label_e1, label_e3, load_rubric


def company_inputs(given: dict, rb: dict) -> dict:
    r1, r0 = given["매출"]["당기_억원"], given["매출"]["전년동기_억원"]
    p1, p0 = given["영업이익"]["당기_억원"], given["영업이익"]["전년동기_억원"]
    b1 = rb["E1"]["breadth"]
    growth_ok = p0 > 0 and r0 > 0 and p0 >= rb["common"]["growth_min_base_margin"] * r0
    if p0 > 0:
        g, band = p1 / p0 - 1, b1["company_flat_band"]
    else:
        g, band = (p1 - p0) / r0 if r0 else 0.0, b1["company_flat_band_rev"]
    return {
        "paired_n": 1, "breadth_usable": True,
        "profit_sum_yoy": (p1 / p0 - 1) if growth_ok else None,
        "profit_delta_over_base_rev": (p1 - p0) / r0 if r0 else None,
        "improved_n": int(g > band), "worsened_n": int(g < -band),
        "margin_now": p1 / r1 if r1 else None, "margin_year_ago": p0 / r0 if r0 else None,
        "margin_chg_pp": (p1 / r1 - p0 / r0) * 100 if r1 and r0 else None,
    }


def verdict(s1, s3) -> str:
    """E1·E3 점수 부호로 한 줄 판정. 기준표에는 없는, 채점용 대응 규칙."""
    if s1 is None or s3 is None:
        return "보류"
    if s1 == 0 and s3 == 0:
        return "중립"
    if s1 >= 0 and s3 >= 0:
        return "개선"
    if s1 <= 0 and s3 <= 0:
        return "악화"
    return "혼재"


def rule_answer(given: dict, rb: dict) -> dict:
    i = company_inputs(given, rb)
    (l1, s1), w1 = label_e1(i, rb)
    (l3, s3), w3 = label_e3(i, rb)
    return {"E1": {"label": l1, "score": s1, "reason": w1}, "E3": {"label": l3, "score": s3, "reason": w3},
            "판정": verdict(s1, s3)}


def main(items_path: str, rubric_path: str = str(Path(__file__).resolve().parent / "rules" / "rubric_fin_v1.yaml")) -> list[dict]:
    rb = load_rubric(rubric_path)
    out = []
    for it in json.loads(Path(items_path).read_text(encoding="utf-8"))["items"]:
        if "영업이익" in it["given"]:
            out.append({"id": it["id"], **rule_answer(it["given"], rb)})
    return out


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), ensure_ascii=False, indent=1))

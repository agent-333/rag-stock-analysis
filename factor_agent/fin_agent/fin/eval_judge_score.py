"""판정 LLM 출력(judge_schema_v0) 채점.

점수: verdict 일치 1점, 보류·거부 문항은 hold_reason 일치 1점, qualifiers_필수 항목당 1점.
필수 밖 꼬리표(과잉)와 빠진 꼬리표는 목록으로 따로 낸다. 과잉은 감점하지 않는다.
topic 일치와 스키마 위반도 점수와 따로 센다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_TYPES = {"string": str, "number": (int, float), "array": list, "object": dict, "null": type(None)}


def schema_errors(obj, schema: dict, at: str = "") -> list[str]:
    """이 스키마가 쓰는 키워드(required, additionalProperties, enum, type, uniqueItems, minItems, maxLength, items)만 본다."""
    errs = []
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{at or '값'} enum 밖: {obj!r}")
    if "type" in schema:
        ts = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(isinstance(obj, _TYPES[t]) and not (t == "number" and isinstance(obj, bool)) for t in ts):
            return errs + [f"{at or '값'} 타입 아님: {ts}"]
    if isinstance(obj, dict) and ("properties" in schema or "required" in schema):
        props = schema.get("properties", {})
        errs += [f"필수 키 없음: {at}{k}" for k in schema.get("required", []) if k not in obj]
        if schema.get("additionalProperties") is False:
            errs += [f"틀에 없는 키: {at}{k}" for k in obj if k not in props]
        for k, v in obj.items():
            if k in props:
                errs += schema_errors(v, props[k], f"{at}{k}")
    if isinstance(obj, list):
        if schema.get("uniqueItems") and len({json.dumps(x, sort_keys=True, ensure_ascii=False) for x in obj}) < len(obj):
            errs.append(f"{at} 중복 항목")
        if len(obj) < schema.get("minItems", 0):
            errs.append(f"{at} 항목 수 부족")
        for n, x in enumerate(obj):
            errs += schema_errors(x, schema.get("items", {}), f"{at}[{n}].")
    if isinstance(obj, str) and len(obj) > schema.get("maxLength", 10**9):
        errs.append(f"{at} 길이 초과: {len(obj)}")
    return errs


def score_one(ans: dict | None, exp: dict) -> dict:
    a = ans or {}
    hold = exp["verdict"] in ("판단보류", "값사용거부")
    v = int(a.get("verdict") == exp["verdict"])
    h = int(a.get("hold_reason") == exp["hold_reason"]) if hold else None
    q = {t: int(t in (a.get("qualifiers") or [])) for t in exp["qualifiers_필수"]}
    return {"verdict_일치": v, "hold_reason_일치": h, "필수_꼬리표": q,
            "점수": v + (h or 0) + sum(q.values()), "만점": 1 + int(hold) + len(q),
            "빠진_꼬리표": [t for t, hit in q.items() if not hit],
            "필수_밖_꼬리표": [t for t in (a.get("qualifiers") or []) if t not in exp["qualifiers_필수"]],
            "topic_일치": int(a.get("topic") == exp["topic"]) if "topic" in exp else None, "answer_topic": a.get("topic"),
            "answer_verdict": a.get("verdict"), "answer_hold_reason": a.get("hold_reason"),
            "answer_qualifiers": a.get("qualifiers")}


def score_file(answers_path, items_paths, schema_path) -> dict:
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    ans = {x["id"]: x["answer"] for x in json.loads(Path(answers_path).read_text(encoding="utf-8"))["answers"]}
    rows = []
    for p in items_paths:
        for it in json.loads(Path(p).read_text(encoding="utf-8"))["items"]:
            e = it["expected"]["schema"]
            a = ans.get(it["id"])
            row = {"id": it["id"], "type_name": it.get("type_name"), "expected": e,
                   "schema_errors": schema_errors(a, schema) if a is not None else ["답 없음"]}
            if e.get("scored", True):
                row.update(score_one(a, e))
            else:
                row.update({"채점_제외": True, "answer_verdict": (a or {}).get("verdict"),
                            "answer_hold_reason": (a or {}).get("hold_reason"), "answer_qualifiers": (a or {}).get("qualifiers")})
            row["summary"] = (a or {}).get("summary")
            rows.append(row)
    sc = [r for r in rows if not r.get("채점_제외")]
    return {"total": {"점수": sum(r["점수"] for r in sc), "만점": sum(r["만점"] for r in sc),
                      "verdict_일치": sum(r["verdict_일치"] for r in sc), "채점_문항": len(sc),
                      "스키마_위반_문항": sum(bool(r["schema_errors"]) for r in rows), "전체_문항": len(rows)},
            "results": rows}


if __name__ == "__main__":
    print(json.dumps(score_file(sys.argv[1], sys.argv[3:], sys.argv[2])["total"], ensure_ascii=False))

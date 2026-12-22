"""정헌 님 '리포트근거' ZIP(doc_evidence.jsonl)의 원문 인용을 이미 있는 문서의 meta['evidence'] 에 붙입니다.

실행: cd backend && .venv/bin/python -m app.ingest.doc_evidence KOSPI_리포트근거….zip NASDAQ_리포트근거….zip
원문과 맞는 인용(evidence_checked=1)만 씁니다. 표 숫자(tbl_*)는 문장이 아니라 뺍니다. 여러 번 실행해도 같은 결과입니다.
"""
import hashlib
import json
import sys
import zipfile

import psycopg

from app.config import DATABASE_URL, require

LABELS = {  # 채점 칸 → 리포트에 쓸 이름
    "llm_risk": "위험", "llm_uncertainty": "불확실성",
    "llm_outlook": "국내 증시 전망", "llm_policy_kr": "국내 금리", "llm_policy_us": "미국 금리",
    "llm_earn_lead": "반도체 실적", "llm_earn_mkt": "시장 전체 실적", "llm_macro_kr": "국내 경기",
    "llm_fx_krw": "원화", "llm_flow_foreign": "외국인 수급",
    "llm_outlook_ndx": "나스닥 전망", "llm_fed_policy": "연준 정책", "llm_inflation_us": "미국 물가",
    "llm_macro_us": "미국 경기", "llm_bigtech_earn": "빅테크 실적", "llm_ai_capex": "AI 투자", "llm_tariff_reg": "관세·규제",
}


def our_doc_id(r: dict) -> str:
    """정헌 님 문서 번호 → 우리 DB doc_id (한경은 리포트 번호, Tavily 기사는 주소로 만든 번호)."""
    if r.get("url"):
        return f"news:tavily:{hashlib.sha1(r['url'].encode()).hexdigest()[:12]}"
    return f"hankyung:{r['doc_id']}"


def group_quotes(rows: list[dict]) -> dict[str, list[dict]]:
    """문서별 인용 목록 [{label, score, quote}]. 원문 대조를 통과한 문장 인용만."""
    out: dict[str, list[dict]] = {}
    for r in rows:
        if r["element"] in LABELS and r["mentioned"] and r["evidence_checked"] == 1 and r["evidence"]:
            out.setdefault(our_doc_id(r), []).append(
                {"label": LABELS[r["element"]], "score": r["value"], "quote": r["evidence"]})
    return out


def main() -> None:
    require("DATABASE_URL", DATABASE_URL)
    if not sys.argv[1:]:
        raise SystemExit("리포트근거 ZIP 경로를 적어 주세요.")
    for path in sys.argv[1:]:
        with zipfile.ZipFile(path) as z:
            name = next(n for n in z.namelist() if n.endswith("doc_evidence.jsonl"))
            quotes = group_quotes([json.loads(line) for line in z.open(name) if line.strip()])
        with psycopg.connect(DATABASE_URL) as conn:
            hit = [len(q) for d, q in quotes.items() if conn.execute(
                "update documents set meta = coalesce(meta, '{}') || %s::jsonb where doc_id = %s",
                (json.dumps({"evidence": q}, ensure_ascii=False), d)).rowcount]
        print(f"{path}: 문서 {len(quotes)}개 중 DB 에 있는 {len(hit)}개에 인용 {sum(hit)}개 붙임")


if __name__ == "__main__":
    main()

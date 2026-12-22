"""만든 리포트를 reports 테이블에 저장하고 꺼냅니다."""
from datetime import date

import psycopg
from psycopg.types.json import Jsonb

from app.config import DATABASE_URL
from app.report.evidence import add_evidence
from app.report.predict import track_record
from app.report.snapshot import build_snapshot


def doc_texts(doc_ids: list[str]) -> dict[str, str]:
    """문서별 본문 (조각을 순서대로 이어 붙이고, 원문 대조를 마친 인용이 있으면 뒤에 더함)."""
    with psycopg.connect(DATABASE_URL) as conn:
        return dict(conn.execute(
            """select doc_id, string_agg(content, E'\\n' order by chunk_idx) || coalesce((
                 select E'\\n' || string_agg(q->>'quote', E'\\n') from documents d, jsonb_array_elements(d.meta->'evidence') q
                 where d.doc_id = chunks.doc_id), '')
               from chunks where doc_id = any(%s) group by doc_id""", (doc_ids,)).fetchall())


def load_report(as_of: date) -> dict | None:
    """저장된 아침 리포트가 있으면 돌려줍니다 (예전 저녁 형식은 무시하고 새로 만듦).

    근거 번호가 생기기 전에 저장한 리포트는 꺼낼 때 붙입니다 (DB에 저장된 원본은 그대로).
    """
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("select body from reports where as_of = %s and body->>'format' = 'morning'",
                           (as_of,)).fetchone()
    if not row or "evidence" in row[0]:
        return row[0] if row else None
    body = {"filings": build_snapshot(as_of)["filings"], **row[0]}  # 공시 건수도 예전에는 저장하지 않았음
    return add_evidence(body, doc_texts([s["doc_id"] for s in body["sources"]]), track_record(date.fromisoformat(body["base_date"])))


def save_report(as_of: date, body: dict) -> None:
    """리포트를 저장합니다. 같은 날짜의 아침 리포트는 덮어쓰고, 예전 저녁 리포트는 지우지 않으려고 그대로 둡니다.

    AI를 못 불러 코드가 쓴 리포트는 저장하지 않습니다 (저장하면 AI가 돌아와도 다시 만들지 않으므로).
    """
    if body.get("check", {}).get("writer") == "코드":
        return
    with psycopg.connect(DATABASE_URL) as conn:
        # shortcut: 저녁 리포트가 있는 날짜는 아침 리포트가 저장되지 않음 (매번 새로 만듦), 표 키를 (날짜, 형식)으로 바꾸면 해결
        conn.execute(
            """insert into reports (as_of, body) values (%s, %s)
               on conflict (as_of) do update set body = excluded.body, created_at = now()
               where reports.body->>'format' = 'morning'""",
            (as_of, Jsonb(body)))

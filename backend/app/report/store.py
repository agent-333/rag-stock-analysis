"""만든 리포트를 reports 테이블에 저장하고 꺼냅니다."""
from datetime import date

import psycopg
from psycopg.types.json import Jsonb

from app.config import DATABASE_URL


def load_report(as_of: date) -> dict | None:
    """저장된 아침 리포트가 있으면 돌려줍니다 (예전 저녁 형식은 무시하고 새로 만듦)."""
    with psycopg.connect(DATABASE_URL) as conn:
        row = conn.execute("select body from reports where as_of = %s and body->>'format' = 'morning'",
                           (as_of,)).fetchone()
    return row[0] if row else None


def save_report(as_of: date, body: dict) -> None:
    """리포트를 저장합니다 (같은 날짜가 있으면 덮어씀)."""
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute(
            """insert into reports (as_of, body) values (%s, %s)
               on conflict (as_of) do update set body = excluded.body, created_at = now()""",
            (as_of, Jsonb(body)))

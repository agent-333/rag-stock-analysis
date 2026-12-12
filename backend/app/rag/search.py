"""질문 하나로 하이브리드 검색(키워드 + 의미)을 합니다. 기준일(as_of) 이후 문서는 나오지 않습니다.

시험: cd backend && .venv/bin/python -m app.rag.search "외국인 반도체 순매도" 2026-11-30
"""
import sys
from datetime import date

import psycopg
from psycopg.rows import dict_row

from app.config import DATABASE_URL, require
from app.rag.embed import embed
from app.rag.text import search_tokens


def hybrid_search(query: str, as_of: date, k: int = 8, categories: list[str] | None = None) -> list[dict]:
    """DB 의 hybrid_search 함수를 불러 상위 k개 조각을 돌려줍니다 (doc_id, title, broker, published_at, content, score)."""
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        return conn.execute(
            "select * from hybrid_search(%s, %s::extensions.halfvec, %s, %s, %s)",
            (search_tokens(query), embed([query])[0], as_of, k, categories),
        ).fetchall()


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "외국인 순매도 반도체"
    d = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today()
    for r in hybrid_search(q, d):
        print(f"{r['score']:.4f} {r['published_at']} [{r['broker']}] {r['title']}\n    {r['content'][:120]}")

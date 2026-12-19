"""질문 하나로 하이브리드 검색(키워드 + 의미)을 합니다. 기준일(as_of) 이후 문서는 나오지 않습니다.

시험: cd backend && .venv/bin/python -m app.rag.search "외국인 반도체 순매도" 2026-11-30
"""
import sys
from datetime import date, datetime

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



def news_search(queries: list[str], since: datetime, until: datetime, k: int = 8) -> list[dict]:
    """since~until 사이에 나온 뉴스 중 질문들과 뜻이 가까운 k개 (hybrid_search 결과와 같은 모양)."""
    require("DATABASE_URL", DATABASE_URL)
    best: dict[str, dict] = {}
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        for vec in embed(queries) if queries else []:
            rows = conn.execute(
                """select d.doc_id, d.title, d.broker, d.published_at, c.content,
                          -(c.embedding <#> %s::extensions.halfvec) as score
                   from documents d join chunks c using (doc_id)
                   where d.source = 'news' and (d.meta->>'published_ts')::timestamptz between %s and %s
                   order by score desc limit %s""", (vec, since, until, k)).fetchall()
            for r in rows:
                if r["doc_id"] not in best or r["score"] > best[r["doc_id"]]["score"]:
                    best[r["doc_id"]] = r
    return sorted(best.values(), key=lambda r: -r["score"])[:k]


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "외국인 순매도 반도체"
    d = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today()
    for r in hybrid_search(q, d):
        print(f"{r['score']:.4f} {r['published_at']} [{r['broker']}] {r['title']}\n    {r['content'][:120]}")

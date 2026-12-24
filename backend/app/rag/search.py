"""질문 하나로 하이브리드 검색(키워드 + 의미)을 합니다. 기준일(as_of) 이후 문서는 나오지 않습니다.

시험: cd backend && .venv/bin/python -m app.rag.search "외국인 반도체 순매도" 2026-11-30
"""
import re
import sys
from datetime import date, datetime
from itertools import zip_longest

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
    """since~until 사이에 나온 뉴스 중 질문들과 뜻이 가까운 k개 (hybrid_search 결과와 같은 모양).

    질문마다 1등, 2등…을 돌아가며 뽑아 한 주제가 자리를 다 차지하지 않게 한다.
    """
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        ranked = [conn.execute(
                """select d.doc_id, d.title, d.broker, d.published_at, c.content,
                          -(c.embedding <#> %s::extensions.halfvec) as score
                   from documents d join chunks c using (doc_id)
                   where d.source = 'news' and (d.meta->>'published_ts')::timestamptz between %s and %s
                   order by score desc limit %s""", (vec, since, until, k)).fetchall()
            for vec in (embed(queries) if queries else [])]
    return take_turns(ranked, k)


def evidence_docs(base: date, since: datetime, until: datetime, k: int = 3) -> list[dict]:
    """원문 대조를 마친 인용(meta.evidence, 정헌 님 자료)이 있는 문서: 어제(base) 리포트 k개 + since~until 뉴스 k개.

    여러 주제를 다룬 문서부터 고른다. 이런 자료가 없는 날은 빈 목록.
    """
    require("DATABASE_URL", DATABASE_URL)
    pick = """select doc_id, title, broker, published_at, source, meta->'evidence' as quotes from documents
              where meta ? 'evidence' and {} order by jsonb_array_length(meta->'evidence') desc, doc_id limit %s"""
    with psycopg.connect(DATABASE_URL, row_factory=dict_row) as conn:
        return (conn.execute(pick.format("source <> 'news' and published_at = %s"), (base, k)).fetchall()
                + conn.execute(pick.format("source = 'news' and (meta->>'published_ts')::timestamptz between %s and %s"),
                               (since, until, k)).fetchall())


def take_turns(ranked: list[list[dict]], k: int) -> list[dict]:
    """질문별 순위 목록에서 돌아가며 한 건씩, 같은 제목(지면·온라인 중복)은 한 번만 k개."""
    picked: dict[str, dict] = {}
    for row in zip_longest(*ranked):
        for r in filter(None, row):
            picked.setdefault(re.sub(r"\W", "", r["title"]), r)
    return list(picked.values())[:k]


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "외국인 순매도 반도체"
    d = date.fromisoformat(sys.argv[2]) if len(sys.argv) > 2 else date.today()
    for r in hybrid_search(q, d):
        print(f"{r['score']:.4f} {r['published_at']} [{r['broker']}] {r['title']}\n    {r['content'][:120]}")

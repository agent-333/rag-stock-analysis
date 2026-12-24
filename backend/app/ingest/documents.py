"""공유 드라이브의 한경컨센서스 리포트 PDF 를 documents / chunks 테이블에 넣습니다.

실행: cd backend && .venv/bin/python -m app.ingest.documents [폴더이름 일부] [--since 날짜] [--category 분류] [--limit N]
  예) .venv/bin/python -m app.ingest.documents 2026.06.09 --limit 20
      .venv/bin/python -m app.ingest.documents 2026.01.01 --since 2026-05-01 --category 시장
이미 넣은 문서는 건너뛰므로 끊겨도 다시 실행하면 이어서 넣습니다.
"""
import argparse
import csv
import json
import re
import time
import unicodedata
from pathlib import Path

import psycopg
import pymupdf

from app.config import DATA_DIR, DATABASE_URL, require
from app.rag.embed import embed
from app.rag.text import chunk_text, search_tokens

CATEGORIES = ("시장", "경제", "산업", "파생")  # 지수 관련 먼저 (12/12 결정). 기업은 나중에
STOP_MB = 0  # 0 = 안 멈춤 (로컬 DB는 용량 한도 없음). 무료 클라우드 DB(500MB)에 넣을 땐 400
NAME_RE =re.compile(r"^(\d{4}-\d{2}-\d{2})_([^_]+)_(.*)_(\d+)\.pdf$")


def nfc(s: str) -> str:
    """구글 드라이브의 한글 파일 이름(자모 분리형)을 일반 형태로 맞춥니다."""
    return unicodedata.normalize("NFC", s)


def hankyung_dirs() -> list[Path]:
    """한경 폴더들. 폴더 이름이 자모 분리형(NFD)이면 glob('한경*')에 안 걸려서 직접 비교합니다."""
    return [d for d in DATA_DIR.iterdir() if d.is_dir() and nfc(d.name).startswith("한경")]


def load_meta() -> dict[str, dict]:
    """한경 '리포트목록' JSON 을 report_idx → 행 으로 읽습니다 (있는 폴더만)."""
    meta: dict[str, dict] = {}
    for f in (f for d in hankyung_dirs() for f in d.glob("*/리포트목록*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")):
            meta[str(r["report_idx"])] = r
    # 1~6월 폴더는 목록이 CSV (리포트번호 열). 파일 이름에서 빠진 ':' 등을 살린 제목을 쓰려고 읽음
    for f in (f for d in hankyung_dirs() for f in d.glob("목록_*.csv")):
        with f.open(encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                meta.setdefault(r.get("리포트번호") or r["report_idx"], r)  # 2024~2025 추가본 목록은 report_idx 열
    return meta


def find_pdfs(folder_hint: str, since: str = "", only: str = "") -> list[tuple[Path, str]]:
    """대상 PDF 와 그 분류(시장·경제·산업·파생)를 최신 날짜 순으로 찾습니다.

    since: 'YYYY-MM-DD' 이후 작성분만 (파일 이름 앞 날짜로 비교), only: 이 분류만.
    """
    found = []
    for p in (p for d in hankyung_dirs() for p in d.glob("**/*.pdf")):
        parts = [nfc(x) for x in p.relative_to(DATA_DIR).parts]
        if folder_hint and folder_hint not in parts[0]:
            continue
        cat = next((c for c in CATEGORIES if c in parts[1:-1]), None)
        if only and cat != only:
            continue
        if since and nfc(p.name)[:10] < since:
            continue
        if cat:
            found.append((p, cat))
    return sorted(found, key=lambda x: nfc(x[0].name), reverse=True)


def document_row(path: Path, category: str, meta: dict[str, dict]) -> dict | None:
    """파일 이름(작성일_증권사_제목_번호.pdf)과 목록 JSON 으로 documents 행을 만듭니다."""
    m = NAME_RE.match(nfc(path.name))
    if not m:
        return None
    day, broker, title, idx = m.groups()
    info = meta.get(idx, {})
    parts = [nfc(x) for x in path.relative_to(DATA_DIR).parts]
    sub = parts[parts.index(category) + 1] if category == "파생" else category
    return {
        "doc_id": f"hankyung:{idx}", "source": "hankyung", "category": category,
        "published_at": info.get("작성일", day), "title": info.get("제목") or title,
        "broker": info.get("증권사", broker), "company": info.get("종목명"),
        "file_path": "/".join(parts),
        "meta": json.dumps({"분류": info.get("분류", sub), "작성자": info.get("작성자")}, ensure_ascii=False),
    }


def pdf_text(path: Path) -> str:
    """PDF 전체 페이지의 글자를 뽑습니다."""
    with pymupdf.open(path) as doc:
        # 일부 PDF 는 글자 사이에 NUL(0x00)이 섞여 나오는데, Postgres 글자 칸에는 넣을 수 없어 지움
        return "\n".join(page.get_text() for page in doc).replace("\x00", "")


def main() -> None:
    """PDF → 조각 → 형태소·벡터 → DB 저장을 문서 단위로 반복합니다."""
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?", default="", help="한경 폴더 이름 일부 (예: 2026.06.09)")
    ap.add_argument("--since", default="", help="이 날짜(YYYY-MM-DD) 이후 리포트만")
    ap.add_argument("--category", default="", choices=("", *CATEGORIES), help="이 분류만")
    ap.add_argument("--limit", type=int, default=0, help="이번에 넣을 최대 문서 수 (시험용)")
    args = ap.parse_args()
    require("DATABASE_URL", DATABASE_URL)

    meta = load_meta()
    pdfs = find_pdfs(args.folder, args.since, args.category)
    # autocommit: 아래 conn.transaction() 이 문서 1개마다 바로 저장되게 함 (끊겨도 넣은 건 남음)
    with psycopg.connect(DATABASE_URL, autocommit=True) as conn:
        done_ids = {r[0] for r in conn.execute("select doc_id from documents where source = 'hankyung'")}
        todo = [(p, c) for p, c in pdfs if (row := document_row(p, c, meta)) and row["doc_id"] not in done_ids]
        if args.limit:
            todo = todo[: args.limit]
        print(f"대상 PDF {len(pdfs)}개 중 새로 넣을 것 {len(todo)}개")

        start, n_chunks = time.time(), 0
        for i, (path, cat) in enumerate(todo, 1):
            doc = document_row(path, cat, meta)
            try:
                chunks = chunk_text(pdf_text(path))
            except Exception as e:  # 깨진 PDF 는 건너뛰고 기록만
                print(f"  건너뜀(읽기 실패): {doc['file_path']} ({e})")
                continue
            vectors = embed(chunks) if chunks else []
            with conn.transaction():
                conn.execute(
                    """insert into documents (doc_id, source, category, published_at, title, broker, company, file_path, meta)
                       values (%(doc_id)s, %(source)s, %(category)s, %(published_at)s, %(title)s, %(broker)s,
                               %(company)s, %(file_path)s, %(meta)s)""", doc)
                conn.cursor().executemany(
                    """insert into chunks (doc_id, chunk_idx, content, fts, embedding, published_at, category)
                       values (%s, %s, %s, to_tsvector('simple', %s), %s::extensions.halfvec, %s, %s)""",
                    [(doc["doc_id"], j, c, search_tokens(f"{doc['title']} {c}"), v, doc["published_at"], cat)
                     for j, (c, v) in enumerate(zip(chunks, vectors))])
            n_chunks += len(chunks)
            if i % 25 == 0 or i == len(todo):
                mb = conn.execute("select pg_database_size(current_database()) / 1e6").fetchone()[0]
                print(f"  {i}/{len(todo)} 문서, 조각 {n_chunks}개, {time.time() - start:.0f}초, DB {mb:.0f}MB", flush=True)
                if STOP_MB and mb > STOP_MB:
                    raise SystemExit(f"DB가 {STOP_MB}MB를 넘어 멈춥니다 (STOP_MB 설정).")


if __name__ == "__main__":
    main()

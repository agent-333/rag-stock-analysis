"""DB 접속과 데이터 폴더를 확인합니다. 비밀값은 출력하지 않습니다.

실행: cd backend && .venv/bin/python -m app.db.check
"""
import psycopg

from app.config import DATA_DIR, DATABASE_URL, require


def main() -> None:
    """DATABASE_URL 로 접속해 테이블별 행 수를, DATA_DIR 의 폴더 목록을 보여 줍니다."""
    require("DATABASE_URL", DATABASE_URL)
    with psycopg.connect(DATABASE_URL, connect_timeout=10) as conn:
        for table in ("series", "observations", "documents", "chunks"):
            n = conn.execute(f"select count(*) from {table}").fetchone()[0]
            print(f"DB 접속 OK · {table}: {n}행")

    require("DATA_DIR", DATA_DIR)
    if not DATA_DIR.is_dir():
        raise SystemExit("DATA_DIR 폴더를 찾을 수 없습니다. 구글 드라이브 데스크톱 앱이 켜져 있는지 확인하세요.")
    for p in sorted(DATA_DIR.iterdir()):
        if p.is_dir():
            print(f"데이터 폴더 OK · {p.name}")


if __name__ == "__main__":
    main()

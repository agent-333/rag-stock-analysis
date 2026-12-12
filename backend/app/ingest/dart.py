"""공유 드라이브의 DART 공시 목록(JSON)을 filings 테이블에 넣습니다. 원문은 넣지 않습니다.

실행: cd backend && .venv/bin/python -m app.ingest.dart
여러 번 실행해도 이미 있는 접수번호는 건너뜁니다.
"""
import json
import re
from datetime import date

import psycopg

from app.config import DATA_DIR, DATABASE_URL, require

MARKETS = ("Y", "K")  # 코스피, 코스닥
# 건수는 많고 시황과는 거리가 먼 반복 공시 (무료 DB 용량 절약)
NOISE = ("임원ㆍ주요주주특정증권등소유상황보고서", "주식등의대량보유상황보고서", "투자설명서", "일괄신고",
         "증권발행실적보고서", "의결권대리행사권유", "주주명부폐쇄", "대규모기업집단현황공시", "기업설명회", "독립이사")


def parse_filings(rows: list[dict]) -> list[tuple]:
    """DART 목록 행 → (접수번호, 접수일, 회사, 종목코드, 시장, 제목). 상장사·비반복 공시만."""
    out = []
    for r in rows:
        name = re.sub(r"\s+", " ", r["report_nm"]).strip()
        if r["corp_cls"] not in MARKETS or any(n in name for n in NOISE):
            continue
        d = r["rcept_dt"]
        out.append((r["rcept_no"], date(int(d[:4]), int(d[4:6]), int(d[6:])), r["corp_name"],
                    r["stock_code"] or None, r["corp_cls"], name))
    return out


def main() -> None:
    """목록 JSON 을 모두 읽어 filings 에 넣고 건수를 보여 줍니다."""
    require("DATABASE_URL", DATABASE_URL)
    files = sorted(DATA_DIR.glob("OpenDART*/목록/*.json"))
    if not files:
        raise SystemExit("DATA_DIR 안에서 'OpenDART…/목록/*.json' 을 찾지 못했습니다.")
    rows = parse_filings([r for f in files for r in json.loads(f.read_text(encoding="utf-8"))])
    with psycopg.connect(DATABASE_URL) as conn:
        conn.cursor().executemany(
            """insert into filings (rcept_no, rcept_dt, corp_name, stock_code, market, report_nm)
               values (%s, %s, %s, %s, %s, %s) on conflict (rcept_no) do nothing""", rows)
        n, lo, hi = conn.execute("select count(*), min(rcept_dt), max(rcept_dt) from filings").fetchone()
    print(f"완료: 파일 {len(files)}개 → 대상 {len(rows)}건, DB filings {n}건 ({lo} ~ {hi})")


if __name__ == "__main__":
    main()

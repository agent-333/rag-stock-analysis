"""KOSPI 재무 에이전트의 입력 블록을 2024년부터로 넓혀 다시 만든다 (기존 2026년 캐시·결과는 건드리지 않음).

사용: python fin_kospi_3y_build.py <단계> [결과 폴더]   단계: cache | blocks | compare (fin_agent 폴더에서 실행)
- cache  : WORK/fin_cache_3y 에 준비 자료를 만든다 (주가 2023-09~, 공시 목록 2023-12~2026-11, 잠정실적 원문 값)
- blocks : <결과 폴더>/{yongju,facts} 에 공시·실적·사실 블록과 회사 사실을 쓴다. 첫 분기 = 2023Q4
- compare: 새 블록의 2026년 행을 기존 outputs/fin_v1/yongju 와 비교한다

코드의 2026 고정값(START, 목록 달, 첫 분기, 공시 폴더)은 이 파일에서만 바꿔 끼운다. 라이브러리 기본값은 그대로다.
"""
import json
import shutil
import sys
from pathlib import Path

import duckdb

from fin import disclosure_block as dis
from fin import earnings_block as ern
from fin import extract, facts
from fin import facts_block as fct
from fin._paths import DRIVE_DIR, OUTPUTS_DIR, WORK_DIR

OLD = WORK_DIR / "fin_cache"
C3 = WORK_DIR / "fin_cache_3y"
HIST_DART = WORK_DIR / "kr_2024_2025" / "dart"           # 목록 2023-12~2025-12, 원문(새로 받은 것)
DRIVE_DART = DRIVE_DIR / "OpenDART 공시 (2026.01.01~2026.11.30)"
LISTS = WORK_DIR / "fin_dart_3y"                          # 두 곳의 목록을 한 폴더에 모은 것
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("fin_kospi_3y")
FIRST_Q = "2023Q4"   # 공시 목록(2023-12-01~)이 처음부터 덮는 첫 시즌: 2023년 4분기 실적(2024-01 발표)
MONTHS = ["2023-12"] + [f"{y}-{m:02d}" for y in (2024, 2025) for m in range(1, 13)] + [f"2026-{m:02d}" for m in range(1, 12)]


def set_first_quarter() -> None:
    dis.FIRST_QUARTER = FIRST_Q
    dis.PARAMS["first_quarter"] = FIRST_Q
    ern.PARAMS["first_quarter"] = FIRST_Q
    fct.PARAMS["first_quarter"] = FIRST_Q


def build_cache() -> None:
    C3.mkdir(parents=True, exist_ok=True)
    extract.STK_FILES = [f"kospi_stk_{y}0101_{y}1231.csv" for y in (2023, 2024, 2025)] + [
        "kospi_stk_20260101_20260630.csv", "kospi_stk_20260701_20261130.csv"]
    extract.START = "20230901"   # 2024-01 세션 계산에 필요한 앞 여유
    print("stocks", extract.build_stocks(C3), flush=True)
    stk = (C3 / "kospi_stk_daily.parquet").as_posix()
    duckdb.sql(f"copy (select d, sum(cap) kospi_cap, count(*) n from read_parquet('{stk}') group by d order by d) "
               f"to '{(C3 / 'kospi_total.parquet').as_posix()}'")
    for f in ("kospi_valuation.parquet", "kospi_listing.parquet", "kospi_total_all.parquet", "fwd_ibks.json"):
        shutil.copy2(OLD / f, C3 / f)

    # 2023-12~2025-12 는 새로 받은 목록·원문으로 만들고, 2026년 행은 기존 캐시(같은 코드가 만든 것)를 그대로 붙인다.
    # 2026년 원문을 드라이브에서 다시 읽지 않기 위해서다.
    extract.LIST_MONTHS = [m for m in MONTHS if m < "2026-01"]
    extract.DART = HIST_DART
    print("disclosure(과거분)", extract.build_disclosure(C3), flush=True)
    hist = json.loads((C3 / "dis_filings.json").read_text(encoding="utf-8"))
    cur = json.loads((OLD / "dis_filings.json").read_text(encoding="utf-8"))
    assert max(r["rcept_dt"] for r in hist) < min(r["rcept_dt"] for r in cur)
    (C3 / "dis_filings.json").write_text(json.dumps(hist + cur, ensure_ascii=False), encoding="utf-8")
    kinds = {}
    for r in hist + cur:
        k = (r["rcept_dt"][:4], r["kind"]); kinds[k] = kinds.get(k, 0) + 1
    print("공시 수(연도, 종류)", dict(sorted(kinds.items())), flush=True)
    bad = [r for r in hist if r["kind"] == "prelim" and (r.get("read_error") or r.get("parse_error"))]
    print("과거 잠정실적 중 못 읽은 것", len(bad), "/", sum(r["kind"] == "prelim" for r in hist), flush=True)


def build_blocks() -> None:
    set_first_quarter()
    y = OUT / "yongju"
    print("dis", dis.write(y, C3), flush=True)
    print("ern", ern.write(y, C3), flush=True)
    print("fct", fct.write(y, C3), flush=True)
    print("facts", facts.run(OUT / "facts", C3), flush=True)
    old = OUTPUTS_DIR / "fin_v1" / "yongju"
    for f in ("fin_idx_kospi_daily.json", "fin_fwd_kospi_daily.json"):   # 지수 블록은 2016~, 예상 EPS 블록은 2026년뿐
        shutil.copy2(old / f, y / f)


def compare() -> None:
    old = OUTPUTS_DIR / "fin_v1" / "yongju"
    new = OUT / "yongju"
    for name in ("fin_dis_kospi_daily.json", "fin_ern_kospi_daily.json", "fin_fct_kospi_daily.json"):
        o = {r["date"]: r["values"] for r in json.loads((old / name).read_text(encoding="utf-8"))["rows"]}
        nrows = json.loads((new / name).read_text(encoding="utf-8"))["rows"]
        n = {r["date"]: r["values"] for r in nrows}
        years = {}
        for r in nrows:
            years.setdefault(r["date"][:4], [0, 0])
            years[r["date"][:4]][0] += 1
            years[r["date"][:4]][1] += any(v is not None for k, v in r["values"].items() if "season" not in k)
        diff: dict[str, int] = {}
        days = set()
        for d, ov in o.items():
            nv = n.get(d)
            if nv is None:
                diff["(날짜 없음)"] = diff.get("(날짜 없음)", 0) + 1
                continue
            for k, a in ov.items():
                b = nv.get(k)
                if a != b and not (isinstance(a, float) and isinstance(b, float) and abs(a - b) < 1e-6):
                    diff[k] = diff.get(k, 0) + 1
                    days.add(d)
        print(f"{name}: 새 {len(nrows)}행 {nrows[0]['date']}~{nrows[-1]['date']} | 연도별 (행, 값 있는 날) {years}")
        print(f"   2026년 {len(o)}일 중 기존과 다른 날 {len(days)}일, 칸별 {dict(sorted(diff.items(), key=lambda x: -x[1])[:8]) or '없음'}")


if __name__ == "__main__":
    {"cache": build_cache, "blocks": build_blocks, "compare": compare}[sys.argv[1]]()

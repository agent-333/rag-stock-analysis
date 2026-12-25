"""수집 결과 검증. 폴더를 직접 읽어 통과/실패 보고서와 파일 목록을 만든다.

    python verify_all.py            # VERIFY_REPORT.md, MANIFEST.json 생성
    python verify_all.py --deep     # zip 전체 CRC 검사 포함 (몇 분 더 걸림)
    python verify_all.py --no-hash  # 파일 해시 생략 (빠른 중간 점검용)
    python verify_all.py --docs     # 문서 3년치만 검사 (EDGAR 실적 8-K, Finnhub 뉴스, Tavily)

판정: PASS(통과), WARN(확인 필요), FAIL(수집 미완료 또는 오류), SKIP(아직 받지 않음).
FAIL이 하나라도 있으면 종료 코드 1. Drive에 올리기 전에 FAIL이 0인지 확인한다.

확인 항목
- 완전성: 받기로 한 시리즈·분기·영업일·티커가 다 처리됐는지
- 기간  : 날짜가 기획 범위 안인지 (시세 2016-07-01 ~ 2026-06-30, 문서 2023-12-10 ~ 2026-12-09)
- 무결성: zip이 열리는지, JSON·JSONL이 끝까지 읽히는지, 중복이 없는지
- 보안  : 받은 파일 안에 .env의 키나 연락처가 들어가지 않았는지
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import sys
import zipfile
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START, END = date(2016, 7, 1), date(2026, 6, 30)
DOC_START, DOC_END = date(2023, 12, 10), date(2026, 12, 9)   # 문서 3년치
LOOKBACK_START = START - timedelta(days=400)

results: list[tuple[str, str, str, str]] = []   # (출처, 항목, 판정, 설명)


def add(source: str, item: str, status: str, detail: str) -> None:
    results.append((source, item, status, detail))
    print(f"  [{status:4}] {source} / {item}: {detail}")


def check(source: str, item: str, ok: bool, detail: str, fail: str = "FAIL") -> None:
    add(source, item, "PASS" if ok else fail, detail)


def load_module(rel: str):
    spec = importlib.util.spec_from_file_location(rel.replace("/", "_"), ROOT / rel)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)   # type: ignore[union-attr]
    return mod


def read_jsonl(path: Path):
    """(행 목록, 깨진 줄 수)."""
    rows, bad = [], 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def universe() -> list[str]:
    p = ROOT / "universe" / "us_tickers.json"
    if not p.exists():
        return []
    return list(dict.fromkeys(r["ticker"] for r in json.loads(p.read_text(encoding="utf-8"))["tickers"]))


# ---------------------------------------------------------------- FRED
def verify_fred() -> None:
    src, d = "FRED", ROOT / "fred" / "data"
    if not d.exists():
        return add(src, "수집", "SKIP", "fred/data 없음")
    expected = {s[0]: s[2] for s in load_module("fred/download_fred.py").SERIES}
    missing = [s for s in expected if not (d / f"{s}.json").exists()]
    check(src, "시리즈 수", not missing, f"{len(expected) - len(missing)}/{len(expected)}개" + (f", 없음: {missing}" if missing else ""))
    late, short, stale, future_rt = [], [], [], []
    for sid, mode in expected.items():
        p = d / f"{sid}.json"
        if not p.exists():
            continue
        obs = json.loads(p.read_text(encoding="utf-8"))["observations"]
        if not obs:
            short.append(sid)
            continue
        dates = [o["date"] for o in obs]
        if max(dates) > END.isoformat():
            late.append(sid)
        if min(dates) > START.isoformat():
            short.append(sid)
        if max(dates) < (END - timedelta(days=200)).isoformat():
            stale.append(sid)
        if mode == "vintage" and any(o["realtime_start"] > END.isoformat() for o in obs):
            future_rt.append(sid)
    check(src, "종료일 이후 값 없음", not late, "전부 2026-06-30 이하" if not late else f"초과: {late}")
    check(src, "시작일 포함", not short, "전부 2016-07-01 이전부터" if not short else f"시작이 늦거나 비어 있음: {short}")
    check(src, "최근 값 있음", not stale, "전부 종료일 200일 이내 값 있음" if not stale else f"오래됨: {stale}", "WARN")
    check(src, "종료일 이후 개정 없음", not future_rt, "vintage 전부 realtime_start <= 종료일" if not future_rt else f"초과: {future_rt}")


# ---------------------------------------------------------------- EDGAR
def quarters(start: date, end: date) -> list[str]:
    out, y, q = [], start.year, (start.month - 1) // 3 + 1
    while (y, q) <= (end.year, (end.month - 1) // 3 + 1):
        out.append(f"{y}q{q}")
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)
    return out


def zip_ok(path: Path, deep: bool, need: list[str] | None = None) -> str | None:
    """문제가 있으면 설명, 없으면 None."""
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if not names:
                return "빈 zip"
            if need and (lack := [n for n in need if n not in names]):
                return f"없는 파일 {lack}"
            if deep and (bad := z.testzip()):
                return f"CRC 오류 {bad}"
    except zipfile.BadZipFile:
        return "zip 형식 아님"
    return None


def verify_edgar(deep: bool, docs_only: bool = False) -> None:
    src, d = "EDGAR", ROOT / "sec_edgar" / "data"
    if not d.exists():
        return add(src, "수집", "SKIP", "sec_edgar/data 없음")
    if not docs_only:
        verify_edgar_bulk_insider(d, src, deep)
    verify_edgar_earnings(d, src)


def verify_edgar_bulk_insider(d: Path, src: str, deep: bool) -> None:
    for name in ("submissions.zip", "companyfacts.zip"):
        p = d / "bulk" / name
        if not p.exists():
            add(src, name, "FAIL", "없음")
        elif (d / "bulk" / (name + ".part")).exists():
            add(src, name, "FAIL", "받다 만 .part 파일이 있음")
        else:
            err = zip_ok(p, deep)
            check(src, name, err is None, f"{p.stat().st_size / 1e9:.2f}GB" + ("" if deep else " (CRC는 --deep)") if not err else err)
    want = quarters(START, END)
    problems = []
    for q in want:
        p = d / "insider" / f"{q}_form345.zip"
        if not p.exists():
            problems.append(f"{q} 없음")
        elif err := zip_ok(p, deep, ["SUBMISSION.tsv", "NONDERIV_TRANS.tsv", "REPORTINGOWNER.tsv"]):
            problems.append(f"{q} {err}")
    check(src, "내부자 거래 분기", not problems, f"{len(want) - len(problems)}/{len(want)}개 분기 ({want[0]} ~ {want[-1]})" + (f", 문제: {problems[:5]}" if problems else ""))



def verify_edgar_earnings(d: Path, src: str) -> None:
    e = d / "8k_earnings"
    if not e.exists():
        return add(src, "실적 8-K", "FAIL", "8k_earnings 없음")
    days_done = set((e / "_days_done.txt").read_text(encoding="utf-8").split()) if (e / "_days_done.txt").exists() else set()
    weekdays = [DOC_START + timedelta(n) for n in range((DOC_END - DOC_START).days + 1)]
    weekdays = [x.isoformat() for x in weekdays if x.weekday() < 5]
    lack = [x for x in weekdays if x not in days_done]
    check(src, "실적 8-K 영업일", not lack, f"{len(weekdays) - len(lack)}/{len(weekdays)}일 처리" + (f", 남음: {lack[:5]}..." if lack else ""))
    if (e / "manifest.jsonl").exists():
        rows, bad = read_jsonl(e / "manifest.jsonl")
        check(src, "실적 목록 읽기", bad == 0, f"{len(rows):,}행, 실적 공시 {len({r['accession'] for r in rows}):,}건" + (f", 깨진 줄 {bad}" if bad else ""))
        out_range = [r for r in rows if not (DOC_START.isoformat() <= (r.get("filing_date") or "") <= DOC_END.isoformat())]
        check(src, "실적 접수일 범위", not out_range, f"전부 {DOC_START} ~ {DOC_END}" if not out_range else f"범위 밖 {len(out_range)}건")
        gone = [r["file"] for r in rows if not (e / r["file"]).exists() or (e / r["file"]).stat().st_size == 0]
        check(src, "실적 첨부 파일", not gone, "목록의 파일이 전부 있음" if not gone else f"없거나 빈 파일 {len(gone)}개")
        dup = len(rows) - len({r["file"] for r in rows})
        check(src, "실적 첨부 중복", dup == 0, "중복 없음" if not dup else f"중복 {dup}행")
        no_time = sum(1 for r in rows if not r.get("accepted_et"))
        check(src, "접수 시각", no_time == 0, "전부 있음" if not no_time else f"없는 행 {no_time}개", "WARN")


# ---------------------------------------------------------------- Finnhub
def verify_finnhub(parts: tuple[str, ...] = ("news", "insider_sentiment")) -> None:
    src, d = "Finnhub", ROOT / "finnhub" / "data"
    if not d.exists():
        return add(src, "수집", "SKIP", "finnhub/data 없음")
    uni = universe()
    for part in parts:
        done_p, skip_p, data_p = d / f"_{part}_done.txt", d / f"_{part}_skipped.txt", d / f"{part}.jsonl"
        if part == "news":
            # 무료 플랜은 수집일 기준 1년 전까지만 줘서 시작일이 DOC_START보다 늦다.
            # 실제로 요청한 가장 이른 날짜부터 DOC_END까지 티커마다 빈 날짜가 없는지 본다.
            fm = load_module("finnhub/download_finnhub.py")
            cov = fm.news_covered(done_p)
            starts = [min(s for s, _ in v) for v in cov.values()]
            n_start = max(DOC_START, min(starts)) if starts else DOC_START
            left = [t for t in uni if fm.news_gaps(cov.get(t, []), n_start, DOC_END)]
            check(src, "news 티커", not left, f"{len(uni) - len(left):,}/{len(uni):,}개가 {n_start} ~ {DOC_END} 처리")
        else:
            done = set(done_p.read_text(encoding="utf-8").split()) if done_p.exists() else set()
            left = [t for t in uni if t not in done]
            check(src, f"{part} 티커", not left, f"{len(uni) - len(left):,}/{len(uni):,}개 처리")
        if skip_p.exists():
            reasons = Counter(line.split("\t", 1)[-1][:40] for line in skip_p.read_text(encoding="utf-8").splitlines() if line)
            n = sum(reasons.values())
            if n:
                check(src, f"{part} 거부", n <= len(uni) * 0.2, f"{n:,}개, 사유: {dict(reasons.most_common(3))}", "WARN")
        if not data_p.exists():
            add(src, f"{part} 데이터", "FAIL", "파일 없음")
            continue
        rows, bad = read_jsonl(data_p)
        check(src, f"{part} 읽기", bad == 0, f"{len(rows):,}행, 티커 {len({r.get('ticker') for r in rows}):,}개" + (f", 깨진 줄 {bad}" if bad else ""))
        if part == "news":
            lo, hi = DOC_START.isoformat(), (DOC_END + timedelta(days=1)).isoformat()
            off = sum(1 for r in rows if not (lo <= r.get("published_at", "")[:10] <= hi))
            check(src, "news 기간", off <= len(rows) * 0.01, f"범위 밖 {off:,}건 / {len(rows):,}건", "WARN")
            dup = len(rows) - len({(r.get("ticker"), r.get("id")) for r in rows})
            check(src, "news 중복", dup == 0, "중복 없음" if not dup else f"중복 {dup:,}행", "WARN")
        else:
            late = sum(1 for r in rows if (r.get("year", 0), r.get("month", 0)) > (END.year, END.month))
            check(src, "insider_sentiment 기간", late == 0, "전부 2026-06 이하" if not late else f"종료월 이후 {late:,}행 (쓸 때 잘라낼 것)", "WARN")


# ---------------------------------------------------------------- Tavily
def verify_tavily() -> None:
    src, d = "Tavily", ROOT / "tavily" / "data"
    if not d.exists():
        return add(src, "수집", "SKIP", "tavily/data 없음")
    mod = load_module("tavily/download_tavily.py")
    done = set((d / "_done.txt").read_text(encoding="utf-8").split()) if (d / "_done.txt").exists() else set()
    left = [(qid, s, e) for qid, _ in mod.QUERIES for s, e in mod.pending_windows(qid, DOC_START, DOC_END, 14, done)]
    n_all = len(mod.QUERIES) * len(mod.windows(DOC_START, DOC_END, 14))
    check(src, "질의·기간", not left, f"{DOC_START} ~ {DOC_END}, 남은 검색 {len(left)}회 / 전체 약 {n_all}회")
    if not (d / "results.jsonl").exists():
        return add(src, "결과", "FAIL", "results.jsonl 없음")
    rows, bad = read_jsonl(d / "results.jsonl")
    check(src, "읽기", bad == 0 and bool(rows), f"{len(rows):,}건" + (f", 깨진 줄 {bad}" if bad else ""))
    lo, hi = (DOC_START - timedelta(1)).isoformat(), (DOC_END + timedelta(1)).isoformat()
    off = sum(1 for r in rows if not (lo <= r["published_at"][:10] <= hi))
    check(src, "게시일 범위", off == 0, f"전부 {DOC_START} ~ {DOC_END} (앞뒤 하루 허용)" if not off else f"범위 밖 {off}건")
    dup = len(rows) - len({r["url"] for r in rows})
    check(src, "URL 중복", dup == 0, "중복 없음" if not dup else f"중복 {dup}건")
    body = sum(1 for r in rows if r.get("raw_content"))
    check(src, "본문", body >= len(rows) * 0.5, f"본문 있는 기사 {body:,}/{len(rows):,}건", "WARN")
    per_q = Counter(r["query_id"] for r in rows)
    empty = [qid for qid, _ in mod.QUERIES if per_q[qid] == 0]
    check(src, "질의별 결과", not empty, f"질의별 건수 {dict(per_q)}" if not empty else f"결과 없는 질의: {empty}", "WARN")


# ---------------------------------------------------------------- yfinance
def verify_yfinance() -> None:
    src, d = "yfinance", ROOT / "yfinance" / "data"
    if not d.exists():
        return add(src, "수집", "SKIP", "yfinance/data 없음")
    mod_text = (ROOT / "yfinance" / "download_yfinance.py").read_text(encoding="utf-8")
    market = re.findall(r'^\s+\("([^"]+)", "[^"]*"\),$', mod_text[mod_text.index("MARKET"):mod_text.index("def safe_name")], re.M)
    safe = lambda t: re.sub(r"[^A-Za-z0-9._-]", "_", t)
    miss = [t for t in market if not (d / "market" / f"{safe(t)}.json").exists()]
    check(src, "지수·선물", not miss, f"{len(market) - len(miss)}/{len(market)}개" + (f", 없음: {miss}" if miss else ""))

    uni = universe()
    failed: dict[str, str] = {}
    if (d / "_failed.txt").exists():
        for line in (d / "_failed.txt").read_text(encoding="utf-8").splitlines():
            if line:
                t, _, r = line.partition("\t")
                failed[t] = r
    have = {p.stem for p in (d / "stocks").glob("*.json")} if (d / "stocks").exists() else set()
    left = [t for t in uni if safe(t) not in have and t not in failed]
    check(src, "종목 처리", not left, f"받음 {len(have):,} + 데이터 없음 {len(failed):,} / 전체 {len(uni):,}" + (f", 남음 {len(left):,}" if left else ""))
    errs = sum(1 for r in failed.values() if r.startswith("오류"))
    check(src, "오류로 못 받은 종목", errs == 0, "없음" if not errs else f"{errs:,}개 (--retry-failed로 다시 시도)", "WARN")
    check(src, "데이터 없음 비율", len(failed) <= len(uni) * 0.35, f"{len(failed):,}개 ({len(failed) / max(len(uni), 1):.0%}). 2026-06-30 이후 상장 종목과 Yahoo 미수록 종목", "WARN")

    bad_json, late, early, empty = [], [], [], []
    files = list((d / "market").glob("*.json")) + list((d / "stocks").glob("*.json"))
    for p in files:
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
        except (json.JSONDecodeError, KeyError):
            bad_json.append(p.name)
            continue
        if not rows:
            empty.append(p.name)
            continue
        if rows[-1]["date"] > END.isoformat():
            late.append(p.name)
        if rows[0]["date"] < LOOKBACK_START.isoformat():
            early.append(p.name)
    check(src, "파일 읽기", not bad_json and not empty, f"{len(files):,}개 전부 읽힘" if not bad_json and not empty else f"깨짐 {bad_json[:5]}, 빈 파일 {empty[:5]}")
    check(src, "종료일 이후 값 없음", not late, "전부 2026-06-30 이하" if not late else f"초과 {len(late)}개: {late[:5]}")
    check(src, "시작 범위", not early, "전부 2015-05-28 이후" if not early else f"범위 이전 {len(early)}개")


# ---------------------------------------------------------------- 보안·목록
def secrets_from_env() -> list[bytes]:
    p = ROOT / ".env"
    out: list[bytes] = []
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        key, _, val = line.partition("=")
        val = val.strip().strip("'\"")
        if key.strip() == "SEC_USER_AGENT":
            out += [m.encode() for m in re.findall(r"[\w.+-]+@[\w.-]+", val)]
        elif len(val) >= 16:
            out.append(val.encode())
    return out


def data_files() -> list[Path]:
    skip_names = {".env", "MANIFEST.json", "VERIFY_REPORT.md"}
    return sorted(p for p in ROOT.rglob("*")
                  if p.is_file() and p.name not in skip_names and "__pycache__" not in p.parts
                  and not p.name.endswith(".part"))


def verify_secrets(files: list[Path]) -> None:
    secrets = secrets_from_env()
    if not secrets:
        return add("보안", "키 유출", "WARN", ".env가 없어 검사하지 못함")
    hits = []
    for p in files:
        if p.suffix == ".zip":       # SEC 공개 일괄 파일. 우리 키가 들어갈 경로가 없다.
            continue
        tail = b""
        with p.open("rb") as f:
            while chunk := f.read(1 << 22):
                buf = tail + chunk
                if any(s in buf for s in secrets):
                    hits.append(str(p.relative_to(ROOT)))
                    break
                tail = buf[-128:]
    check("보안", "키·연락처 유출", not hits, f"{len(files):,}개 파일에서 .env 값 {len(secrets)}개 미검출" if not hits else f"검출된 파일: {hits[:10]}")
    check("보안", ".env 업로드 제외", True, ".env는 MANIFEST에 넣지 않음. Drive에 올리지 말 것")


def write_manifest(files: list[Path], do_hash: bool) -> None:
    entries, total = [], 0
    for p in files:
        size = p.stat().st_size
        total += size
        entry = {"path": p.relative_to(ROOT).as_posix(), "bytes": size}
        if do_hash:
            h = hashlib.sha256()
            with p.open("rb") as f:
                while chunk := f.read(1 << 22):
                    h.update(chunk)
            entry["sha256"] = h.hexdigest()
        entries.append(entry)
    by_top = Counter()
    for e in entries:
        by_top[e["path"].split("/")[0]] += e["bytes"]
    (ROOT / "MANIFEST.json").write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "period": {"series": [str(START), str(END)], "documents": [str(DOC_START), str(DOC_END)]},
        "file_count": len(entries), "total_bytes": total,
        "bytes_by_folder": dict(by_top), "files": entries,
    }, ensure_ascii=False, indent=0), encoding="utf-8")
    add("목록", "MANIFEST.json", "PASS", f"파일 {len(entries):,}개, {total / 1e9:.2f}GB" + ("" if do_hash else " (해시 생략)"))


def main() -> None:
    p = argparse.ArgumentParser(description="수집 결과 검증")
    p.add_argument("--deep", action="store_true", help="zip 전체 CRC 검사")
    p.add_argument("--no-hash", action="store_true", help="MANIFEST의 sha256 생략")
    p.add_argument("--docs", action="store_true", help="문서 3년치만 검사 (EDGAR 실적 8-K, Finnhub 뉴스, Tavily)")
    args = p.parse_args()

    print("검증 시작")
    if args.docs:
        checks = (lambda: verify_edgar(args.deep, docs_only=True), lambda: verify_finnhub(("news",)), verify_tavily)
    else:
        checks = (verify_fred, lambda: verify_edgar(args.deep), verify_finnhub, verify_tavily, verify_yfinance)
    for fn in checks:
        try:
            fn()
        except Exception as e:   # 검증 자체가 죽으면 그것도 실패로 남긴다
            add("검증", getattr(fn, "__name__", "edgar"), "FAIL", f"검증 중 오류 {type(e).__name__}: {e}")
    files = data_files()
    verify_secrets(files)
    write_manifest(files, not args.no_hash)

    count = Counter(r[2] for r in results)
    lines = ["# 수집 검증 보고서", "",
             f"- 생성: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             f"- 기준: 시세·거시 {START} ~ {END}, 문서 {DOC_START} ~ {DOC_END}",
             f"- 결과: PASS {count['PASS']}, WARN {count['WARN']}, FAIL {count['FAIL']}, SKIP {count['SKIP']}",
             "", "| 출처 | 항목 | 판정 | 내용 |", "|---|---|---|---|"]
    lines += [f"| {s} | {i} | {st} | {dt.replace('|', '/')} |" for s, i, st, dt in results]
    (ROOT / "VERIFY_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n결과: PASS {count['PASS']}, WARN {count['WARN']}, FAIL {count['FAIL']}, SKIP {count['SKIP']}  → VERIFY_REPORT.md")
    sys.exit(1 if count["FAIL"] else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # type: ignore[attr-defined]
    main()

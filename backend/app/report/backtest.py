"""지난 기간을 하루씩 '그날이었다면' 하고 돌려 보는 백테스트.

1) 예측: 거래일마다 predict(d) 방향과 다음 거래일 실제 방향을 비교 (Claude 안 씀, 무료)
2) 리포트: every 거래일마다 그날 아침 리포트를 만들어 검수 통과·미래 문서 누출·근거 신선도를 봄 (Claude 요금 듦)

실행: cd backend && .venv/bin/python -m app.report.backtest --start 2026-07-02 --end 2026-11-30 --every 5 \\
        --out ../docs/backtest-morning.md
만든 리포트는 reports 테이블에 저장되어 API 가 다시 쓰고, 이미 있으면 다시 만들지 않습니다.
시작일 7/2: 예전 저녁 리포트 21개가 7/1부터 5거래일마다 있어서, 하루 뒤부터 돌려야 같은 날짜가 겹치지 않습니다.
"""
import argparse
import time
from datetime import date
from typing import Callable

import psycopg

from app.config import DATABASE_URL, require
from app.report.graph import generate_report
from app.report.predict import predict
from app.report.snapshot import INDICES
from app.report.store import load_report, save_report


def kospi_closes(start: date, end: date) -> list[tuple[date, float]]:
    """기간 KOSPI 종가 + 끝 다음 거래일 하나 (마지막 날 정답용)."""
    with psycopg.connect(DATABASE_URL) as conn:
        return [(d, float(v)) for d, v in conn.execute(
            """(select date, value from observations where series_key = %s and date between %s and %s)
               union all
               (select date, value from observations where series_key = %s and date > %s order by date limit 1)
               order by 1""", (INDICES["KOSPI"], start, end, INDICES["KOSPI"], end))]


def score_predictions(closes: list[tuple[date, float]], predict_fn: Callable[[date], str | None]) -> dict:
    """예측 방향 적중 수. 비교 기준으로 '항상 오른다'고 찍었을 때도 셉니다."""
    n = hits = up_hits = 0
    for (d, c), (_, nxt) in zip(closes, closes[1:]):
        actual = "up" if nxt >= c else "down"
        if (p := predict_fn(d)) is None:
            continue
        n += 1
        hits += p == actual
        up_hits += actual == "up"
    return {"n": n, "hits": hits, "always_up_hits": up_hits}


def report_row(as_of: date) -> dict:
    """아침 리포트 1개를 만들거나(저장된 게 있으면 꺼내) 검수 결과와 근거 날짜를 요약합니다 (근거 나이는 어제 기준)."""
    t = time.time()
    body = load_report(as_of)
    if body is None:
        body = generate_report(as_of)
        if body["check"]["passed"]:
            save_report(as_of, body)
    base = date.fromisoformat(body["base_date"])  # 어제보다 뒤에 나온 문서 = 미래 문서
    ages = [(base - date.fromisoformat(s["published_at"])).days for s in body["sources"]]
    return {"as_of": as_of, "passed": body["check"]["passed"], "attempts": body["check"]["attempts"],
            "leaked": sum(a < 0 for a in ages), "n_sources": len(ages),
            "newest_age": min(ages, default=None), "mean_age": round(sum(ages) / len(ages), 1) if ages else None,
            "sec": round(time.time() - t)}


def to_markdown(args: argparse.Namespace, pred: dict, rows: list[dict]) -> str:
    """결과를 팀 공유용 마크다운 표로 만듭니다."""
    pct = lambda a, b: f"{a / b * 100:.1f}%" if b else "-"
    lines = [f"# 백테스트 결과 ({args.start} ~ {args.end})", "",
             "## 1. 다음 날 KOSPI 방향 예측", "",
             "| 모델 | 맞힌 날 / 전체 | 적중률 |", "|---|---|---|",
             f"| predict() (예측팀 파일 값, 없는 날은 직전 방향 유지) | {pred['hits']} / {pred['n']} | {pct(pred['hits'], pred['n'])} |",
             f"| 비교: 항상 '상승' | {pred['always_up_hits']} / {pred['n']} | {pct(pred['always_up_hits'], pred['n'])} |",
             "", f"## 2. 리포트 품질 ({args.every}거래일마다 1개, {len(rows)}개)", "",
             "| 기준일 | 검수 통과 | 시도 | 근거 수 | 미래 문서 | 가장 최근 근거(일 전) | 근거 평균(일 전) | 초 |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['as_of']} | {'O' if r['passed'] else 'X'} | {r['attempts']} | {r['n_sources']} | {r['leaked']} "
              f"| {r['newest_age']} | {r['mean_age']} | {r['sec']} |" for r in rows]
    if rows:
        lines += ["", f"- 검수 통과: {sum(r['passed'] for r in rows)} / {len(rows)}",
                  f"- 미래 문서가 근거로 쓰인 리포트: {sum(r['leaked'] > 0 for r in rows)}개 (0이어야 정상)",
                  f"- 첫 시도 통과: {sum(r['attempts'] == 1 for r in rows)} / {len(rows)}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=date(2026, 7, 2))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 11, 30))
    ap.add_argument("--every", type=int, default=5, help="리포트는 이 거래일마다 1개 (0이면 리포트 생략)")
    ap.add_argument("--out", default="", help="결과 마크다운 파일 경로")
    args = ap.parse_args()
    require("DATABASE_URL", DATABASE_URL)

    closes = kospi_closes(args.start, args.end)
    pred = score_predictions(closes, lambda d: predict(d)["direction"])
    print(f"예측 적중 {pred['hits']}/{pred['n']} (항상 상승 {pred['always_up_hits']})", flush=True)
    rows = []
    days = [d for d, _ in closes if d <= args.end]
    for d in (days[::args.every] if args.every else []):
        rows.append(r := report_row(d))
        print(f"  {r}", flush=True)
    md = to_markdown(args, pred, rows)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
    print(md)


if __name__ == "__main__":
    main()

"""KOSPI · NASDAQ 공용 재무 해석 LangGraph CLI.

예시:
  python -m fin.eval_cli --market KOSPI --dates 2026-11-16 2026-08-18 2026-10-12
  python -m fin.eval_cli --market NASDAQ --dates 2026-06-15 2026-05-15
  python -m fin.eval_cli --market KOSPI --dates 2026-11-16 --backend claude-cli --model opus
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from fin.eval_graph import run_batch


def main() -> None:
    p = argparse.ArgumentParser(description="KOSPI/NASDAQ 재무 해석 LangGraph 에이전트 실행")
    p.add_argument("--market", choices=["KOSPI", "NASDAQ"], required=True)
    p.add_argument("--dates", nargs="+", required=True, help="기준일 YYYY-MM-DD (복수 가능)")
    p.add_argument("--backend", choices=["claude-cli", "anthropic"], default="claude-cli")
    p.add_argument("--model", default="opus")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--timeout", type=int, default=180)
    args = p.parse_args()

    results = run_batch(
        args.market,
        args.dates,
        out_dir=args.out_dir,
        backend=args.backend,
        model=args.model,
        max_retries=args.max_retries,
        use_cache=not args.no_cache,
        timeout_sec=args.timeout,
    )
    summary = [
        {
            "market": r["market"],
            "date": r["date"],
            "season_stage": r["season_stage"],
            "used_fallback": r["used_fallback"],
            "fact_check": r["fact_check"],
            "scores": {k: r["head_row"][k] for k in r["head_row"] if k.startswith("fin_llm_") and not k.endswith("_ok")},
            "headline": r["report"]["headline"],
            "written": r["written_paths"],
        }
        for r in results
    ]
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

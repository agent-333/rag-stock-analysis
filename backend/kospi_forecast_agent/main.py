"""KOSPI D+1~D+7 예측 실험 실행.

사용 예:
    python main.py --mode smoke                       # 최근 20거래일로 끝까지 한 번 돌려 보기
    python main.py --mode smoke --models naive,var,ridge,lgbm
    python main.py --mode full                        # 전체 실험 (평가 250거래일)
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

from src.graph.builder import build_graph  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="KOSPI 다중 기간 예측 LangGraph 실험")
    parser.add_argument("--mode", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--models", help="쉼표로 구분한 모델 종류 (기본: 가능한 것 전부). 예: naive,var,ridge,lgbm")
    parser.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    models = [m.strip() for m in args.models.split(",")] if args.models else None
    if models and "naive" not in models:
        models.insert(0, "naive")  # MASE 계산에 기준선이 필요합니다
    import yaml

    out = ROOT / yaml.safe_load(Path(args.config).read_text(encoding="utf-8")).get("outputs", "outputs") / args.mode
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with SqliteSaver.from_conn_string(str(out / "checkpoints.sqlite")) as saver:
        graph = build_graph(saver)
        state = {"mode": args.mode, "config_path": args.config, "models": models, "iteration": 0,
                 "recalibrate_ci": False, "refine_features": False, "decisions": []}
        run_cfg = {"configurable": {"thread_id": f"{args.mode}-{int(t0)}"}, "recursion_limit": 60}
        final = graph.invoke(state, run_cfg)
    print("\n판단 기록")
    for line in final["decisions"]:
        print(" -", line)
    print(f"\n보고서: {final['report_path']}  ({time.time() - t0:.0f}초)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

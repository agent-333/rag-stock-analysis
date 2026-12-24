"""비정형 피처 시험 설정을 예측·평가 단계까지만 다시 돌립니다 (변수 영향력·보고서 단계는 건너뜀).

이미 계산된 실험은 outputs_u26_*/full/raw 의 파일을 다시 씁니다. 사용: python u26_rerun.py base head fake
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.graph import nodes  # noqa: E402


def run(kind: str) -> None:
    """한 설정을 자료 점검 -> 변수 조합 -> 실험 목록 -> 예측 -> 평가 순서로 실행합니다."""
    state: dict = {"mode": "full", "config_path": str(ROOT / "configs" / f"experiment_u26_{kind}.yaml"), "models": None,
                   "iteration": 0, "recalibrate_ci": False, "refine_features": False, "decisions": []}
    for step in (nodes.data_audit, nodes.correlation_feature_selection, nodes.experiment_planner,
                 nodes.rolling_window_runner, nodes.evaluator_and_critic):
        update = step(state)
        state["decisions"] += update.pop("decisions", [])
        state.update(update)
    print(kind, "|", state["decisions"][-1])


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    for k in sys.argv[1:] or ["base", "head", "fake"]:
        run(k)

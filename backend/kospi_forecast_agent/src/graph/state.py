"""LangGraph 실험 상태. 큰 자료는 파일에 두고, 상태에는 경로와 요약만 담습니다(체크포인트가 가벼워집니다)."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class ExperimentState(TypedDict, total=False):
    mode: str                      # smoke | full
    config_path: str
    models: list[str] | None       # 실행할 모델 종류 (None = 가능한 것 전부)
    iteration: int                 # 비평가가 되돌린 횟수
    recalibrate_ci: bool           # 모든 모델에 ACI 보정을 적용
    refine_features: bool          # 변수 조합 재탐색
    route: str                     # recalibrate | refine | xai
    audit: dict
    feature_stats: list[dict]
    feature_sets: dict[str, list[str]]
    matrix: list[dict]             # 실험 목록
    skipped: dict[str, str]        # 건너뛴 모델과 사유
    predictions_path: str
    ensemble: dict                 # 앙상블 구성 요약
    leaderboard: list[dict]
    xai_path: str
    report_path: str
    decisions: Annotated[list[str], operator.add]   # 노드가 남기는 판단 기록 (누적)

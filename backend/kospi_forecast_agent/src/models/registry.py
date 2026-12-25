"""모델 등록부. 패키지가 없는 모델은 건너뛰고 설치 방법을 로그로 남깁니다."""
from __future__ import annotations

import logging

from src.models.base import BaseForecaster, ModelUnavailable
from src.models.baselines import (GarchForecaster, LGBMForecaster, LGBMRegForecaster, NaiveForecaster, RidgeForecaster, VARForecaster,
                                  VolForecaster)

log = logging.getLogger("kospi_agent")

FAMILY_LABELS = {"naive": "기준선", "var": "1 통계 시계열", "ridge": "2 팩터 회귀", "lgbm": "3 트리 기반 ML",
                 "lgbm_reg": "3 트리 기반 ML (규제 강화)", "vol": "0 변동성 구간 (EWMA)", "garch": "0 변동성 구간 (GARCH)",
                 "deep": "4 딥러닝 시계열", "gnn": "5 그래프 신경망", "chronos3": "6 Chronos-3 (사전학습)", "timesfm": "6 TimesFM (사전학습)",
                 "ensemble": "7 앙상블 (온라인 결합)"}


def model_classes(extra: bool = False) -> dict[str, type[BaseForecaster]]:
    """쓸 수 있는 모델 종류. 딥러닝 계열은 torch 가 있을 때만 등록합니다."""
    out: dict[str, type[BaseForecaster]] = {"naive": NaiveForecaster, "var": VARForecaster, "ridge": RidgeForecaster,
                                            "lgbm": LGBMForecaster}
    if extra:  # 25일 예측 실험에서 더한 모델들. 기존 실험의 모델 구성을 바꾸지 않도록 따로 켭니다.
        out.update({"lgbm_reg": LGBMRegForecaster, "vol": VolForecaster, "garch": GarchForecaster})
    try:
        from src.models.deep import ITransformerForecaster
        from src.models.mtgnn import MTGNNForecaster

        out["deep"], out["gnn"] = ITransformerForecaster, MTGNNForecaster
    except ImportError as exc:
        log.warning("딥러닝·GNN 모델을 건너뜁니다 (%s). 설치: pip install torch", exc)
    try:
        from src.models.foundation import Chronos3Forecaster, TimesFMForecaster

        out["chronos3"], out["timesfm"] = Chronos3Forecaster, TimesFMForecaster
    except ImportError as exc:
        log.warning("시계열 FM 래퍼를 불러오지 못했습니다 (%s).", exc)
    return out


def available_models(cfg: dict, only: list[str] | None = None) -> tuple[dict[str, type[BaseForecaster]], dict[str, str]]:
    """실제로 만들 수 있는 모델과, 건너뛴 모델의 사유를 돌려줍니다."""
    ok, skipped = {}, {}
    for key, cls in model_classes(extra=bool(cfg.get("extra_models"))).items():
        if only and key not in only:
            continue
        try:
            cls(30, cfg["horizon"], cfg["quantiles"], [cfg["data"]["target_feature"]])
            ok[key] = cls
        except ModelUnavailable as exc:
            skipped[key] = str(exc)
            log.warning("[건너뜀] %s: %s", key, exc)
    return ok, skipped

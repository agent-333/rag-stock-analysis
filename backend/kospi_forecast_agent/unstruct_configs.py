"""비정형 피처 시험용 설정 3개를 만듭니다 (기본 설정 experiment.yaml 에서 필요한 부분만 바꿈).

- experiment_u26_base.yaml: 2026년 자료만, 기존 변수 11개           (넣기 전)
- experiment_u26_head.yaml: 2026년 자료만, 기존 11개 + 비정형 피처   (넣은 뒤)
- experiment_u26_fake.yaml: 위와 같지만 비정형 피처의 날짜를 뒤섞음  (가짜 피처: 우연으로 나오는 크기를 재는 용도)

세 설정은 시작 날짜, 입력 기간, 평가 구간이 같습니다. 사용: python unstruct_configs.py
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
HEAD_FILE = "processed:KOSPI_비정형피처_v1.1_용주님용/daily_kospi_head.parquet"
START_DATE = "2026-01-06"  # 비정형 피처가 모두 채워지는 첫 거래일 (unstruct_configs.first_complete_date 로 확인한 값)
ORIGIN = "증권사 리포트·공시에서 뽑은 비정형 피처 (당일 09:00 이전 기준)"
# head_fomc_d0_post(미국 연준 회의 직후 여부)는 1년에 8일쯤만 1 인 값이라 짧은 학습 구간에서 변화가 없어 뺍니다.
HEAD_LABELS = {
    "head_deposit_chg_pct": "고객예탁금 변화율",
    "head_credit_to_deposit": "신용융자 ÷ 예탁금",
    "head_misu_to_deposit": "미수금 ÷ 예탁금",
    "head_prog_net_total": "프로그램 순매수",
    "head_fut_foreign": "외국인 선물 순매수",
    "head_basis_pct": "선물 베이시스(%)",
    "head_kospi_per26": "KOSPI 예상 PER",
    "head_fx_width_pct": "환율 예상 범위 폭(%)",
    "head_rpt_total_t1": "전 거래일 리포트 수",
    "head_dart_y_total_t1": "전 거래일 주요 공시 수",
    "head_bok_proximity": "한국은행 회의 가까움",
    "head_llm_risk_outlook": "AI 위험 점수 (전망)",
    "head_llm_uncert_outlook": "AI 불확실성 점수 (전망)",
    "head_llm_risk_recap": "AI 위험 점수 (전일 요약)",
    "head_llm_dir_composite": "AI 방향 점수 종합",
    "head_llm_n_outlook": "전망 리포트 수",
}


def make(kind: str) -> dict:
    """kind: base | head | fake"""
    cfg = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text(encoding="utf-8"))
    d = cfg["data"]
    d["path"] = f"data/u26_{kind}.parquet"
    d["start_date"] = START_DATE
    d["source_label"] = "2026년의 국내 7종·미국 4종" + ("" if kind == "base" else "·비정형 피처 16종") + " 자료"
    if kind != "base":
        for col, label in HEAD_LABELS.items():
            spec = {"file": HEAD_FILE, "column": col, "kind": "same_day", "label": label, "origin": ORIGIN}
            if kind == "fake":
                spec["shuffle_seed"] = 7
            d["features"][col] = spec
    cfg["lookbacks"] = [20, 30]  # 자료가 220일쯤이라 긴 입력 기간은 학습 표본이 모자랍니다
    # 평가: 예측 시점 7월 1일 ~ 10월 16일(정답은 10월 말까지) 72일. 그 앞 20일은 구간 보정(ACI)과 앙상블 가중치 준비.
    cfg["rolling"] = {"full": {"n_test": 72, "warmup": 20, "test_end_target": "2026-10-31"},
                      "smoke": {"n_test": 10, "warmup": 5, "test_end_target": "2026-10-31"}}
    cfg["aci"] = {"gamma": 0.02, "window": 120, "min_scores": 10}
    cfg["max_abs_log_return"] = 1.0  # 자료가 짧아 일부 모델이 발산하므로, 10일 누적 로그수익률 예측을 ±1 에서 자릅니다
    cfg["ensemble"] = False  # 평가 72일(준비 20일)로는 앙상블 가중치를 배우기에 짧아 뺍니다
    cfg["outputs"] = f"outputs_u26_{kind}"
    return cfg


def first_complete_date() -> str:
    """비정형 피처를 과거 값으로 채웠을 때, 16개가 모두 값이 있는 첫 거래일."""
    import pandas as pd

    from src.data.loader import same_day_feature, source_csv

    cfg = make("head")
    dates = pd.read_csv(source_csv(cfg), parse_dates=["date"]).sort_values("date")["date"]
    dates = dates[dates >= "2026-01-01"]
    table = pd.DataFrame({c: same_day_feature(dates, cfg["data"]["features"][c]) for c in HEAD_LABELS}, index=dates.to_numpy())
    return f"{table.dropna().index.min():%Y-%m-%d}"


def main() -> int:
    import sys

    sys.path.insert(0, str(ROOT))
    print("모두 채워지는 첫 거래일:", first_complete_date(), "/ 설정의 시작 날짜:", START_DATE)
    for kind in ("base", "head", "fake"):
        path = ROOT / "configs" / f"experiment_u26_{kind}.yaml"
        path.write_text(yaml.safe_dump(make(kind), allow_unicode=True, sort_keys=False), encoding="utf-8")
        print("저장:", path.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

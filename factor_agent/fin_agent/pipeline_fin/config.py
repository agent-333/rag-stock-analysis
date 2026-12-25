"""단일 스키마 정의 (schema_kospi_fin_v1.json) 및 경로/상수 설정."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pipeline_fin._paths import WORK_DIR, OUTPUTS_DIR
SCHEMA_VERSION = "kospi_fin_v1"

DEFAULT_FS_TIDY = (WORK_DIR / "dart_fs/fs_tidy.parquet")
DEFAULT_DA_FINAL = (WORK_DIR / "dart_fs/da_final.parquet")
DEFAULT_KRX_VAL = (WORK_DIR / "fin_cache/kospi_valuation.parquet")
DEFAULT_OUTPUT_DIR = (OUTPUTS_DIR / "fin_fs_3y_v1")

# 삼성전자(005930), SK하이닉스(000660) — KOSPI 이익 쏠림도(Top-2) 분리용
TOP2_CODES = ("005930", "000660")

# 슬림 모델 입력용 (용주님 Head 테이블, 4A 규칙: 정상성 비율·변화·확산 중심 18개)
HEAD_FEATURES = [
    "fin_rev_yoy",
    "fin_op_yoy",
    "fin_ni_yoy",
    "fin_op_yoy_ex_top2",
    "fin_opm",
    "fin_opm_yoy_pp",
    "fin_npm",
    "fin_ebitda_margin",
    "fin_roe_ann",
    "fin_ocf_to_ni",
    "fin_fcf_margin",
    "fin_accruals_ratio",
    "fin_debt_to_equity",
    "fin_current_ratio",
    "fin_breadth_op_up",
    "fin_breadth_rev_up",
    "fin_breadth_profit",
    "fin_top2_op_share",
    "fin_filings_d1",
    "fin_days_since_filing_med",
]

FEATURE_SPECS: list[dict] = [
    # 1. 성장 (Matched-Pair Sum-Ratio YoY)
    {"name": "fin_rev_yoy", "group": "growth", "unit": "ratio", "in_head": True,
     "desc": "KOSPI 전 종목 합산 매출 YoY (동일 기업군 matched-pair, ΣRev_t / ΣRev_{t-4Q} - 1)"},
    {"name": "fin_op_yoy", "group": "growth", "unit": "ratio", "in_head": True,
     "desc": "KOSPI 전 종목 합산 영업이익 YoY (matched-pair; 전년 합산 <= 0이면 null)"},
    {"name": "fin_ni_yoy", "group": "growth", "unit": "ratio", "in_head": True,
     "desc": "KOSPI 전 종목 합산 순이익 YoY (matched-pair; 전년 합산 <= 0이면 null)"},
    {"name": "fin_rev_yoy_ex_top2", "group": "growth", "unit": "ratio", "in_head": False,
     "desc": "삼성전자·SK하이닉스 제외 KOSPI 합산 매출 YoY"},
    {"name": "fin_op_yoy_ex_top2", "group": "growth", "unit": "ratio", "in_head": True,
     "desc": "삼성전자·SK하이닉스 제외 KOSPI 합산 영업이익 YoY (반도체 착시 제거)"},
    # 2. 수익성 (Sum-Ratio Margin & YoY %p)
    {"name": "fin_opm", "group": "profitability", "unit": "ratio", "in_head": True,
     "desc": "합산 영업이익률 (ΣOP / ΣRev)"},
    {"name": "fin_opm_yoy_pp", "group": "profitability", "unit": "ratio_diff", "in_head": True,
     "desc": "합산 영업이익률 전년동기 대비 변화 (matched-pair, OPM_t - OPM_{t-4Q})"},
    {"name": "fin_npm", "group": "profitability", "unit": "ratio", "in_head": True,
     "desc": "합산 순이익률 (ΣNI / ΣRev)"},
    {"name": "fin_npm_yoy_pp", "group": "profitability", "unit": "ratio_diff", "in_head": False,
     "desc": "합산 순이익률 전년동기 대비 변화 (matched-pair)"},
    {"name": "fin_ebitda_margin", "group": "profitability", "unit": "ratio", "in_head": True,
     "desc": "합산 EBITDA 마진 (Σ(OP + D&A) / ΣRev, da_final.parquet 결합)"},
    {"name": "fin_roe_ann", "group": "profitability", "unit": "ratio", "in_head": True,
     "desc": "연환산 합산 ROE (4 × Σ지배주주순이익 / Σ지배주주자본)"},
    # 3. 현금흐름 & 이익의 질
    {"name": "fin_ocf_to_ni", "group": "cashflow", "unit": "ratio", "in_head": True,
     "desc": "현금전환율 (Σ영업현금흐름_3M / Σ순이익_3M; 분모 <= 0이면 null)"},
    {"name": "fin_fcf_margin", "group": "cashflow", "unit": "ratio", "in_head": True,
     "desc": "잉여현금흐름률 (Σ(OCF_3M - CapEx_3M) / ΣRev_3M)"},
    {"name": "fin_capex_to_rev", "group": "cashflow", "unit": "ratio", "in_head": False,
     "desc": "설비투자 강도 (ΣCapEx_3M / ΣRev_3M)"},
    {"name": "fin_accruals_ratio", "group": "cashflow", "unit": "ratio", "in_head": True,
     "desc": "발생액 비율 (Σ(NI_3M - OCF_3M) / ΣAssets; 낮을수록 이익의 질 우수)"},
    # 4. 재무건전성 (Leverage & Liquidity)
    {"name": "fin_debt_to_equity", "group": "solvency", "unit": "ratio", "in_head": True,
     "desc": "합산 부채비율 (Σ부채총계 / Σ자본총계)"},
    {"name": "fin_current_ratio", "group": "solvency", "unit": "ratio", "in_head": True,
     "desc": "합산 유동비율 (Σ유동자산 / Σ유동부채)"},
    {"name": "fin_cash_to_assets", "group": "solvency", "unit": "ratio", "in_head": False,
     "desc": "현금성자산 비중 (Σ현금및현금성자산 / Σ자산총계)"},
    # 5. 확산도 & 쏠림 (Breadth & Concentration)
    {"name": "fin_breadth_op_up", "group": "breadth", "unit": "0..1", "in_head": True,
     "desc": "전년동기 대비 영업이익 개선 기업 비율"},
    {"name": "fin_breadth_rev_up", "group": "breadth", "unit": "0..1", "in_head": True,
     "desc": "전년동기 대비 매출 개선 기업 비율"},
    {"name": "fin_breadth_profit", "group": "breadth", "unit": "0..1", "in_head": True,
     "desc": "영업흑자(OP > 0) 기업 비율"},
    {"name": "fin_turn_profit_share", "group": "breadth", "unit": "0..1", "in_head": False,
     "desc": "영업이익 흑자전환 기업 비율 (전년 <= 0 → 당기 > 0)"},
    {"name": "fin_turn_loss_share", "group": "breadth", "unit": "0..1", "in_head": False,
     "desc": "영업이익 적자전환 기업 비율 (전년 > 0 → 당기 <= 0)"},
    {"name": "fin_top2_op_share", "group": "concentration", "unit": "0..1", "in_head": True,
     "desc": "삼성전자·SK하이닉스 합산 영업이익 / 전체 흑자기업 영업이익 합"},
    {"name": "fin_top10_op_share", "group": "concentration", "unit": "0..1", "in_head": False,
     "desc": "상위 10사 영업이익 합 / 전체 흑자기업 영업이익 합"},
    # 6. 공시 활동 & 감사 메타
    {"name": "fin_filings_d1", "group": "activity", "unit": "count", "in_head": True,
     "desc": "직전 거래일 공시로 당일 세션에 신규 반영된 정기보고서 수"},
    {"name": "fin_days_since_filing_med", "group": "activity", "unit": "days", "in_head": True,
     "desc": "스냅샷 내 기업별 최신 보고서 공시 후 경과일 중앙값"},
    {"name": "fin_coverage_n", "group": "audit", "unit": "count", "in_head": False,
     "desc": "스냅샷에 포함된 KOSPI 기업 수"},
    {"name": "fin_yoy_matched_n", "group": "audit", "unit": "count", "in_head": False,
     "desc": "영업이익 YoY matched-pair 계산에 포함된 기업 수"},
    {"name": "fin_amended_share", "group": "audit", "unit": "0..1", "in_head": False,
     "desc": "스냅샷 내 정정본(is_later_version=True) 포함 기업 비율 (투명성 공개용)"},
    {"name": "fin_rev_sum_krw_t", "group": "level", "unit": "KRW_trillion", "in_head": False,
     "desc": "합산 분기 매출 원값 (조원, 감사/리포트용 — 비정상성)"},
    {"name": "fin_op_sum_krw_t", "group": "level", "unit": "KRW_trillion", "in_head": False,
     "desc": "합산 분기 영업이익 원값 (조원, 감사/리포트용 — 비정상성)"},
    {"name": "fin_ni_sum_krw_t", "group": "level", "unit": "KRW_trillion", "in_head": False,
     "desc": "합산 분기 순이익 원값 (조원, 감사/리포트용 — 비정상성)"},
]


@dataclass
class FinConfig:
    fs_tidy_path: Path = DEFAULT_FS_TIDY
    da_final_path: Path = DEFAULT_DA_FINAL
    krx_val_path: Path = DEFAULT_KRX_VAL
    output_dir: Path = DEFAULT_OUTPUT_DIR
    start_date: str = "2023-07-03"
    end_date: str = "2026-12-01"


def build_schema_dict() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "title": "KOSPI 3-Year Point-in-Time Financial Statement Features (v1)",
        "universe": "KOSPI 상장사 838개 (OpenDART 정기보고서 2023 1Q ~ 2026 3Q, 연결 우선)",
        "timing_rule": {
            "cutoff": "09:00 KST pre-market",
            "rule": "OpenDART 공시일은 접수 시각이 없으므로 first_rcept_dt의 다음 KRX 거래일(D+1)부터만 반영 (Zero Lookahead).",
            "asof_meaning": "직전 거래일 종가 / 공시 마감일",
        },
        "missing_policy": {
            "continuous": "null (절대 0으로 채우지 않음)",
            "counts": "실제 0건일 때만 0",
            "ok_flag": "fin_ok (1=정상, 0=표본 부족)",
        },
        "restatement_caveat": (
            "OpenDART 정기보고서 API는 정정 공시가 있는 보고서(1,267건 중 1,090건)에 대해 "
            "최초 접수일(first_rcept_dt) 시점에도 정정 후 수치를 반환합니다. "
            "이 비율을 매일 fin_amended_share에 투명하게 기록하며, 개별 보고서의 is_later_version을 "
            "fin_evidence.jsonl에 모두 보존합니다."
        ),
        "head_features": HEAD_FEATURES,
        "features": FEATURE_SPECS,
    }


def save_schema(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_schema_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

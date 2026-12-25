# KOSPI 3년치 재무제표 피처 전달팩 (용주님용, v1)

- **스키마**: `kospi_fin_v1` ([`schema_kospi_fin_v1.json`](schema_kospi_fin_v1.json))
- **기간**: `2023-07-03` ~ `2026-12-01` (**832 거래일**, 결측 0일 — train/OOS 분할은 모델 쪽에서 자유롭게 사용)
- **원천**: OpenDART KOSPI 837개 상장사 정기보고서 (`2023 1Q` ~ `2026 3Q`, 12,061건, 연결 우선) + 감가상각(`da_final.parquet`)
- **시점정합(Zero Lookahead)**: 모든 공시는 `first_rcept_dt`의 **다음 KRX 거래일(D+1)**부터만 반영. 무작위 15개 세션 절단 재계산 100% 일치 검증 완료.

## 포함된 파일
1. **`daily_kospi_fin_head.{parquet,csv,json}`** (832행 × 23열) — **예측 모델 바로 투입용 슬림 테이블**
   - `date`, `asof`, `fin_ok` + 정상성 비율·변화·확산·쏠림 핵심 피처 20개
   - 성장(`fin_rev_yoy`, `fin_op_yoy`, `fin_ni_yoy`, `fin_op_yoy_ex_top2`), 수익성(`fin_opm`, `fin_opm_yoy_pp`, `fin_npm`, `fin_ebitda_margin`, `fin_roe_ann`), 현금흐름·질(`fin_ocf_to_ni`, `fin_fcf_margin`, `fin_accruals_ratio`), 건전성(`fin_debt_to_equity`, `fin_current_ratio`), 확산·쏠림(`fin_breadth_op_up`, `fin_breadth_rev_up`, `fin_breadth_profit`, `fin_top2_op_share`), 공시활동(`fin_filings_d1`, `fin_days_since_filing_med`)
2. **`daily_kospi_fin_raw.{parquet,csv,json}`** (832행 × 36열) — **전체 원값·감사 메타 포함 테이블**
   - `fin_rev_sum_krw_t`, `fin_op_sum_krw_t`, `fin_ni_sum_krw_t`(조원), `fin_amended_share`(정정본 비율), `fin_coverage_n`, `fin_yoy_matched_n` 포함
3. **`schema_kospi_fin_v1.json`** — 단일 스키마 명세 (영환님용 `fin_evidence.jsonl`과 동일 키/규칙)
4. **`qa_report_fin.html`** — 4대 품질 게이트 및 2023 Q3 ~ 2026 Q4 분기별 펀더멘털 추이 시각 리포트

## 사용 시 주의사항 (투명성 공개)
- **정정공시(Restatement)**: OpenDART API 특성상 정정 공시가 있는 보고서(1,267건 중 1,090건)는 최초 공시일 시점에도 정정 후 수치가 반환됩니다. 일별 정정판 비율을 `fin_amended_share`에 투명하게 기록했습니다.
- **2023년 11월 부채비율 점프**: 원천 `fs_tidy.parquet`의 `2023 1Q/H1` 구간에 일부 금융사(~55사)가 미수집되어 있다가 `2023 3Q`(2023-11 공시)부터 합류하면서 `fin_coverage_n`이 753→810으로, `fin_debt_to_equity`가 1.13→2.66으로 계단 이동합니다. 금융사 레버리지 영향을 피하려면 2023-12 이후 구간 또는 `fin_debt_to_equity` 제외 테스트를 권장합니다.
- **기존 2016~2026 지수 PER/PBR 블록**: `fin_idx_kospi_daily.{csv,json}` (2,675일)은 별도 전달팩에 이미 구축되어 있으므로 중복 포함하지 않았습니다.

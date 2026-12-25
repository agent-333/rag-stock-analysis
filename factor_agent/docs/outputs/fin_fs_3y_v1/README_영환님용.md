# KOSPI 3년치 재무제표 근거 전달팩 (영환님용, v1)

- **스키마**: `kospi_fin_v1` ([`schema_kospi_fin_v1.json`](schema_kospi_fin_v1.json))
- **목적**: 시황/종목 리포트 생성 시 DB에 1회 적재해 두고, 용주님 예측 모델의 `fin_*` 수치가 움직였을 때 **"어느 회사·어느 분기·어느 공시번호(`rcept_no`) 때문인지" 1:1 근거 태그**로 연결하기 위한 원본입니다.

## 포함된 파일
1. **`fin_evidence.jsonl`** (12,061건, 회사×분기)
   - 주요 필드: `rcept_no`, `corp_code`, `common_cd`, `name`, `quarter`, `fs_div`, `first_rcept_dt`, `available_session`, `is_later_version`, `rev_krw_b`, `op_krw_b`, `ni_krw_b`, `op_yoy`, `opm`, `ocf_3m_krw_b`, `capex_3m_krw_b`, `da_3m_krw_b` (단위: 십억원)
2. **`q4_quarantine.json`** (45건) — 4분기 매출이 연간의 10% 미만 또는 45% 초과로 산출되어 자동 격리된 이상치 목록
3. **`schema_kospi_fin_v1.json`** — 단일 스키마 명세 (용주님 일별 피처와 동일)
4. **`qa_report_fin.html`** — 4대 품질 게이트 및 분기별 수집·정정 현황 리포트

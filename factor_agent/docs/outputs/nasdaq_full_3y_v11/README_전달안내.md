# NASDAQ 비정형 피처 v1.1 전달 안내 (2026-12-19)

단일 스키마(`schema_nasdaq_v1.json`)에서 **예측 모델용(용주 님)**, **DB·리포트 근거용(영환 님)**, **품질 감독용(정헌 님)** 산출물을 1:1 동시 생성한 최종 패키지입니다.

## 1. 기간·티어 구조 (`2023-12-11 ~ 2026-12-09`, 752 미국 거래일)
- **마감 시각**: 미국 동부시간 **09:00:00 ET** (서머타임 EST/EDT 자동 반영). 건수 계열 및 Tavily 뉴스 전량 **일괄 T-1(`next_trading_day`)** 적용으로 당일 라이브블로그 사후 수정 누수 0건.
- **Tier A (3년 연속, 752/752일)**: SEC EDGAR `submissions.zip`(Nasdaq 3,443 CIK, 아카이브 포함) 8-K 실적·장외접수비율·빅테크 리더 공시·충격 공시(1.01/2.05/4.02/5.02) + 미국 거시 캘린더(FOMC/CPI/NFP/OpEx).
- **Tier B (2026년 전체, 236거래일 / 235일 관측)**: Tavily 정제 뉴스 단독 **2,294건** Opus 5.5 10칸 채점 (10월 절벽 0건, 원문 근거 검증 **8,020/8,022 = 99.98%**).
- **Tier C (2026년 1~9월, 187일 감사표 전용)**: Finnhub 뉴스량·목표가/등급 변경 정규식·영문 불확실성 사전 (**10/1 종료로 인해 Head 테이블에서는 완전 차단**).

## 2. 용주 님 전달 파일 (`NASDAQ_비정형피처_v1.1_용주님용.zip`)
- `daily_nasdaq_head_3y.{parquet,csv,json}` (**752행 × 12열**): 3년 학습·OOS에 바로 투입 가능한 Tier A 정상화 슬림 표 (결측 절벽 0건).
- `daily_nasdaq_head_2026.{parquet,csv,json}` (**236행 × 20열**): 2026년 H1 워밍업 → H2 OOS 비정형 효과 검증용 Tier A+B 슬림 표 (10~12월 결측 절벽 0건).
- `daily_nasdaq_unstructured.{parquet,csv,json}` (**752행 × 63열**): Tier A+B+C 전체 원값 감사표 (결측은 `null` + `_ok=0`, Parquet `float64`/`Int64` 명시 캐스팅).
- **정형 FRED/yfinance 안내**: `VIXCLS`, `DGS10`, `T10Y2Y` 등 정형 시세·거시 시계열은 비정형 표와 중복되지 않게 제외했습니다. 최신본(`~2026-12-09`)은 Drive `4팀_미국데이터_추가분_1209/` 및 `지수 DATA/raw/fred/`에서 정형 엔진에 직접 결합하시면 됩니다.

## 3. 영환 님 전달 파일 (`NASDAQ_리포트근거_v1.1_리포트용.zip`)
- `doc_evidence.jsonl` (**19,848행**, 언급 8,022건 중 **8,020건 = 99.98% 원문 검증 통과**): `(doc_id, element, version, date)` 고유 키 보장, 출처 `url`·`publisher`·`query_id`·원문 인용 `evidence`·`evidence_checked(0/1)` 포함 (`evidence_checked == 1`인 행만 리포트 인용).
- `schema_nasdaq_v1.json`, `qa_report.html` (4대 자동 게이트 + VIX 직교성 진단 `r(VIX)=0.174`).

# KOSPI · NASDAQ 재무 해석 LangGraph 에이전트 사용 안내 (v1)

작성: 2026-12-21 · 스키마 `fin_eval_v1` · 프롬프트 `fin_eval_prompt_v1`

기준일(`as_of`, 장 전 09:00) 하나만 입력하면 종목 지정 없이 시장 전반(KOSPI 또는 NASDAQ)의 재무 상태를 진단하고, **영환 님 보고서용 평가(JSON/Markdown)**와 **용주 님 Head 피처(CSV/JSON)**를 동시에 생성합니다.

## 파일 구성

| 모듈 | 역할 |
|---|---|
| `fin/eval_schema.py` | KOSPI·NASDAQ 공용 `MarketSnapshot`, 5대 축 평가 출력, Head 행 조립 스키마 |
| `fin/eval_llm.py` | 구독 `claude -p --model opus` CLI 호출기 (stdin + SHA-256 디스크 캐시) 및 Anthropic API 경로 |
| `fin/eval_fact_check.py` | 코드 팩트체크(수치 실존 대조·부호 모순·강제 null·금지어 차단) 및 안전 폴백 |
| `fin/eval_graph.py` | 공용 LangGraph `StateGraph` (`수집·진단 → 시즌분기/원문 → Opus 평가 → 팩트체크(≤2회) → 이중 저장`) |
| `fin/eval_kospi.py` | KOSPI 어댑터 (블록 5종 + `fin_fs_3y_v1` 3년 현금흐름·건전성 + 회사사실 1,184건 자동 대표사 선정) |
| `fin/eval_nasdaq.py` | NASDAQ 어댑터 (SEC `companyfacts.zip` XBRL 캐시 + `yfinance` + `nasdaq_full_3y_v11` 기대치 + Top-7 제외) |
| `fin/eval_cli.py` | 단일 날짜 / 복수 날짜 배치 실행 CLI |
| `tests/test_fin_eval_agent.py` | 시점 정합·팩트체크·재시도·폴백·이중 출력 자동 시험 (14건) |
| `design/KOSPI_재무해석_에이전트_아키텍처_v1.html` | 4팀 디자인 시스템 기반 인터랙티브 아키텍처·평가 기준·출력 시안 문서 |

## 실행 방법 (작업 폴더 `factor_agent`)

```powershell
# KOSPI 단일/복수 날짜 실행 (구독 Claude CLI Opus)
.\.venv\Scripts\python.exe -m fin.eval_cli --market KOSPI --dates 2026-11-17 2026-08-18 2026-10-12

# NASDAQ 단일/복수 날짜 실행 (최초 1회 SEC XBRL 캐시 자동 생성)
.\.venv\Scripts\python.exe -m fin.eval_cli --market NASDAQ --dates 2026-06-15 2026-05-15

# NASDAQ SEC XBRL Parquet 캐시만 수동 재생성
.\.venv\Scripts\python.exe -m fin.eval_nasdaq --extract --date 2026-06-15

# 단위·통합 자동 시험 실행
.\.venv\Scripts\python.exe -m pytest tests/test_fin_eval_agent.py -v
```

## 산출물 위치

- **KOSPI (`outputs/fin_v1/kospi_eval/`):**
  - 보고서용: `{YYYY-MM-DD}.json`, `{YYYY-MM-DD}.md`
  - Head 피처용: `fin_head_kospi_daily.json`, `fin_head_kospi_daily.csv` (코드 원값 54칸 + Opus 5축 점수 5칸 + `_ok` 5칸)
- **NASDAQ (`outputs/fin_v1/nasdaq_eval/`):**
  - 보고서용: `{YYYY-MM-DD}.json`, `{YYYY-MM-DD}.md`
  - Head 피처용: `fin_head_nasdaq_daily.json`, `fin_head_nasdaq_daily.csv` (코드 원값 25칸 + Opus 5축 점수 5칸 + `_ok` 5칸)
- **LLM 응답 캐시:** `outputs/fin_v1/eval_cache/{kospi,nasdaq}/` (동일 입력·버전 재실행 시 즉시 재생)

## 5대 평가 축 및 Head 보조 피처 규칙

| 컬럼 | 범위 | 설명 | 결측(`null`) 규칙 |
|---|---|---|---|
| `fin_llm_earnings` | −1.0 ~ +1.0 | 상위 집중 종목(KOSPI 2사 / NASDAQ 7사) 제외 본업 영업이익 체력 | 커버리지 < 10% 또는 원값 null |
| `fin_llm_quality` | −1.0 ~ +1.0 | 순이익 동반성, 영업↑순이익↓ 갈림, 마진·현금흐름·재무건전성 | 커버리지 < 10% 또는 순이익 null |
| `fin_llm_forward` | −1.0 ~ +1.0 | 선행 기대치 방향 (KOSPI `fin_fwd`, NASDAQ `nasdaq_full_3y_v11`) | 선행 지표 전부 null |
| `fin_llm_confidence` | 0.0 ~ 1.0 | 현재 시점 집계의 시장 대표성(커버리지·확정 비중) | 없음 |
| `fin_llm_valuation` | −1.0 ~ +1.0 | 과거 분포 대비 가격 여유(+저평가 / −고평가 부담) | 250일 백분위 null |

- 5개 축 점수는 **단일 총점으로 합치지 않으며**, 결측은 절대 0으로 채우지 않고 `null`(CSV 빈칸) + `_ok=0`으로 표기합니다.
- 코드 팩트체크(수치 실존 대조·부호 모순·강제 `null`·금지어 차단)에서 불합격하면 구체적 위반 사유를 전달해 최대 2회 재작성하고, 초과 시 코드 안전 요약만 출력하며 LLM 보조 점수는 전부 `null`로 비웁니다.

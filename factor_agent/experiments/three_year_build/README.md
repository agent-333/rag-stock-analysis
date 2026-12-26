# 3년치 피처 만들기 (2026-12-26)

2026년분만 있던 AI 점수와 재무 에이전트 결과를 2023-12 ~ 2026-12 로 넓힐 때 쓴 실행 스크립트입니다. 파이프라인 코드는 그대로 두고, 동시에 돌리기·토막 합치기·기간 넓히기만 여기서 합니다.

AI 채점은 구독 Claude CLI 로 `--model opus --effort medium` (Opus 5.5) 입니다. Claude Code 안에서 실행할 때는 명령 앞에 `env -u CLAUDECODE -u CLAUDE_CODE_ENTRYPOINT` 를 붙입니다. 채점 결과는 문서마다 캐시에 남아, 중간에 꺼져도 다시 실행하면 이어서 갑니다.

## 결과

| 결과물 | 기간 | AI 호출 | 대조 |
|---|---|---|---|
| KOSPI 비정형 | 2023-12-01 ~ 2026-12-09, 735일 | 리포트 4,454건 | 인용 원문 8,277 / 8,292 |
| NASDAQ 비정형 | 2023-12-11 ~ 2026-12-09, 752일 | 기사 6,695건 | 인용 원문 21,576 / 21,590 |
| 재무 에이전트 KOSPI | 2024-01-02 ~ 2026-12-01, 710일 | 날짜당 1회 + 재작성 | 본문 수치 32,268 / 32,269 |
| 재무 에이전트 NASDAQ | 2023-12-11 ~ 2026-12-09, 752일 | 날짜당 1회 + 재작성 | 본문 수치 25,514 / 25,515 |

## 순서

### 1. KOSPI 비정형 (`structuring/` 에서)

통째로 뽑으면 PDF 한 건에 2초쯤 걸려 3시간이 넘습니다. 기간을 토막 내 동시에 뽑고 합칩니다.

```bash
# 토막마다 (예: 2024-05-01 ~ 2024-08-31). 여러 토막을 동시에 실행
python -m pipeline.cli prepare --from 2024-05-01 --to 2024-08-31 --out-dir <작업>/chunks/c2
# 토막마다 채점 (동시 8줄기)
PYTHONPATH=. python ../experiments/three_year_build/kospi_score_driver.py <작업>/chunks/c2/prepared_state.json <작업>/cache 8
# 토막 합치기 → 캐시 모으기 → 표 만들기
python ../experiments/three_year_build/kospi_merge_states.py <작업>/full <작업>/chunks/c1 <작업>/chunks/c2 ...
cp <작업>/cache/w*/cache_*.json <작업>/full/llm_claude_cli_cache/
python -m pipeline.cli build --out-dir <작업>/full --llm-mode claude-cli --claude-model opus
```

### 2. NASDAQ 비정형 (`structuring/` 에서)

```bash
export NASDAQ_TIER_B_START=2023-12-11     # 기사 채점 구간을 2026년 앞까지 넓힘 (과거 기사 파일도 읽음)
python -m pipeline_nasdaq.cli prepare --from 2023-12-11 --to 2026-12-09 --out-dir <작업>/nasdaq
python -m pipeline_nasdaq.cli build --out-dir <작업>/nasdaq --llm-mode claude-cli --claude-model opus --workers 12
```

기사 AI 점수가 3년으로 들어간 표는 `daily_nasdaq_head_3y_llm` 입니다.

### 3. 재무 에이전트 (`fin_agent/` 에서)

```bash
# KOSPI: 2024~2025년 잠정실적 공시 원문 받기 → 3년 준비 자료 → 블록 → 기존 2026년 블록과 비교
python ../structuring/collectors/kr/download_kr_dart_docs.py
PYTHONPATH=. python ../experiments/three_year_build/fin_kospi_3y_build.py cache <작업>/fin_kospi
PYTHONPATH=. python ../experiments/three_year_build/fin_kospi_3y_build.py blocks <작업>/fin_kospi
PYTHONPATH=. python ../experiments/three_year_build/fin_kospi_3y_build.py compare <작업>/fin_kospi

# live 판정 (날짜별 동시 실행). KOSPI 는 3년 블록 폴더를 환경변수로 지정
FIN_KOSPI_YONGJU=<작업>/fin_kospi/yongju FIN_KOSPI_FACTS=<작업>/fin_kospi/facts/fin_facts_company_2026.json \
  PYTHONPATH=. python ../experiments/three_year_build/fin_live_driver.py KOSPI <작업>/fin_live 14
# NASDAQ: 기대치 축의 재료를 3년 기사 점수 표로 지정
FIN_NASDAQ_UNSTRUCT=<NASDAQ 결과>/daily_nasdaq_unstructured.json FIN_NASDAQ_HEAD=<NASDAQ 결과>/daily_nasdaq_head_3y_llm.json \
  PYTHONPATH=. python ../experiments/three_year_build/fin_live_driver.py NASDAQ <작업>/fin_live 14 2023-12-11 2026-12-09
# 날짜별 결과를 일별 표로
PYTHONPATH=. python ../experiments/three_year_build/fin_merge.py KOSPI <작업>/fin_live/kospi <결과>/kospi
```

## 알아 둘 점

- KOSPI 재무 에이전트의 기대치 축과 `fin_fwd_` 칸은 2026년에만 값이 있습니다 (재료가 2026년 예상 PER).
- KOSPI 재무 에이전트는 2024-01-02 부터입니다. 2023년 12월은 그 달의 실적 시즌이 공시 목록 범위 밖입니다.
- KOSPI 수급표 숫자(`tbl_`)는 과거 PDF 가 적어 2024년 64%, 2025년 44% 만 채워집니다.
- 동시에 띄우는 `claude -p` 가 많으면 메모리를 많이 씁니다 (하나에 약 200MB). 32GB PC 에서 20개 안팎이 안정적이었습니다.

# factor_agent

리포트·뉴스·공시 같은 글과 재무제표를 예측 모델이 읽을 수 있는 일별 숫자로 바꾸는 코드입니다. `backend/` 와 서로 코드를 부르지 않고, 결과 파일로만 이어집니다.

## 두 덩어리

| 폴더 | 하는 일 |
|---|---|
| `structuring/` | 자료 받기와 정형화. `collectors/`(미국·한국 자료 수집), `pipeline/`(KOSPI 비정형 → 일별 숫자), `pipeline_nasdaq/`(NASDAQ 비정형 → 일별 숫자), `schema/`(칸 정의와 프롬프트) |
| `fin_agent/` | 재무 에이전트. `pipeline_fin/`(재무제표 → 발표일 기준으로 맞춘 숫자), `fin/`(LangGraph 에이전트와 판정 규칙) |

그 밖에 `experiments/`(실험 스크립트), `tests/`(테스트 164개), `docs/`(설계 문서, 결과물 안내문).

## 결과물이 가는 곳

- 일별 숫자(`daily_*_unstructured.json`, 재무 블록) → 예측 모델 입력
- 문서별 근거(`doc_evidence.jsonl`) → `backend/app/ingest/doc_evidence.py` 가 DB 문서에 인용문으로 붙임

## 처음 쓸 때

1. **설치** (Python 3.12, [uv](https://docs.astral.sh/uv/))
   ```powershell
   cd factor_agent
   uv sync
   ```
2. **자료 준비**: 코드는 저장소에 없는 원자료 파일을 읽습니다. 팀 공유 드라이브에서 받아 원하는 곳에 풉니다.
3. **`.env` 만들기**: `.env.example` 을 복사해 `.env` 로 이름을 바꾸고, 2번에서 푼 폴더 위치를 적습니다. 항목 설명은 파일 안에 있습니다.
4. **키 넣기**: 자료를 새로 받거나 AI 채점을 돌릴 때만 필요합니다. 같은 `.env` 에 적습니다. 테스트에는 필요 없습니다.
5. **확인**
   ```powershell
   uv run pytest
   ```
   자료가 있으면 164개가 통과합니다. 자료 없이 돌리면 실제 자료를 읽는 테스트는 실패하거나 건너뜁니다.

## 실행

`structuring/` 또는 `fin_agent/` 폴더로 들어가서 실행합니다.

```powershell
# KOSPI 비정형: 추출 → 결과물 (자세한 설명은 structuring/pipeline/README.md)
cd structuring
uv run python -m pipeline.cli prepare --from 2026-07-01 --to 2026-07-07 --out-dir ../outputs/slice_202607_w1
uv run python -m pipeline.cli build --out-dir ../outputs/slice_202607_w1 --llm-mode none
# 처음 한 번은 IBKS Daily 원본 PDF 215건에서 예상 PER 표를 만드느라 몇 분 더 걸립니다 (작업 폴더에 저장, 2026년 값만 있음)

# NASDAQ 비정형
uv run python -m pipeline_nasdaq.cli prepare --from 2026-07-01 --to 2026-07-07 --out-dir ../outputs/nasdaq_slice
uv run python -m pipeline_nasdaq.cli build --out-dir ../outputs/nasdaq_slice --llm-mode none

# 재무제표 → 일별 숫자
cd ../fin_agent
uv run python -m pipeline_fin.cli --start 2023-07-03 --end 2026-12-01

# 재무 에이전트 (날짜, 모드, 저장 폴더). 모드 off 는 AI 없이 규칙 라벨만 냅니다
uv run python -m fin.graph 2026-07-30 off ../outputs/fin_v1/graph
```

`--llm-mode none` 과 모드 `off` 는 AI를 부르지 않아 비용이 들지 않습니다.

## 올라가 있지 않은 것

원자료, 만들어진 결과 파일, `.env`, 가상환경은 저장소에 없습니다 (`.gitignore`).

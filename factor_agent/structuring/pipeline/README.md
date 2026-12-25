# KOSPI 비정형 피처 파이프라인 (v1.0)

단일 스키마([kospi_unstructured_v1.json](../schema/kospi_unstructured_v1.json)) 기준으로 **PDF 표 숫자(`tbl_*`) + 코드 집계(`cnt_*`/`cal_*`) + 단순화 LLM 점수(`llm_*`)**를 하나의 일별 표와 검수 리포트로 뽑는 파이프라인입니다.

## 산출물 4종 (한 번에 동시 생성)
| 파일 | 받는 사람 | 내용 |
|---|---|---|
| `daily_kospi_unstructured.json` (+ `.csv`, `.parquet`) | 용주 님 (예측 모델 head) | 거래일 × 통합 비정형 피처 넓은 표 (`cutoff=09:00 KST`, 결측 `null` + `_ok`) |
| `doc_evidence.jsonl` | 영환 님 (DB·리포트) | 문서 1건 × 요소 1개, 원문 인용 `evidence`, `evidence_checked(0/1)`, 3회 `calls`, `pdf_path` |
| `schema_kospi_v1.json` | 공통 | 단일 스키마 사전(열 이름·단위·원천·규칙) |
| `qa_report.html` | 정헌 님 (감독·검수) | 4대 자동 품질 게이트 + 기준표 3회 일치율 + 날짜별 드릴다운(PDF→표→근거→JSON) |

## 실행 방법

### 1) 전처리 & 결정론적 추출 (`prepare`)
공유 드라이브(`.env` 의 `DATA_DIR`) 또는 캐시 폴더에서 대상 거래일의 표 숫자·코드 집계·정제 본문(`llm_input_packet.json`)을 추출합니다.

```powershell
# factor_agent 에서 uv sync 를 마친 뒤, structuring 폴더에서 실행합니다
Set-Location structuring
uv run python -m pipeline.cli prepare `
  --from 2026-07-01 --to 2026-07-07 `
  --out-dir ../outputs/slice_202607_w1
```

### 2) LLM 채점 병합 & 최종 산출물·품질 리포트 생성 (`build`)

**A. 구독/에이전트 배치 모드** (`llm_runs/run1.jsonl` ~ `run3.jsonl` 병합):
```powershell
uv run python -m pipeline.cli build `
  --out-dir ../outputs/slice_202607_w1 `
  --llm-mode batch --runs-dir ../outputs/slice_202607_w1/llm_runs
```

**B. API 자동 모드** (`.env`에 `ANTHROPIC_API_KEY` 설정 후, `temperature=0` + SHA-256 디스크 캐시):
```powershell
uv run python -m pipeline.cli build `
  --out-dir ../outputs/slice_202607_w1 `
  --llm-mode api --n-runs 1
```

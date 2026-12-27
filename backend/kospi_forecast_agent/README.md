# KOSPI 예측 (전처리 → 예측 → 결과 CSV)

KOSPI 지수의 1~25거래일 뒤 값을 분위수(q05·q10·q50·q90·q95)로 예측합니다.
리포트팀에 넘기는 결과는 `export_forecast.py` 가 만드는 CSV 하나입니다.
NASDAQ 도 같은 틀로 예측해 같은 양식의 CSV 를 만듭니다 (6번).

## 1. 준비

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate            # macOS·리눅스: source .venv/bin/activate
pip install -r requirements.txt   # 만든 환경: Python 3.14 (GitHub 자동 시험은 3.12)
pip install -r kospi_forecast_agent/requirements-extra.txt   # (선택) Chronos·TimesFM
```

- 필요한 라이브러리는 `backend/requirements.txt` 에 모두 있습니다.
  `chronos-forecasting`, `timesfm` 은 무거워서 `kospi_forecast_agent/requirements-extra.txt` 에 따로 두었고, 없으면 그 모델만 건너뜁니다.
- `backend/.env` 를 만들고 키를 적습니다 (이름은 `backend/.env.example` 참고, **이 파일은 올리지 않습니다**).
  - `KRX_API_KEY` (한국거래소 Open API, 예전 이름 `KRX_AUTH_KEY` 도 됨), `DART_API_KEY` (OpenDART)
  - `DATA_DIR`: 팀 공유 드라이브 폴더. 비워 두면 `다운로드/rag-stock-data` 를 씁니다.
- 자료·결과 파일은 깃허브에 없고 **드라이브**에 있습니다. 드라이브의 `rag-stock-data` 폴더를 `DATA_DIR` 위치에 두면
  2단계부터 바로 실행할 수 있습니다.

## 2. 실행 순서

명령은 모두 `backend` 폴더에서 실행합니다. 이미 결과 파일이 있는 단계는 건너뛰어도 됩니다.

| 순서 | 명령 | 만드는 것 (`DATA_DIR` 기준) |
|---|---|---|
| 1 자료 받기 | `python krx_collect.py --start 20160101 --end 20261211 --datasets krx_idx,kospi_idx,kosdaq_idx,kospi_stk` 등 | `raw/krx/` |
| | `python dart_industry.py` → `python dart_valuation.py --start 20160101 --end 20261211` | `raw/dart/`, `processed/valuation_daily.csv` |
| | `python macro_collect.py` | `raw/macro_extra/` (원자재·환율·물가·고용, 키 필요 없음) |
| | 정보데이터시스템 JSON, 4팀 미국 자료는 드라이브에서 복사 | `raw/krx_web/`, `raw/4팀_미국데이터*/` |
| 2 하루 단위 표 | `python eda_krx7.py --table-only` (원본이 늘었으면 `--rebuild` 추가) | `processed/kospi_daily_2016_2026.csv` (KOSPI 하루 단위 표) |
| | `python us_market.py` | `processed/nasdaq_daily_2016_2026.csv` |
| | `python analysis/panel.py` | `processed/` 의 정제 패널 (`stock_daily.parquet` 등) |
| 3 입력 변수 | `python index_correlation.py` → `python index_prediction_inputs.py` → `python index_long_inputs.py` | `processed/index_corr/` |
| | `python sector_daily.py` → `python eda_deep_data.py` → `python eda_deep.py` | `processed/eda_deep/candidates_daily.csv` |
| 4 예측 실험 | `cd kospi_forecast_agent` 후 `python h25_config.py` | `configs/experiment_h25_*.yaml`, `configs/h25_feature_sets.json` |
| | `python h25_run.py valid` → `python h25_run.py select` → `python h25_run.py test` | `kospi_forecast_agent/outputs_h25_test/full/predictions.parquet` |
| 5 결과 CSV | `python export_forecast.py` | `예측/kospi_forecast.csv` |

- 4단계 `valid` 는 LightGBM 과 견줄 후보 모델(기준선 포함)을 모두 돌려서 오래 걸립니다 (`--jobs` 로 동시에 돌릴 수를 정합니다). 빠르게 확인만 하려면 `--mode smoke`.
- CSV 에 쓰는 LightGBM (규제 강화) · 입력 기간 120일 · 입력 조합 `stable` 은 `select` 가 고른 설정입니다 (`outputs_h25/selected.json`).
- 모든 입력은 기준일 장 마감까지 알 수 있는 값만 씁니다. 미국 자료는 '기준일보다 앞선 미국 날짜'의 값만 붙입니다.
- `--table-only` 를 빼면 `eda_krx7.py` 가 KRX 원본 7종 EDA 페이지(`docs/eda/krx_eda.html`)도 만듭니다. 페이지 틀은 `backend/eda_krx7_template.html` 입니다.

## 3. 결과 CSV (리포트팀 약속 양식)

`python export_forecast.py` → `DATA_DIR/예측/kospi_forecast.csv`

| 열 | 뜻 |
|---|---|
| `base_date` | 이 날 장 마감까지의 자료로 낸 예측 |
| `h` | 몇 거래일 뒤인가 (1~10) |
| `target_date` | h 거래일 뒤의 한국 거래일 (자료가 끝난 뒤의 날짜는 휴장일을 빼고 계산) |
| `q05` `q10` `q50` `q90` `q95` | 지수 포인트 분위수 |
| `model` | 모델 이름 (기본: LightGBM (규제 강화), 입력 조합 stable) |
| `garch_vol` | 다음 날 예상 변동성 (연율 %, GARCH(1,1)) |
| `p_high` | 고변동성 국면 확률 (0~1, 2국면 마르코프 전환 모형의 그날까지 정보로 낸 확률) |

- 기준일은 평가 실행의 기준일 전체입니다 (2025-09-11 ~ 2026-12-11, 처음 워밍업 기간 제외).
- 다른 모델로 바꾸려면: `python export_forecast.py --model "앙상블" --features "전체 결합"`

## 4. 모델 파일에 대해

이 실험은 기준일마다 그 전까지의 자료로 모델을 **다시 학습**해 예측합니다 (미래 정보가 섞이지 않게).
그래서 저장해 두는 학습된 모델 파일이 따로 없습니다. 같은 결과는 `configs/` 의 설정과 2단계 실행 순서로 다시 만들 수 있고,
실행 결과(`outputs_*` 폴더)는 용량이 커서(약 1.5GB) 깃허브 대신 드라이브에 올립니다.

## 5. 폴더 안내

- `src/`: 자료 읽기(`data`), 변수(`features`), 모델(`models`), 평가(`evaluation`), 실행 흐름(`graph`)
  - LightGBM 은 `src/models/baselines.py` 에 있습니다. 모델 목록(`registry.py`)이 다른 비교 모델 파일도 함께 불러오므로 같이 둡니다.
- `tests/`: 미래 정보가 섞이지 않는지 등을 확인하는 시험 (`python -m pytest tests`)
- 변동성(`garch_vol`)·국면 확률(`p_high`)은 `backend/analysis/features.py`, `relations.py` 가 계산합니다.

## 6. NASDAQ 예측 (KOSPI 와 같은 틀)

NASDAQ 종합지수를 같은 방법(1~25거래일 뒤 분위수, 같은 모델·재학습 주기·구간 보정·평가 구간)으로 예측하고,
KOSPI 와 **같은 양식**의 CSV 를 `DATA_DIR/예측/nasdaq_forecast.csv` 로 내보냅니다.

**필요한 자료** (`DATA_DIR/processed/`, 드라이브에 있습니다. 직접 만들려면 2번 표의 2·3단계)

| 파일 | 쓰임 |
|---|---|
| `nasdaq_daily_2016_2026.csv` | NASDAQ 종가와 미국 시장 변수 (`us_market.py`) |
| `kospi_daily_2016_2026.csv` | 같은 날 낮에 끝난 KOSPI 의 수익률 (`eda_krx7.py`) |
| `eda_deep/candidates_daily.csv` | deep EDA 변수 27개 (`eda_deep.py`). 입력 후보로만 쓰입니다 |

**실행 순서** (`backend/kospi_forecast_agent` 폴더에서)

| 순서 | 명령 | 만드는 것 |
|---|---|---|
| 1 설정 | `python nasdaq_config.py` | `configs/experiment_nasdaq_h25.yaml`, `configs/nasdaq_h25_feature_sets.json`, `DATA_DIR/processed/nasdaq_fc/kr_sameday.csv` |
| 2 예측 | `python nasdaq_run.py run --only naive lgbm_reg` | `outputs_nasdaq_h25/full/raw/` |
| 3 채점·선정 | `python nasdaq_run.py score` | `outputs_nasdaq_h25/full/` 의 `board.csv`, `selected.json`, `predictions.parquet` |
| 4 결과 CSV | `python nasdaq_export.py` | `DATA_DIR/예측/nasdaq_forecast.csv` |

- 2단계의 `--only naive lgbm_reg` 는 CSV 에 필요한 것만 돌립니다 (기준선 + LightGBM 규제 강화, 몇 분). Chronos·TimesFM 은 필요 없습니다.
  `--only` 를 빼면 견줄 모델까지 52개를 모두 돌립니다 (VAR, Ridge, LightGBM, iTransformer, MTGNN, 설치돼 있으면 Chronos-3·TimesFM).
- 내보내는 설정은 3단계가 고릅니다: LightGBM (규제 강화) 안에서 **검증 구간** MAPE 가 가장 낮은 것. 지금은 입력 기간 120일 · 입력 조합 `base7`
  (NASDAQ·러셀 2000 수익률, VIX 변화율, 10년 금리 변화, Baa 스프레드 변화, 달러 인덱스·금 수익률)입니다.
- 구간: 검증 250거래일(2024-08-22 ~ 2025-08-21) → 평가 250거래일(2025-09-29 ~ 2026-09-25, 정답이 2026-10-31 까지) → 평가 뒤(자료의 끝까지).
  입력 조합은 검증 구간보다 앞선 자료만으로 정합니다.
- KOSPI CSV 와 다른 점은 날짜뿐입니다. `base_date` 는 **미국 거래일**(그날 미국 장 마감까지의 자료), `target_date` 는 미국 거래일 달력으로 셉니다.
  자료가 끝난 뒤의 미국 휴장일은 `nasdaq_export.py` 의 `US_HOLIDAYS` 에 적습니다. 기준일은 2025-09-29 ~ 2026-12-09 입니다 (미국 자료가 12-09 까지).
- 미래 정보 차단: 미국 변수는 기준일 장 마감 값, deep EDA 변수는 그날 한국 시각 09:00 이전 값, KOSPI 수익률은 같은 날짜의 한국 장 마감 값
  (같은 날짜 미국 장이 열리기 전)만 씁니다.
- 성적 (평가 250거래일, D+1~D+25 MAPE): 내보낸 설정 2.98%, 랜덤워크 2.79%. 돌린 52개 설정 가운데 랜덤워크를 뚜렷하게 이긴 것은 없습니다.
  가운데 예측값보다 **범위**(90% 구간이 실제 값의 89%를 담음)를 쓰는 용도로 보는 것이 맞습니다.

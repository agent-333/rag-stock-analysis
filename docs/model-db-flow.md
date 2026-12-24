# 예측 모델 ↔ DB ↔ 리포트 연결 설계안

> 작성: 영환 (2026-12-13) · 상태: **제안** (용주·정헌 확인 후 확정)
> 목표: 매일 돌아가는 흐름 **수집 → DB → 예측 → DB → 리포트**가 끊기지 않게, 무료 DB(500MB) 안에서 연결합니다.

## 1. 한 줄 요약

원본은 공유 드라이브에 두고, **DB에는 "하루 1줄" 숫자만** 넣습니다: 시장 지표, 모델 변수(피처), 예측값.
모델은 학습할 때만 원본 파일을 읽고, 매일 예측할 때는 DB만 읽고 DB에 씁니다. 리포트는 DB의 예측값을 읽습니다.

## 2. 왜 원본을 다 넣지 않나

DB 실측: 숫자 1개 ≈ 211바이트, 문서 조각 1개 ≈ 6.9KB (2026-12-13, 현재 DB 339MB).

| 자료 | DB에 그대로 넣으면 |
|---|---|
| 미국 종목 시세 8,861개 × 10년 | 약 5GB |
| KRX 종목 시세 3,290개 × 10년 | 약 2GB |
| 미국 뉴스 914,204건 (검색용) | 약 6GB |
| 미국 공시(SEC) 원본 | 7GB |

합치면 13GB 이상이라 무료(500MB)도, Pro(8GB, 월 $25)도 넘습니다.

## 3. 흐름

```
[공유 드라이브: 원본]
   │  (학습할 때만)
   ▼
[모델 코드] ──변수(피처) 계산──▶ DB observations (feat:*)
   │                                   │
   │ (매일) DB에서 변수 읽기 ◀─────────┘
   ▼
예측 ──▶ DB predictions ──▶ 리포트 predict() 가 읽음 ──▶ reports
```

## 4. 표 설계

### 4-1. 하루 1줄 숫자 → 기존 `series` / `observations` 그대로 사용 (새 표 없음)

`observations(series_key, date, value, available_at)`. 새로 넣을 것과 이름 규칙:

| 담당 | series_key 예 | 내용 | available_at |
|---|---|---|---|
| 용주 | `krx:KOSPI:per`, `krx:KOSPI:pbr`, `krx:KOSPI:div_yield` | 지수 PER·PBR·배당수익률 | 당일 |
| 용주 | `krx:KOSPI:foreign_hold_pct` | 외국인 보유 비중 | 당일 |
| 용주 | `krx:KOSPI:short_value` | 공매도 거래대금 | 당일 |
| 용주 | `feat:<변수이름>` (예: `feat:breadth_up_ratio`) | 모델 입력 변수 15개 (종목 시세 등을 하루 1줄로 줄인 값) | 그 값을 계산할 수 있게 된 날 |
| 정헌 | `us:<이름>` (예: `us:breadth_up_ratio`, `us:news_sentiment`) | 미국 종목·뉴스·공시를 하루 1줄로 줄인 값 | 미국 D일 → **D+1** |

- 이미 들어간 것: 토스 KOSPI·KOSDAQ 종가·투자자별 순매수(10년), ECOS·FRED, KRX 업종(1~6월), 미국 지수 17개(`yf:*`)·FRED 20개(2026-06-30까지, `app/ingest/us_market.py`).
- **available_at 규칙이 핵심**입니다. "그 숫자를 처음 알 수 있었던 날"을 넣어야 백테스트에서 미래 정보가 섞이지 않습니다.

### 4-2. 예측값 → 새 표 `predictions`

리포트의 `predict(as_of, index) -> dict` 약속과 같은 열을 씁니다.

```sql
create table if not exists predictions (
  as_of      date not null,             -- 이 날 장 마감까지의 자료로 예측
  index_name text not null,             -- 'KOSPI'
  horizon    text not null,             -- '1d' (다음 거래일)
  model      text not null,             -- 예: 'ridge-v1'
  direction  text,                      -- 'up' / 'down'
  value      double precision,          -- 예측 수익률(%) 등, 없으면 null
  confidence double precision,          -- 0~1, 없으면 null
  extra      jsonb not null default '{}', -- 구간 예측(분위수) 등 모델별 추가 값
  created_at timestamptz not null default now(),
  primary key (as_of, index_name, horizon, model)
);
```

- 용주 님 모델이 하루 1행씩 씁니다 (7~11월 백테스트 기간 분량부터).
- 리포트 쪽 `predict()`는 이 표에서 `as_of` 행을 읽고, 없으면 지금의 기준선(어제 방향 유지)으로 대신합니다 → 영환 작업.

## 5. 넣는 방법 (코드 예)

숫자는 기존 적재 함수를 그대로 쓰면 됩니다 (같은 날짜는 덮어쓰기라 여러 번 실행해도 안전).

```python
from datetime import date, timedelta
from app.ingest.structured import load

series = {"feat:breadth_up_ratio": {"series_key": "feat:breadth_up_ratio", "source": "model",
                                    "name": "오른 종목 비율", "unit": "%", "freq": "D"}}
d = date(2026, 11, 30)
obs = {("feat:breadth_up_ratio", d): ("feat:breadth_up_ratio", d, 54.0, d)}  # (키, 날짜, 값, available_at)
load(series, obs)
```

## 6. 용량 계획

| 항목 | 예상 |
|---|---|
| 현재 | 339MB |
| KRX 시장 지표 + 모델 변수 + 미국 하루 요약 | 약 20MB |
| predictions | 1MB 미만 |
| 12월 매일 리포트용 문서 (12/10~) | 약 30MB |
| **합계** | **약 390MB** (무료 500MB, 문서 적재 안전선 400MB) |

## 7. 정할 것 (체크리스트)

- [ ] 용주: 모델 변수 15개의 이름·뜻·available_at, PER·PBR·외국인·공매도 원본 전달 방법
- [ ] 용주: predictions에 쓸 모델 이름, value·confidence 의미, 7~11월 예측 일정
- [ ] 정헌: 미국 하루 요약 지표 후보와 계산 방법, 7/1~12/9 추가 수집 가능 여부
- [ ] 영환: predictions 표 생성, 리포트 `predict()` 연결

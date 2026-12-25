# yfinance: 지수·선물·종목 일별 시세

| 항목 | 내용 |
|---|---|
| 무엇을 | 일봉 (시가·고가·저가·종가·수정종가·거래량·배당·분할) |
| 출처 | Yahoo Finance (`yfinance` 1.8.0) |
| 기간 | 2015-05-28 ~ 2026-06-30 (분석 기간 2016-07-01의 400일 전부터. 이동평균·전년 대비 계산용) |
| 건수 | 지수·선물 17개, 종목 8,861개 |
| 용량 | 3.1GB |
| 수집 | 2026-12-11 ~ 12, `download_yfinance.py` |

## 파일 구성

- `data/market/<티커>.json`: 지수·선물·ETF 17개
- `data/stocks/<티커>.json`: 종목 8,861개
- `data/_failed.txt`: Yahoo에 데이터가 없던 티커 1,477줄

파일 이름에서 `^`와 `=`는 `_`로 바꿨다 (`^GSPC` → `_GSPC.json`, `ES=F` → `ES_F.json`). 파일 안의 `ticker`는 원래 표기다.

| `market/` 티커 | 내용 |
|---|---|
| `^KS11`, `^KQ11` | KOSPI, KOSDAQ |
| `EWY` | 한국 ETF (미국 상장) |
| `^GSPC`, `^IXIC`, `^DJI`, `^RUT` | S&P 500, 나스닥, 다우, 러셀 2000 |
| `^SOX` | 필라델피아 반도체 |
| `^N225`, `^TWII`, `000001.SS`, `^HSI` | 닛케이, 대만 가권, 상하이, 항셍 |
| `ES=F`, `NQ=F` | S&P 500 선물, 나스닥 100 선물 |
| `GC=F`, `HG=F` | 금, 구리 선물 |
| `DX-Y.NYB` | 달러 인덱스 |

## 열 설명

맨 위: `ticker`, `description`, `source`, `yfinance_version`, `exchange_timezone`, `downloaded_at`(UTC), `request`, `rows`

`rows`의 각 행:

| 열 | 뜻 |
|---|---|
| `date` | 거래일. 거래소 현지 날짜 (`exchange_timezone`) |
| `open`, `high`, `low`, `close` | 시가·고가·저가·종가. 분할은 반영, 배당은 미반영 |
| `adj_close` | 수정종가. 분할과 배당을 모두 반영 |
| `volume` | 거래량 (주). 지수는 0이거나 의미가 다름 |
| `dividends` | 그날 배당락 금액 (없으면 0) |
| `splits` | 그날 분할 비율 (없으면 0) |

## 기준 시각(as_of)

- `date` 행은 그 거래소의 그날 장 마감 뒤에 알 수 있다
- 미국 D일 종가는 한국 시간 D+1일 새벽에 나온다. KOSPI D+1일 예측 피처로 붙인다. 같은 `date`끼리 붙이면 누수다
- 아시아 지수(닛케이, 상하이, 항셍, 대만)는 KOSPI와 같은 날 거의 같은 시간에 마감한다. D일 값으로 D일 KOSPI 종가를 예측하면 누수다

## 주의점

- 가격 수준(이동평균 대비, 지지선 등)은 `close`, 수익률은 `adj_close`로 계산한다. `adj_close`는 이후에 나온 배당까지 반영해 과거 값을 다시 계산한 수치라, 과거 시점에는 존재하지 않던 숫자다
- `close`도 수집일까지의 분할이 반영돼 있다. 2026-06-30 이후 분할한 종목은 과거 가격이 당시 실제 가격과 다르다 (수익률에는 영향 없음)
- 거래소마다 휴일이 다르다. 날짜로 합칠 때 빈 날을 직전 값으로 채울지 정해야 한다
- 2015-05-28 이후 상장한 종목은 상장일부터 있다
- 선물(`ES=F` 등)은 근월물을 이어 붙인 값이라 만기 교체일에 가격이 튄다

## 빠진 것

- 데이터 없음 1,477개 종목 (전체의 14%): 워런트(`…W`), 유닛(`…U`), 권리(`…R`), 우선주(`F-PC` 등), OTC 외국 주식(`…F`, `…Y`), 2026-06-30 이후 상장 종목. 표본 25개를 다시 요청해 전부 Yahoo에 없음을 확인했다. 목록은 `_failed.txt`
- 거래소별: Nasdaq 604, OTC 562, NYSE 164, 거래소 미기재 129, CBOE 17
- 상장폐지된 종목: 대상 목록(`universe`)이 현재 상장 회사라서 없다
- 분봉·호가: 일봉만 받았다

## 읽는 예시

```python
import json
import pandas as pd

d = json.load(open("yfinance/data/market/_GSPC.json", encoding="utf-8"))
spx = pd.DataFrame(d["rows"]).set_index("date")
spx["ret"] = spx["adj_close"].pct_change()
```

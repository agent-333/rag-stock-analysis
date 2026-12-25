# universe: 미국 상장 티커 목록

| 항목 | 내용 |
|---|---|
| 무엇을 | SEC에 등록된 티커 전체 목록. Finnhub·yfinance 수집이 이 목록을 기준으로 돈다 |
| 출처 | SEC `https://www.sec.gov/files/company_tickers_exchange.json` |
| 기간 | 2026-12-11 시점의 목록 (과거 시점 목록 아님) |
| 건수 | 10,338개 (Nasdaq 4,336 / NYSE 3,245 / OTC 2,550 / 거래소 미기재 149 / CBOE 44 / TXSE 14) |
| 용량 | 1MB |
| 수집 | 2026-12-11, `download_universe.py` |

## 파일 구성

- `us_tickers.json`: 파일 1개

## 열 설명

맨 위: `source`, `downloaded_at`(UTC), `count`, `tickers`(목록)

`tickers`의 각 항목:

| 열 | 뜻 |
|---|---|
| `cik` | SEC 회사 번호 (숫자). EDGAR 파일과 묶을 때 쓰는 키 |
| `name` | 회사 이름 |
| `ticker` | 티커. 우선주·클래스 주식은 `BRK-B`, `F-PC`처럼 `-`로 적힘 |
| `exchange` | 거래소 (Nasdaq, NYSE, OTC, CBOE, TXSE, null) |

## 기준 시각(as_of)

수집일 현재 상장된 회사 목록이다. 2016~2026년 사이에 상장폐지된 회사는 들어 있지 않다.
과거 시점 백테스트에서 이 목록만 쓰면 살아남은 회사만 보게 된다 (생존 편향).

## 주의점

- 한 회사(`cik`)가 티커 여러 개를 가진다 (보통주, 우선주, 워런트, 유닛)
- 보통주만 쓰려면 `exchange`가 Nasdaq·NYSE이고 티커에 `-`가 없으며 끝이 W·U·R이 아닌 것으로 거른다 (정확한 구분은 아님)

## 읽는 예시

```python
import json
rows = json.load(open("universe/us_tickers.json", encoding="utf-8"))["tickers"]
nyse = [r["ticker"] for r in rows if r["exchange"] == "NYSE"]
```

# FRED: 미국 거시·금리 지표

| 항목 | 내용 |
|---|---|
| 무엇을 | 금리, 환율, 유가, 변동성, 물가, 고용, 생산, GDP 등 20개 시리즈 |
| 출처 | 세인트루이스 연준 FRED / ALFRED API |
| 기간 | 2015-05-28 ~ 2026-06-30 (분석 기간 2016-07-01의 400일 전부터. 전년 대비 계산용) |
| 건수 | 파일 20개 (시리즈당 1개) |
| 용량 | 3MB |
| 수집 | 2026-12-11, `download_fred.py` |

## 파일 구성

`data/<시리즈ID>.json`

| 방식 | 시리즈 | 주기 |
|---|---|---|
| latest (11개) | `DGS10` 국채 10년, `DGS2` 2년, `DGS3MO` 3개월, `T10Y2Y` 10년-2년 금리차, `DFF` 연방기금금리, `T10YIE` 10년 기대인플레이션, `BAA10Y` Baa 스프레드, `DEXKOUS` 원/달러, `DTWEXBGS` 달러지수, `DCOILWTICO` WTI, `VIXCLS` VIX | 일별 |
| vintage (9개) | `CPIAUCSL` CPI, `CPILFESL` 근원 CPI, `PCEPILFE` 근원 PCE, `UNRATE` 실업률, `PAYEMS` 비농업 고용, `INDPRO` 산업생산, `UMCSENT` 소비자심리 | 월별 |
| | `ICSA` 실업수당 청구 | 주별 |
| | `GDPC1` 실질 GDP | 분기별 |

## 열 설명

맨 위: `series_id`, `description_ko`, `mode`(latest 또는 vintage), `source`, `downloaded_at`(UTC), `request`, `meta`(FRED가 준 제목·단위·주기·계절조정), `observations`

`observations`의 각 행:

| 열 | 뜻 |
|---|---|
| `date` | 관측 대상 날짜. 월별 지표는 그 달 1일 (예: 5월 CPI는 `2026-05-01`) |
| `value` | 값. 단위는 `meta.units`. 휴일 등 값이 없는 날은 `null` |
| `realtime_start` | (vintage만) 이 값이 발표된 날 |
| `realtime_end` | (vintage만) 이 값이 다음 개정으로 바뀌기 전 마지막 날 |

## 기준 시각(as_of)

- latest 방식: 시장 가격이라 개정이 없다. `date` 당일 장 마감 뒤에 알 수 있다
- vintage 방식: 같은 `date`에 행이 여러 개 있다 (첫 발표값, 개정값들). 기준일 T에 알 수 있던 값은 `realtime_start <= T <= realtime_end`인 행이다
- `date`로 자르면 누수가 난다. 5월 CPI(`date` 2026-05-01)는 6월 중순에 발표된다

## 주의점

- vintage의 마지막 발표값은 `realtime_end`가 2026-06-30이다 (수집 종료일까지만 받았기 때문). "아직 유효한 값"이라는 뜻이다
- `DEXKOUS`는 미국 영업일 기준이다. 한국 영업일과 하루 어긋나는 날이 있다
- 받지 않은 시리즈: `SP500`(FRED에는 2016-12 이후만 있어 yfinance `^GSPC` 사용), 하이일드 스프레드 `BAMLH0A0HYM2`(최근 3년치만 제공)

## 읽는 예시

```python
import json
d = json.load(open("fred/data/CPIAUCSL.json", encoding="utf-8"))
T = "2026-03-31"
known = [o for o in d["observations"] if o["realtime_start"] <= T <= o["realtime_end"]]
```

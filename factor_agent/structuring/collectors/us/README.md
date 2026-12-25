# 4팀 미국·글로벌 데이터 (담당: 정헌)

출처: 「금융 데이터 출처와 앱 설계안」(2026-12-08) 7쪽, 12/9 회의록.

## 수집 기준

- 지수·거시·시세: 일봉, 10년치, 2016-07-01 ~ 2026-06-30
- 문서(뉴스·실적 보도자료): 6개월치, 2026-01-01 ~ 2026-06-30
- 대상 회사: 전수. 특정 종목을 고르지 않고 SEC에 등록된 티커 전부(`universe/us_tickers.json`, 10,338개)
- 형식: JSON 우선 (원본이 zip·tsv인 SEC 일괄 파일은 원본 그대로)
- API 키는 `.env`에만 둔다. `.env`는 Drive에 올리지 않는다 (`.env.example`이 양식)

## 수집 결과 (2026-12-12 완료)

전체 11GB, 파일 약 19,400개. `verify_all.py --deep` 결과 PASS 38, WARN 1, FAIL 0 (`VERIFY_REPORT.md`).
각 폴더의 `README.md`에 파일 구성, 열 설명, 기준 시각(as_of), 주의점, 읽는 예시가 있다.

| 폴더 | 무엇을 | 기간 | 건수 | 용량 |
|---|---|---|---|---|
| [universe](universe/README.md) | SEC 등록 티커 목록 | 2026-12-11 시점 | 10,338개 | 1MB |
| [fred](fred/README.md) | 거시·금리 지표 | 2015-05-28 ~ 2026-06-30 | 시리즈 20개 | 3MB |
| [sec_edgar](sec_edgar/README.md) | 공시 목록·재무 일괄 파일 | 전체 이력 ~ 수집일 | zip 2개 | 2.9GB |
| | 내부자 거래 | 2016Q3 ~ 2026Q2 | zip 40개 | 0.4GB |
| | 실적 8-K 보도자료 | 2026-01-01 ~ 06-30 | 공시 8,240건, 첨부 10,464개 | 3.8GB |
| [finnhub](finnhub/README.md) | 회사 뉴스 | 2026-01-01 ~ 06-30 | 914,204건 | 0.6GB |
| | 월별 내부자 심리 | 2016-01 ~ 2026-12 | 211,622행 | |
| [tavily](tavily/README.md) | 시황·거시 주제 기사 (본문 포함) | 2026-01-01 ~ 06-30 | 1,431건 | 16MB |
| [yfinance](yfinance/README.md) | 지수·선물·종목 일봉 | 2015-05-28 ~ 2026-06-30 | 지수 17개, 종목 8,861개 | 3.1GB |

그 밖의 파일: `VERIFY_REPORT.md`(검증 항목별 결과), `MANIFEST.json`(파일별 크기·sha256), `verify_all.py`(검증 스크립트), `.env.example`(API 키 양식).

쓸 때 공통으로 지킬 것:
- 모든 데이터는 "그 시점에 알 수 있었는가"로 자른다. 자르는 열은 폴더별 README의 "기준 시각(as_of)"에 있다
- 미국 D일 값은 KOSPI D+1일 피처로 붙인다
- Finnhub 내부자 심리는 `(year, month) <= (2026, 6)`으로 자른다
- yfinance 가격 수준은 `close`, 수익률은 `adj_close`

아래 "실행 순서"부터는 수집 전에 쓴 계획과 방법이다. 소요 시간은 예상값이다.

## 실행 순서

```
python universe/download_universe.py
python fred/download_fred.py
python sec_edgar/download_edgar.py
python finnhub/download_finnhub.py
python tavily/download_tavily.py
uv run --no-project --with yfinance python yfinance/download_yfinance.py
```

모든 스크립트는 끊겨도 다시 실행하면 이어 받는다. yfinance 외에는 표준 라이브러리만 쓴다.
출처마다 서버가 달라 동시에 돌릴 수 있다. 동시에 돌리면 전체는 가장 긴 Finnhub 시간(11~14시간)에 끝난다.
소요 시간은 2026-12-12 표본 측정값으로 계산했다 (EDGAR 실적 8-K 하루치, yfinance 15종목, Finnhub 시총 순위별 10종목).

| 출처 | 필요한 것 | 받는 범위 | 예상 규모 |
|---|---|---|---|
| universe | SEC_USER_AGENT | SEC 등록 티커 전체 목록 | 몇 초 |
| FRED | FRED_API_KEY | 거시·금리 20개 시리즈 | 약 1분 |
| SEC EDGAR | SEC_USER_AGENT | 전체 회사 일괄 파일 + 내부자 거래 40분기 + 6개월 실적 8-K 전부 | 1시간 반~2시간, 약 7GB |
| Finnhub | FINNHUB_API_KEY | 전체 티커 뉴스 + 내부자 순매수 강도 | 11~14시간 (뉴스 8~11시간, 내부자 3시간 반), 약 1GB |
| Tavily | TAVILY_API_KEY | 시황 질의 10개 × 6개월 | 5~7분, 130 크레딧 |
| yfinance | 없음 | 지수·선물 17개 + 전체 티커 일봉 | 약 6시간 반, 3~5GB |

## universe

`universe/us_tickers.json`: SEC `company_tickers_exchange.json` 그대로 (cik, name, ticker, exchange).
2026-12-11 기준 10,338개 (Nasdaq 4,336 / NYSE 3,245 / OTC 2,550 / 기타). Finnhub·yfinance가 이 목록을 읽는다.

## FRED (`fred/data/<시리즈ID>.json`)

- 관측 기간 2015-05-28 ~ 2026-06-30 (전년 대비 계산용으로 시작일 400일 전부터)
- `latest` 방식 11개: 국채 10년·2년·3개월, 10년-2년 금리차, 연방기금금리, 기대인플레이션, Baa 스프레드, 원/달러, 달러지수, WTI, VIX
- `vintage` 방식 9개: CPI, 근원 CPI, 근원 PCE, 실업률, 비농업 고용, 실업수당 청구, 산업생산, 실질 GDP, 소비자심리
  - ALFRED 발표 이력. as_of 시점 값은 `realtime_start <= as_of <= realtime_end`인 행
  - 종료일까지의 발표만 받으므로 마지막 발표값의 `realtime_end`는 2026-06-30
- 제외: SP500(FRED에 2016-12 이후만 있음, yfinance로 받음), 하이일드 스프레드 BAMLH0A0HYM2(최근 3년치만 있음)

## SEC EDGAR (`sec_edgar/data/`)

| 부분 (`--parts`) | 저장 위치 | 내용 |
|---|---|---|
| `bulk` | `bulk/submissions.zip` (약 1.6GB) | 전체 회사의 공시 목록. 접수 시각 `acceptanceDateTime` 포함 |
| `bulk` | `bulk/companyfacts.zip` (약 1.4GB) | 전체 회사의 XBRL 재무 데이터. 항목마다 제출일 `filed` 포함 |
| `insider` | `insider/<연도>q<분기>_form345.zip` | 내부자 거래(Form 3·4·5) 전체, 2016Q3 ~ 2026Q2 40개 분기 |
| `earnings` | `8k_earnings/<접수일>`, `manifest.jsonl` | 2026-01-01 ~ 06-30에 접수된 모든 실적 8-K(Item 2.02)의 EX-99 첨부 |

- 일괄 파일은 받는 날의 최신 상태라 2026-06-30 이후 공시도 들어 있다. 쓸 때 `filed`·`filingDate`로 자른다
- 내부자 거래: zip 안의 `NONDERIV_TRANS.tsv`(주식 거래), `SUBMISSION.tsv`(발행회사·제출일), `REPORTINGOWNER.tsv`(보고자)를 `ACCESSION_NUMBER`로 묶는다. `TRANS_CODE` P=장내 매수, S=장내 매도
- as_of 기준: 실적 8-K는 `accepted_et`(SEC 접수 시각, 미국 동부시간), 내부자 거래는 `FILING_DATE`
- 실적 8-K 목록은 SEC 검색 API로 받고 일일 색인(`form.idx`) 건수와 대조한다. 검색 API가 가끔 일부만 돌려주기 때문
- 하루치 시험: 2026-05-07(실적 집중일) 8-K 797건 중 실적 521건, 첨부 625개, 182MB, 245초

## Finnhub (`finnhub/data/<부분>.jsonl`, 무료 플랜)

| 부분 | 무료 범위 | 내용 |
|---|---|---|
| `news` (기본) | 최근 1년 | 회사 뉴스 제목·요약·URL (본문 없음), 2026-01-01 ~ 06-30 |
| `insider_sentiment` (기본) | 2016년부터 전 기간 | 월별 내부자 순매수 강도 MSPR |
| `earnings` (선택) | 최근 4분기만 | EPS 실제치 vs 컨센서스. 수집 기간과 2~3개 분기만 겹침 |
| `recommendation` (선택) | 최근 4개월만 | 월별 투자의견 분포. 수집 기간(~2026-06-30)과 겹치지 않음 |

- 기본 실행은 `news`와 `insider_sentiment`만 받는다. 나머지는 `--parts earnings recommendation`으로 지정
- 분당 60회 제한 (응답 헤더로 확인). 요청 한 번에 뉴스 약 250건까지만 온다
- 뉴스는 티커마다 전체 기간을 한 번에 요청하고, 100건 이상이면 기간을 반씩 나눠 다시 요청한다. 시총 1위는 265회, 700위 이하는 1회 (2026-12-12 표본 측정)
- 무료 뉴스는 실행일 기준 1년 전까지만 있다. 2026-01-01 뉴스를 받으려면 2026-12-31까지 실행해야 한다
- Finnhub에 없는 티커는 `_<부분>_skipped.txt`에 기록
- 받지 않는 것: 실적 캘린더(무료는 과거 1개월), 주가·목표가·등급 변경(유료)

## FMP: 수집 대상에서 제외 (2026-12-12)

무료 Basic 플랜으로는 전수·10년 기준을 채울 수 없어 뺐다. 근거는 FMP 공식 요금표(`site.financialmodelingprep.com/api/pricing-md`)와 실제 키로 받은 응답.

- 대상 종목: FMP가 정한 87개(AAPL, TSLA, AMZN 외 84개)만 허용. 전체 10,338개의 0.8%. 그 밖의 종목은 402로 거절
- 기간: 재무제표·실적은 종목당 최근 5행, 재무비율은 연간 5행, 실적 캘린더는 최근 1개월, 뉴스는 미제공
- 현재 대형주 87개만 과거 10년 피처로 쓰면 백테스트에 미래 정보가 섞인다
- 유료 Starter(월 $29)는 미국 전체 종목을 주지만 과거 5년, 실적 캘린더 1년까지
- 대체: 재무 데이터는 EDGAR `companyfacts.zip`에 전체 회사분이 있다

## Tavily (`tavily/data/results.jsonl`, 무료: 월 1,000 크레딧)

- 질의 10개 × 14일 창 13개 (2026-01-01 ~ 06-30) = 130 크레딧, 창마다 최대 20건, 본문 포함
- 질의: FOMC, 미국 CPI, 고용, 국채금리, 미국 증시, AI 칩, 메모리 가격, 반도체 수출 규제, 관세, 원/달러
- 수집은 미리 끝내고, 리포트 생성 중에는 Tavily를 부르지 않는다 (부르면 as_of 이후 기사가 섞임)
- as_of 기준: `published_at`. Tavily 날짜는 게시 또는 수정 시각의 추정치라 실제보다 늦을 수 있다

## yfinance (`yfinance/data/`)

- `market/`: 지수·선물·ETF 17개 (EWY, KOSPI, KOSDAQ, S&P 500, 나스닥, 다우, SOX, 러셀, 닛케이, 대만 가권, 상하이, 항셍, S&P·나스닥 선물, 금, 구리, 달러 인덱스). 2026-12-11 수집 완료, 2015-05-28 ~ 2026-06-30
- `stocks/`: 전체 티커 일봉. Yahoo에 데이터가 없는 티커는 `_failed.txt`에 기록
- 가격 수준은 `close`, 수익률은 `adj_close` (`adj_close`는 이후 배당·분할을 반영해 과거를 다시 계산한 값)
- `date`는 거래소 현지 날짜. 미국 D일 종가는 KOSPI D+1일 예측 피처로 맞춰 붙인다

## 회의록 확인 항목: Finnhub·FMP 6개월치 리포트

- Finnhub: 증권사 리포트 원문 없음 (API 명세에 없음). 뉴스 요약만 6개월치 수집 가능
- FMP: 증권사 리포트 원문 없음. 투자의견 분포·목표가·실적 추정치만 있고, 실적 콜 녹취록은 Ultimate 플랜 전용

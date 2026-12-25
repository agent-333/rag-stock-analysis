# 수집 검증 보고서

- 생성: 2026-12-12 22:59
- 기준: 시세·거시 2016-07-01 ~ 2026-06-30, 문서 2026-01-01 ~ 2026-06-30
- 결과: PASS 38, WARN 1, FAIL 0, SKIP 0

| 출처 | 항목 | 판정 | 내용 |
|---|---|---|---|
| FRED | 시리즈 수 | PASS | 20/20개 |
| FRED | 종료일 이후 값 없음 | PASS | 전부 2026-06-30 이하 |
| FRED | 시작일 포함 | PASS | 전부 2016-07-01 이전부터 |
| FRED | 최근 값 있음 | PASS | 전부 종료일 200일 이내 값 있음 |
| FRED | 종료일 이후 개정 없음 | PASS | vintage 전부 realtime_start <= 종료일 |
| EDGAR | submissions.zip | PASS | 1.58GB |
| EDGAR | companyfacts.zip | PASS | 1.43GB |
| EDGAR | 내부자 거래 분기 | PASS | 40/40개 분기 (2016q3 ~ 2026q2) |
| EDGAR | 실적 8-K 영업일 | PASS | 129/129일 처리 |
| EDGAR | 실적 목록 읽기 | PASS | 10,464행, 실적 공시 8,240건 |
| EDGAR | 실적 접수일 범위 | PASS | 전부 2026-01-01 ~ 06-30 |
| EDGAR | 실적 첨부 파일 | PASS | 목록의 파일이 전부 있음 |
| EDGAR | 실적 첨부 중복 | PASS | 중복 없음 |
| EDGAR | 접수 시각 | PASS | 전부 있음 |
| Finnhub | news 티커 | PASS | 10,338/10,338개 처리 |
| Finnhub | news 거부 | PASS | 16개, 사유: {'HTTP 403: {"error":"You don\'t have acces': 16} |
| Finnhub | news 읽기 | PASS | 914,204행, 티커 8,134개 |
| Finnhub | news 기간 | PASS | 범위 밖 0건 / 914,204건 |
| Finnhub | news 중복 | PASS | 중복 없음 |
| Finnhub | insider_sentiment 티커 | PASS | 10,338/10,338개 처리 |
| Finnhub | insider_sentiment 거부 | PASS | 16개, 사유: {'HTTP 403: {"error":"You don\'t have acces': 16} |
| Finnhub | insider_sentiment 읽기 | PASS | 211,622행, 티커 5,697개 |
| Finnhub | insider_sentiment 기간 | WARN | 종료월 이후 12,693행 (쓸 때 잘라낼 것) |
| Tavily | 질의·기간 | PASS | 130/130회 완료 |
| Tavily | 읽기 | PASS | 1,431건 |
| Tavily | 게시일 범위 | PASS | 전부 2026-01-01 ~ 06-30 (앞뒤 하루 허용) |
| Tavily | URL 중복 | PASS | 중복 없음 |
| Tavily | 본문 | PASS | 본문 있는 기사 1,401/1,431건 |
| Tavily | 질의별 결과 | PASS | 질의별 건수 {'fomc': 153, 'us_cpi': 133, 'us_jobs': 191, 'treasury': 148, 'us_equity': 188, 'ai_chips': 146, 'memory': 166, 'export_ctrl': 77, 'tariffs': 153, 'dollar_won': 76} |
| yfinance | 지수·선물 | PASS | 17/17개 |
| yfinance | 종목 처리 | PASS | 받음 8,861 + 데이터 없음 1,477 / 전체 10,338 |
| yfinance | 오류로 못 받은 종목 | PASS | 없음 |
| yfinance | 데이터 없음 비율 | PASS | 1,477개 (14%). 2026-06-30 이후 상장 종목과 Yahoo 미수록 종목 |
| yfinance | 파일 읽기 | PASS | 8,878개 전부 읽힘 |
| yfinance | 종료일 이후 값 없음 | PASS | 전부 2026-06-30 이하 |
| yfinance | 시작 범위 | PASS | 전부 2015-05-28 이후 |
| 보안 | 키·연락처 유출 | PASS | 19,433개 파일에서 .env 값 5개 미검출 |
| 보안 | .env 업로드 제외 | PASS | .env는 MANIFEST에 넣지 않음. Drive에 올리지 말 것 |
| 목록 | MANIFEST.json | PASS | 파일 19,433개, 11.44GB |

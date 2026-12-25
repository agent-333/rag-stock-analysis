# Finnhub: 회사 뉴스, 내부자 심리

| 항목 | 내용 |
|---|---|
| 무엇을 | 종목별 뉴스(제목·요약)와 월별 내부자 순매수 강도 |
| 출처 | Finnhub API 무료 플랜 |
| 대상 | 전체 10,338개 티커를 요청 |
| 용량 | 0.6GB |
| 수집 | 2026-12-12, `download_finnhub.py` |

## 파일 구성

| 파일 | 무엇을 | 기간 | 건수 |
|---|---|---|---|
| `data/news.jsonl` | 회사 뉴스 | 2026-01-01 ~ 06-30 | 914,204건, 티커 8,134개 |
| `data/insider_sentiment.jsonl` | 월별 내부자 심리 | 2016-01 ~ 2026-12 | 211,622행, 티커 5,697개 |
| `data/_<부분>_done.txt` | 처리한 티커 (이어받기용) | | 10,338줄 |
| `data/_<부분>_skipped.txt` | Finnhub가 거절한 티커와 사유 | | 16줄 |

JSONL은 한 줄이 JSON 1개다.

## 열 설명

### news.jsonl

| 열 | 뜻 |
|---|---|
| `ticker` | 요청한 티커 |
| `id` | Finnhub 기사 번호 |
| `datetime` | 게시 시각 (유닉스 초, UTC) |
| `published_at` | 같은 시각의 ISO 형식 (UTC) |
| `headline` | 제목 |
| `summary` | 요약. 본문 전체는 없음 |
| `source` | 매체. Yahoo 515,258 / Benzinga 191,214 / SeekingAlpha 113,091 / CNBC 30,220 등 |
| `url` | 기사 주소 (Finnhub 경유 주소) |
| `related` | Finnhub가 붙인 관련 티커 |
| `category`, `image` | 분류(`company`), 그림 주소 |

### insider_sentiment.jsonl

| 열 | 뜻 |
|---|---|
| `ticker`, `symbol` | 티커 |
| `year`, `month` | 대상 연월 |
| `change` | 그 달 내부자 순매수 주식 수 (매수 − 매도) |
| `mspr` | 월별 주식 매수 비율. −100(전부 매도) ~ +100(전부 매수) |

## 기준 시각(as_of)

- 뉴스: `published_at`(UTC). 한국 시간으로 바꾸려면 9시간을 더한다
- 내부자 심리: 그 달이 끝난 뒤에 확정된다. (year, month) 값은 다음 달 이후 피처로 쓴다

## 주의점

- 내부자 심리에 2026-07 ~ 2026-12 행이 12,693개 있다. Finnhub가 종료일 지정을 무시하고 수집일까지 준 것이다. 쓸 때 `(year, month) <= (2026, 6)`으로 자른다
- 같은 기사가 여러 티커에 나온다 (`id`가 같고 `ticker`가 다름). 티커별 뉴스 수를 세는 데는 맞고, 전체 기사 수를 셀 때는 `id`로 중복을 뺀다
- 뉴스가 한 건도 없는 티커가 2,188개 있다 (소형주, OTC, 워런트). 오류가 아닌 "뉴스 없음"이다
- 대형주는 기사가 매우 많다. 티커별 기사 수 차이가 커서 건수를 그대로 피처로 쓰면 시가총액을 대신 재게 된다

## 빠진 것

- 2025년 이전 뉴스: 무료 플랜은 수집일 기준 최근 1년만 준다
- 거절된 티커 16개 (HTTP 403 "접근 권한 없음"): 뮤추얼 펀드 15개, 우선주 1개
- 실적 추정치(`earnings`)와 투자의견(`recommendation`): 무료는 최근 4분기·4개월만 줘서 수집 기간과 거의 겹치지 않아 받지 않았다. 스크립트의 `--parts`로 받을 수 있다
- 증권사 리포트 원문: Finnhub에 없다

## 읽는 예시

```python
import json
news = [json.loads(l) for l in open("finnhub/data/news.jsonl", encoding="utf-8")
        if '"ticker": "NVDA"' in l]

ins = [r for r in map(json.loads, open("finnhub/data/insider_sentiment.jsonl", encoding="utf-8"))
       if (r["year"], r["month"]) <= (2026, 6)]
```

`news.jsonl`은 600MB다. 한 번에 전부 읽으면 메모리를 수 GB 쓰므로 줄 단위로 걸러 읽는다.

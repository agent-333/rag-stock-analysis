# Tavily: 시황·거시 주제 기사

| 항목 | 내용 |
|---|---|
| 무엇을 | 주제 10개로 검색한 뉴스 기사. 본문 포함 |
| 출처 | Tavily Search API 무료 플랜 (`topic=news`) |
| 기간 | 2026-01-01 ~ 06-30 |
| 건수 | 1,431건 (본문 있는 것 1,401건) |
| 용량 | 16MB |
| 수집 | 2026-12-11, `download_tavily.py`, 130크레딧 사용 |

## 파일 구성

- `data/results.jsonl`: 기사 1건이 1줄
- `data/_done.txt`: 끝낸 질의·기간 (이어받기용, 130줄)

검색 방식: 질의 10개 × 14일 창 13개 = 130회, 회당 최대 20건.

| `query_id` | 주제 | 건수 |
|---|---|---|
| `fomc` | 연준 FOMC 금리 결정 | 153 |
| `us_cpi` | 미국 CPI | 133 |
| `us_jobs` | 미국 고용 | 191 |
| `treasury` | 국채 금리 | 148 |
| `us_equity` | 미국 증시 | 188 |
| `ai_chips` | AI 칩 | 146 |
| `memory` | 메모리 가격 | 166 |
| `export_ctrl` | 반도체 수출 규제 | 77 |
| `tariffs` | 관세 | 153 |
| `dollar_won` | 원/달러 | 76 |

## 열 설명

| 열 | 뜻 |
|---|---|
| `query_id`, `query` | 어느 질의로 찾았는지 (위 표), 실제 검색어(영어) |
| `window_start`, `window_end` | 검색한 14일 창 |
| `url`, `title` | 기사 주소, 제목 |
| `published_at` | 게시 시각 (ISO, UTC) |
| `published_date_raw` | Tavily가 준 날짜 원문 |
| `score` | Tavily 관련도 점수 (0~1) |
| `content` | 검색어와 관련된 발췌 |
| `raw_content` | 기사 본문 전체 (없으면 null) |
| `retrieved_at` | 수집 시각 (UTC) |

## 기준 시각(as_of)

`published_at`으로 자른다. `retrieved_at`은 수집한 시각(2026-12)이라 as_of에 쓰지 않는다.

## 주의점

- Tavily의 날짜는 게시 또는 수정 시각의 추정치다. 대부분 시각이 `00:00:00`으로 날짜까지만 있다. 장중·장후 구분이 필요한 분석에는 쓸 수 없고, 하루 단위로 쓰되 다음 날 정보로 취급하는 편이 안전하다
- 전수 뉴스가 아닌 검색 결과다. 창마다 관련도 상위 20건만 있으므로 "그 기간 기사 수"를 피처로 쓸 수 없다
- 한 기사가 여러 질의에 걸리면 처음 걸린 질의에만 들어 있다 (URL 중복 제거)
- `export_ctrl`, `dollar_won`은 창에 따라 20건을 채우지 못했다
- 리포트를 만들 때 Tavily를 실시간으로 부르면 as_of 이후 기사가 섞인다. 이 파일만 쓴다

## 읽는 예시

```python
import json
rows = [json.loads(l) for l in open("tavily/data/results.jsonl", encoding="utf-8")]
T = "2026-03-18"
fomc = [r for r in rows if r["query_id"] == "fomc" and r["published_at"][:10] < T]
```

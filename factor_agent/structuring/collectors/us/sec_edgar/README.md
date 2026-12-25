# SEC EDGAR: 공시 목록, 재무, 내부자 거래, 실적 보도자료

| 항목 | 내용 |
|---|---|
| 무엇을 | SEC 공시 원본. 전체 회사 대상 |
| 출처 | SEC EDGAR (`sec.gov`, `efts.sec.gov`) |
| 기간 | 부분마다 다름 (아래 표) |
| 용량 | 7.1GB |
| 수집 | 2026-12-12, `download_edgar.py` |

## 파일 구성

| 위치 | 무엇을 | 기간 | 건수 | 용량 |
|---|---|---|---|---|
| `data/bulk/submissions.zip` | 전체 회사의 공시 목록 | 회사별 전체 이력 ~ 수집일 | zip 1개 | 1.6GB |
| `data/bulk/companyfacts.zip` | 전체 회사의 XBRL 재무 수치 | 2009년경 ~ 수집일 | zip 1개 | 1.4GB |
| `data/insider/<연도>q<분기>_form345.zip` | 내부자 거래 (Form 3·4·5) | 2016Q3 ~ 2026Q2 | zip 40개 | 0.4GB |
| `data/8k_earnings/<접수일>` | 실적 발표 8-K(Item 2.02)의 보도자료 첨부 | 2026-01-01 ~ 06-30 접수분 | 공시 8,240건, 첨부 10,464개, 129 영업일 | 3.8GB |
| `data/8k_earnings/manifest.jsonl` | 위 첨부의 목록 | | 10,464행 | |

## 열 설명

### bulk/submissions.zip
회사마다 `CIK##########.json` (CIK 10자리). 공시가 많은 회사는 `CIK##########-submissions-001.json` 같은 추가 파일이 있다.
`filings.recent` 아래에 같은 길이의 배열이 나란히 있다: `accessionNumber`, `form`, `filingDate`, `reportDate`, `acceptanceDateTime`, `items`, `primaryDocument`.

### bulk/companyfacts.zip
회사마다 `CIK##########.json`. `facts` → 분류(`us-gaap`, `dei`) → 항목(`Revenues`, `NetIncomeLoss` 등) → `units` → 값 목록.
값 하나의 열: `val` 값, `start`·`end` 대상 기간, `fy`·`fp` 회계연도·분기, `form` 공시 종류, `filed` 제출일, `accn` 공시 번호.

### insider/*.zip
zip 안에 TSV 8개와 SEC가 쓴 설명서(`FORM_345_readme.htm`)가 있다. 모든 표는 `ACCESSION_NUMBER`로 묶는다.

| 파일 | 내용 |
|---|---|
| `SUBMISSION.tsv` | 공시 1건: 발행회사(`ISSUERCIK`, `ISSUERTRADINGSYMBOL`), 제출일 `FILING_DATE` |
| `REPORTINGOWNER.tsv` | 보고자: 이름, 임원·이사·10% 주주 여부, 직함 |
| `NONDERIV_TRANS.tsv` | 주식 거래: `TRANS_DATE`, `TRANS_CODE`(P 장내 매수, S 장내 매도, A 부여, M 옵션 행사 등), `TRANS_SHARES`, `TRANS_PRICEPERSHARE` |
| `DERIV_TRANS.tsv` | 옵션 등 파생 거래 |
| `NONDERIV_HOLDING.tsv`, `DERIV_HOLDING.tsv` | 보유 잔고 |
| `FOOTNOTES.tsv`, `OWNER_SIGNATURE.tsv` | 각주, 서명 |

### 8k_earnings/manifest.jsonl
첨부 1개가 1행.

| 열 | 뜻 |
|---|---|
| `accession` | 공시 번호 |
| `form` | `8-K` 또는 `8-K/A`(정정) |
| `items` | 8-K 항목 번호 목록. `2.02`가 실적 발표 |
| `cik`, `company`, `sic` | 회사 번호, 이름(티커 포함), 업종 코드 |
| `filing_date` | 접수일 |
| `period_ending` | 보고 대상일 |
| `accepted_et` | SEC 접수 시각. 미국 동부시간 |
| `exhibit_type` | 첨부 종류. `EX-99.1` 보도자료 7,947개, `EX-99.2` 발표 자료 1,913개, 그 외 |
| `description` | 첨부 설명 |
| `file` | 파일 경로 (`8k_earnings/` 기준) |
| `url` | SEC 원본 주소 |

첨부 파일 이름: `<공시번호>_<첨부종류>_<원래 파일명>`. `.htm` 10,436개, `.pdf` 28개.

## 기준 시각(as_of)

| 데이터 | 자르는 열 |
|---|---|
| 실적 8-K | `accepted_et`. 16:00(동부) 이후 접수는 미국 다음 거래일 정보 |
| 공시 목록 | `acceptanceDateTime` |
| 재무 수치 | `filed`. `end`(분기 말)로 자르면 누수 (분기 말 뒤 수 주 후에 제출됨) |
| 내부자 거래 | `FILING_DATE`. `TRANS_DATE`(거래일)로 자르면 누수 (거래 후 2영업일 안에 제출) |

## 주의점

- 일괄 파일 2개는 수집일(2026-12-12)의 최신 상태다. 2026-06-30 이후 공시가 들어 있으므로 쓸 때 위 열로 잘라야 한다
- `companyfacts`의 같은 항목·같은 기간에 값이 여러 개 있다 (원 공시와 이후 정정·재공시). `filed`가 기준일 이전인 것 중 가장 늦은 것을 쓴다
- 회사마다 쓰는 XBRL 항목 이름이 다르다 (매출이 `Revenues` 또는 `RevenueFromContractWithCustomerExcludingAssessedTax`)
- 실적 8-K 목록은 SEC 검색 API로 받고, 날마다 SEC 일일 색인의 8-K 건수와 대조했다
- 휴일(2026-01-01 등)은 폴더가 없다

## 빠진 것

- 8-K 본문(표지 문서)은 받지 않았다. 실적 수치는 EX-99 첨부에 있다
- 10-K·10-Q 원문은 받지 않았다. 재무 수치는 `companyfacts.zip`에 있다

## 읽는 예시

```python
import json, zipfile, io, csv

# 애플의 분기 순이익
with zipfile.ZipFile("sec_edgar/data/bulk/companyfacts.zip") as z:
    facts = json.loads(z.read("CIK0000320193.json"))
rows = facts["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"]

# 2026년 2분기 내부자 장내 매수
with zipfile.ZipFile("sec_edgar/data/insider/2026q2_form345.zip") as z:
    f = io.TextIOWrapper(z.open("NONDERIV_TRANS.tsv"), encoding="utf-8")
    buys = [r for r in csv.DictReader(f, delimiter="\t") if r["TRANS_CODE"] == "P"]
```

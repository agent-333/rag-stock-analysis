# KOSPI 전체 재무제표 (OpenDART fnlttSinglAcntAll)

수집 시각: 2026-12-17 (KST). 데이터: `<작업 폴더>/dart_fs/`

## 무엇을
- 대상: 2023-07-01~2026-09-30 중 하루라도 KOSPI에 있던 종목 990개 → 보통주 회사 **841개** (상폐·신규상장 포함)
  - 우선주·종류주 120개는 보통주 회사로 묶음 (`universe_tickers.csv`의 `common_cd`)
  - 제외 29개: 리츠·인프라펀드 27, 외국주권 2 (900140 엘브이엠씨홀딩스, 950210 프레스티지바이오파마)
  - corp_code 매핑 841/841 성공. 이 중 3곳(맵스리얼티, 한국ANKOR유전, 한국패러랠)은 펀드형이라 재무제표 API 응답이 전부 013(없음)
- 보고서: 사업연도 2023~2026의 1분기(11013)·반기(11012)·3분기(11014)·사업보고서(11011). FY2026 사업보고서는 아직 제출 전이라 요청하지 않음
- 재무상태표(BS)·손익계산서(IS)·포괄손익(CIS)·현금흐름표(CF)·자본변동표(SCE) 전 계정
- 연결(CFS)을 먼저 받고, 연결이 없으면(013) 별도(OFS)

## 건수
| | 값 |
|---|---|
| API 호출 | 14,578회 (한도 초과 0회) |
| 작업(회사×연도×보고서) | 12,615건: 연결 10,654 / 별도 1,534 / 없음 427 |
| 성공 중 연결 비율 | 87.4% |
| 정리 표 행 | 2,238,223 (회사 838) |
| split 행 수 | 학습 1,806,312 / 검증 152,528 / 범위 밖 279,383 |

보고서 단위 split: 검증 = 2026 반기보고서 809건(+ 2026 1분기 지연 제출 5, 3분기 조기 제출 2). 2023 1분기는 2023-07-01 전 제출이라 대부분 범위 밖.
자세한 표는 `verify_report.md`.

## 파일
| 파일 | 내용 |
|---|---|
| `universe_tickers.csv` | 종목별 첫/마지막 KOSPI 날짜, 우선주 여부, 보통주 코드, 제외 사유 |
| `universe_companies.csv` / `corp_map.csv` | 회사 목록 + corp_code |
| `raw/fs_raw.jsonl` (1.1GB) | API 응답 원본. 한 줄 = 한 호출 (corp_code, bsns_year, reprt_code, fs_div, status, message, fetched_at, list) |
| `raw/filings.jsonl` | 회사별 정기공시 목록(list.json, 2023-01-01~2026-12-31). 최초·정정 접수일 확인용 |
| `fs_tidy.parquet` (33MB) | 정리 표. 금액은 원 단위 float (쉼표·'-' 제거) |
| `verify_report.md`, `account_coverage.csv` | 검증 결과, 계정 보유율 |

### fs_tidy.parquet 칸
- `corp_code, common_cd, name, bsns_year, reprt_code, period`(1Q/H1/3Q/FY)`, fs_div`(CFS/OFS)
- `sj_div, sj_nm, account_id, account_nm, account_detail, ord, currency`(KRW 외 USD 일부 회사)
- `thstrm_amount`, `thstrm_add_amount`, `frmtrm_amount`, `frmtrm_q_amount`, `frmtrm_add_amount`, `bfefrmtrm_amount`
- `rcept_no`: API가 준 판. 정정이 있으면 대부분 **마지막 정정본**이다
- `rcept_dt`: 그 판의 접수일(공시목록 값)
- `report_nm`: 그 판의 이름
- `first_rcept_dt`: 같은 보고서의 최초 접수일
- `n_versions`: 같은 보고서의 판 수(정정·첨부추가 포함)
- `is_later_version`: 값이 최초본보다 뒤 판에서 온 것인지
- `split`: 학습(최초 접수일 2023-07-01~2026-06-30) / 검증(2026-07-01~09-30) / 범위 밖

## 시점 규칙 (누수 방지)
- **쓸 수 있는 날 = `first_rcept_dt` 다음 거래일부터.** split도 최초 접수일 기준이다.
- 정정본 처리: 정정이 있는 보고서 1,267건 중 1,090건은 API가 정정본을 줬다. 이런 행은 값이 나중에 고쳐진 값이다(`is_later_version`=True, 행의 10%). 정정 폭이 문제 되는 분석이면 이 행을 빼거나, 이전 판 원문을 따로 받아야 한다.
- 접수일: `rcept_no` 앞 8자리는 12,188건 중 12,169건이 목록 접수일과 같다. 나머지 19건은 하루 앞선다(예: DB하이텍 20250312… → 접수일 2025-03-13). 그래서 공시목록 값을 쓴다.
- 결산월이 12월이 아닌 회사도 있다. 최초 접수일은 보고서 이름(예: `반기보고서 (2025.09)`)으로 묶어 구한다.

## 누계 / 3개월 규칙
- **BS**: 시점 잔액. `thstrm_amount` = 기말, `frmtrm_amount` = 직전 사업연도 말
- **IS·CIS**
  - 1분기·반기·3분기의 `thstrm_amount` = **해당 분기 3개월**, `thstrm_add_amount` = 연초부터 **누계**
  - 사업보고서의 `thstrm_amount` = 연간
  - 4분기 3개월 = FY − 3분기 누계(`thstrm_add_amount`)
- **CF**: 분기·반기 보고서도 `thstrm_amount`가 **누계**다(`thstrm_add_amount` 없음).
  - 분기 3개월 = 이번 누계 − 직전 보고서 누계 (H1−1Q, 3Q−H1, FY−3Q)
  - 같은 연도 직전 보고서가 없으면 3개월 값을 만들지 않는다
- 이 가공은 수집 단계에서 하지 않았다. 원본 칸 그대로다.

## 검증
- 잠정실적(Drive 공정공시 원문) 대조, 2026년 2분기 3개월(연결):
  - SK하이닉스·LG전자·현대차: 매출·영업이익 차이 0~0.001%
  - 삼성전자: 7/30 정정 잠정실적(171.50조 / 89.49조)과 일치
- FY2025 사업보고서(연결):
  - 삼성전자: 매출 333.606조, 영업이익 43.601조, 이익잉여금 402.136조, 부채총계 130.622조
  - SK하이닉스: 매출 97.147조, 영업이익 47.206조, 이익잉여금 106.577조, 부채총계 55.441조
  - 전기(FY2024) 삼성 매출 300.871조, 영업이익 32.726조는 알려진 공시값과 같다
- 가짜 응답 시험: `test_fake.py` (이어받기·연결→별도 전환·split)

## 계정 보유율 (회사별 최신 사업보고서, 834개사)
| 개념 | 보유율 | 주요 account_id |
|---|---|---|
| 이익잉여금 | 98% | ifrs-full_RetainedEarnings |
| 부채총계 / 자본총계 | 99% | ifrs-full_Liabilities / ifrs-full_Equity |
| 유동자산 / 유동부채 | 93% | ifrs-full_CurrentAssets / CurrentLiabilities (금융사는 유동 구분 없음) |
| 현금및현금성자산 | 97% | ifrs-full_CashAndCashEquivalents |
| 차입금(사채 포함) | 84% | 단기 ShorttermBorrowings 39%, 장기 LongtermBorrowings 29%, NoncurrentPortionOfNoncurrentLoansReceived 21%, CurrentPortionOfLongtermBorrowings 17% — 회사마다 ID가 갈림 |
| 영업현금흐름 | 93% | ifrs-full_CashFlowsFromUsedInOperatingActivities |
| 설비투자 | 90% | ifrs-full_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities |
| 매출채권 | 88% | TradeAndOtherCurrentReceivables 52%, CurrentTradeReceivables 26%, dart_ShortTermTradeReceivable 9% |
| 재고자산 | 65% | ifrs-full_Inventories (금융·지주·서비스사는 없음) |
| **감가상각비** | **23%** | ifrs-full_AdjustmentsForDepreciationExpense. 대부분 회사는 CF 본문에 없고 주석에만 있다 |

## 주의점 · 빠진 것
- **EBITDA**: 감가상각비는 아래 「감가상각비(D&A) 보충」을 쓴다. 2023~2024년 중소형사는 아직 비어 있다.
- 차입금·매출채권은 account_id가 여러 개로 갈린다. 개념별로 ID 여러 개를 합쳐 써야 한다.
- 표준계정코드를 안 쓰는 행이 있다(`-표준계정코드 미사용-`). 이런 행은 `account_nm`으로 찾는다.
- 정정본 값이 들어 있다(위 시점 규칙 참고). 이전 판 값은 받지 않았다.
- 금융업(은행·보험·증권)은 계정 체계가 달라 유동/비유동·매출 개념이 맞지 않는다.

## 감가상각비(D&A) 보충 — XBRL 원문
- `fnlttSinglAcntAll` 본문에는 감가상각비가 23%만 있다. 그래서 보고서마다 XBRL 원문(`fnlttXbrl.xml`, 12,188건)을 받았다.
  - 이름에 Depreciation/Amortisation이 들어간 사실만 뽑아 `raw/da_facts.jsonl`에 저장했다. zip 원본은 저장하지 않았다.
  - 응답: 12,183건 정상, 5건 014(파일 없음)
- `da_facts.parquet`: 뽑은 사실 59만 개. 칸은 태그, 기간, 연결/별도, 차원, 값.
- `da_summary.parquet`: 보고서당 D&A **누계** 하나.
  - 차원 없는 합계 사실 중 연결/별도가 `fs_div`와 맞고, 기간이 가장 긴 당기(누계) 구간의 값을 쓴다.
  - 태그 우선순위:
    1. D&A 합계 태그(DepreciationAndAmortisationExpense 등)
    2. 없으면 감가상각 + 무형자산상각
    3. 유형자산 감가상각 태그를 쓴 경우에만 사용권자산 감가상각을 더한다
- `da_final.parquet`: XBRL 값이 없으면 `fs_tidy`의 현금흐름표 본문 감가상각·상각 행 합으로 메운다(129건 보충). 칸은 `da_final_cum`, `da_final_source`.
  - 두 출처가 다 있는 보고서 2,905건 중 1% 안에서 맞는 것은 67%다. 본문 행이 상각비나 사용권자산을 빠뜨리기도 하고 따로 넣기도 해서다. XBRL 값을 우선한다.
- 보유율(보고서 비율):

| 연도 | 1Q | H1 | 3Q | FY |
|---|---|---|---|---|
| 2023 | 28% | 28% | 28% | 43% |
| 2024 | 43% | 43% | 41% | 62% |
| 2025 | 63% | 64% | 64% | 85% |
| 2026 | 67% | **86%** | 66% | – |

  - 최신 사업보고서 기준 회사 85%(834개사 중 705개사)
  - 검증 구간(2026 반기) 86%, 학습 구간 53%
- 빈 곳이 생기는 이유: 주석까지 XBRL로 태깅하는 의무가 회사 규모별로 단계적으로 적용됐다. 2023~2024년 중소형사 XBRL에는 재무제표 본문만 있고, 그 본문에도 감가상각 행이 없다. 이 칸을 메우려면 사업보고서 HTML 주석(비용의 성격별 분류)을 읽어야 한다.
- 값 예시(연결 누계, 조원):
  - SK하이닉스 2025: 1Q 3.33, H1 6.78, 3Q 10.33, FY 13.89
  - 삼성전자 2025: FY 46.93 (감가상각 43.61 + 무형상각 3.32)
- 분기 3개월 값은 현금흐름과 같은 방식으로 구한다. 이번 누계에서 직전 보고서 누계를 뺀다.

```
python download_dart_da.py fetch   # XBRL 받기 (이어받기)
python download_dart_da.py tidy    # da_facts / da_summary
python download_dart_da.py merge   # da_final
```

## 다시 돌리기
```
python build_universe.py            # 대상 회사
python download_dart_fs.py all      # corpmap → filings → fs → tidy (이어받기, 020이면 멈춤 → 다음 날 재실행)
python verify_dart_fs.py            # 검증 리포트
```
키: `../.env` 의 `OPENDART_API_KEY`.

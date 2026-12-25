# KOSPI 비정형 내부 레시피 draft v0.1 (2026-12-17)

> 이 문서는 **우리 내부용**(값을 어떻게 뽑는지)입니다. 넘기는 표의 스키마는 따로 있습니다.
> - 용주 님: `용주님용 일별 비정형 칸 스키마 v0.1.md`
> - 영환 님: `영환님용 문서별 근거 스키마 v0.1.md`

칸 목록은 `KOSPI 비정형 칸 목록 v0.3.md`. 이 문서는 (1) 요소마다 수집 세부 로직을 적는 형식, (2) 출력 행 형식을 JSON으로 정한다.

## 1. 요소 정의 (`elements/<element_id>.json`, 요소 1개 = 파일 1개)

수집 로직을 요소마다 같은 틀로 적는다. 원천 우선순위, 빈 날 처리, 알려진 원인까지 여기 둔다.

```json
{
  "element_id": "deposit",
  "version": "v1",
  "kind": "pdf_table",               // pdf_table | code_agg | text_judge | calendar
  "meaning": "고객예탁금",
  "unit": "십억원",
  "index": "KOSPI",
  "sources": [
    {
      "source_id": "ibk_start",
      "series_pattern": "Start With IBKS",
      "category": "시장",
      "locator": {"page": 1, "table": "증시자금", "row_label": "고객예탁금", "col": "당일"},
      "asof_rule": "표 머리 기준일",
      "priority": 1
    },
    {
      "source_id": "yuanta_dmv",
      "series_pattern": "YUANTA DAILY MARKET VIEW",
      "category": "시장",
      "locator": {"page": 1, "table": "자금동향", "row_label": "고객예탁금", "col": "당일"},
      "asof_rule": "표 안 날짜 (하반기판 1~3일 늦음)",
      "priority": 2
    }
  ],
  "merge_rule": "asof_date로 정렬, 같은 asof_date는 처음 나온 값(pub_date 가장 이른 것), 동률이면 priority",
  "usable_rule": "asof_date <= D-1 이고 PDF가 D일 09:00 전 → D. 아니면 D+1",
  "checks": [
    {"type": "row_length", "expect": 5},
    {"type": "unit_label", "expect": "십억원"},
    {"type": "range_daily_change_pct", "max": 10},
    {"type": "cross_source", "with": "yuanta_dmv", "tol": 0}
  ],
  "known_gaps": [
    {"source_id": "yuanta_dmv", "what": "빈 날 약 34일", "cause": "모름 (휴간/미등록 구분 불가)", "evidence": "확인"}
  ],
  "llm": null
}
```

글 판단 요소는 `kind: "text_judge"`이고 `llm`을 채운다.

```json
{
  "element_id": "K3_semis",
  "version": "v1",
  "kind": "text_judge",
  "meaning": "반도체 업황(가격·수요·수출) 방향",
  "plus_one_means": "개선",
  "scale": {"-1": "크게 나쁨", "-0.5": "나쁨", "0": "중립", "0.5": "좋음", "1": "크게 좋음", "null": "언급 없음"},
  "intensity": "0~3",
  "sources": [{"whitelist": "kospi_daily_v1"}],
  "llm": {
    "model": "claude-opus-5-5",
    "settings": {"effort": "low"},
    "prompt_version": "k_v1",
    "rubric_version": "rubric_k_v1",
    "n_calls": 3,
    "aggregate": "median",
    "cache_key": "sha256(input_text + model + settings + prompt_version + rubric_version)"
  },
  "rule_label": {"dict_version": "dict_k3_v1"}
}
```

화이트리스트(`whitelists/kospi_daily_v1.json`):

```json
{"id": "kospi_daily_v1", "series": [
  {"broker": "SK증권", "pattern": "WAKE UP! 아침에 슼"},
  {"broker": "IBK투자증권", "pattern": "Start With IBKS"},
  {"broker": "IBK투자증권", "pattern": "ibks morning brief"},
  {"broker": "대신증권", "pattern": "morning meeting brief"},
  {"broker": "유안타증권", "pattern": "YUANTA DAILY MARKET VIEW"}
]}
```

## 1-1. 전체 요소 목록 (element_id)

| element_id | kind | 뜻 | 단위 | 원천(priority 순) | 갱신 | 비고 |
|---|---|---|---|---|---|---|
| deposit | pdf_table | 고객예탁금 | 십억원 | ibk_start, yuanta_dmv | 일 | 두 원천 대조 |
| credit_kospi | pdf_table | 신용융자 잔고 유가 | 십억원 | ibk_start, yuanta_dmv | 일 | |
| credit_kosdaq | pdf_table | 신용융자 잔고 코스닥 | 십억원 | ibk_start, yuanta_dmv | 일 | |
| misu | pdf_table | 미수금 | 십억원 | ibk_start, yuanta_dmv | 일 | |
| prog_arb | pdf_table | 프로그램 차익 순매수 | 십억원 | ibk_start | 일 | 처음 찍힌 값 |
| prog_nonarb | pdf_table | 프로그램 비차익 순매수 | 십억원 | ibk_start | 일 | 처음 찍힌 값 |
| fut_foreign | pdf_table | K200 선물 외국인 순매수 | 계약 | ibk_start, yuanta_dmv(9/4~) | 일 | 항등식 검사 |
| fut_inst | pdf_table | K200 선물 기관 순매수 | 계약 | 같음 | 일 | |
| fut_indiv | pdf_table | K200 선물 개인 순매수 | 계약 | 같음 | 일 | |
| basis | pdf_table | 시장 베이시스 | pt | yuanta_dmv, ibk_start(계산) | 일 | |
| stale_block | pdf_table | 전날 블록 그대로 표시 | 0/1 | ibk_start, yuanta_dmv | 일 | 품질 |
| kospi_per26 | pdf_table | KOSPI 선행 PER2026 | 배 | ibks_daily | 일 | 215건 추출됨, 행 길이 검사 |
| kospi_eps26 | pdf_table | 암묵 EPS2026 (종가÷PER) | pt | ibks_daily | 일 | |
| dram_spot | pdf_table | DRAM 현물가 | 달러 | yuanta_dmv | 일 | 형식 확인 후 v1/v2 |
| nand_spot | pdf_table | NAND 현물가 | 달러 | yuanta_dmv | 일 | 같음 |
| macro_kr_surprise | pdf_table | 한국 경제지표 실제−예상 부호 (지표별 행) | −1/0/+1 | woori_forex, sangsangin_macro | 발표일 | 형식 확인 후 |
| fx_range_low / fx_range_high / fx_range_width | pdf_table | 원/달러 당일 예상 범위 (H05) | 원 | woori_forex | 일 | |
| fx_factor_up / fx_factor_down | text_judge | 환율 상승·하락 요인 문장 분류 | 범주 | woori_forex | 일 | |
| rate_range_3y / 5y / 10y | pdf_table | 주간 국고채 예상 범위·방향 (H14) | % | hanwha_fi_weekly | 주 | 오타 정규화 |
| kospi_band_low / high | pdf_table | 애널리스트 KOSPI 밴드 (H24) | pt | ls_market_beat | 주 | 평가 기준선 겸용 |
| earn_season_vs_cons | pdf_table | 실적 시즌 영업이익 합계 대 컨센서스 (H20) | % | meritz_quant | 시즌 주간 | 재무 E2 정답 후보 |
| dart_cnt_<유형> | code_agg | 공시 유형별 건수 (잠정실적·공급계약·자사주·유증CB·최대주주변경·매출손익·배당) (D01) | 건 | dart_list | 일 | |
| prelim_op_improve_ratio | code_agg | 그날 잠정실적 중 영업이익 YoY 개선 비율 (D03) | 비율 | dart_prelim | 발표일 | |
| prelim_turn_pos / turn_neg | code_agg | 흑자·적자 전환 수 (D03) | 건 | dart_prelim | 발표일 | |
| report_cnt_<분류> / report_cnt_<증권사> | code_agg | 리포트 발간 건수 (H02) | 건 | hk_list | 일 | |
| tp_up / tp_down / tp_net_ratio | code_agg | 목표주가 상향·하향·순개정비율 (H03), 5·20일 누적 | 건·비율 | hk_target_csv | 일 | 데이터 안 직전값 |
| novelty | code_agg | 문서 새로움 (B02, 직전 5일 대비 코사인) | 0~1 | db_embedding | 일 | |
| days_to_<이벤트> | calendar | 금통위·FOMC·CPI·고용·실적 발표까지 거래일 | 일 | 공식 달력, DART 시차 | 일 | |
| K1_rate ~ K5_economy | text_judge | 금리, 연준, 반도체, 원화·외국인, 국내경기 방향 (각각 value·intensity·mentioned) | −1~+1, 0~3 | whitelist kospi_daily_v1 | 일 | |
| K6_timing / K7_driver | text_judge | 핵심 주장 시점, 주된 동인 | 범주 | 같음 | 일 | |
| K8_downside | text_judge | 하방 위험 경고 | 0~3 | 같음 | 일 | |
| K9_recap | text_judge | 전일 시황 요약 여부 | 0/1 | 같음 | 일 | 통제용 |
| disagreement_<K> | code_agg | 같은 날 K 판정 표준편차 | 수 | doc_values | 일 | n_docs<2면 빈칸 |
| uncert_dict / uncert_llm | text_judge | 불확실성 (사전 비율 / LLM 0~3) | 비율, 0~3 | whitelist | 일 | |
| title_tone | text_judge | 기업 리포트 제목 톤 (H22) | −1~+1 | hk_list 제목 | 일 | 변화로 씀 |
| grade_E1 / E2 / E3 | text_judge | 재무 기준표 채점 (데모 정답용) | −1~+1 | 채점 원천(논의 중) | D+5 | 입력 칸 아님 |

## 2. 문서 단위 결과 (`doc_values.jsonl`, 문서 1건 × 요소 1개 = 1행)

```json
{
  "doc_id": "650353",
  "element_id": "K3_semis",
  "element_version": "v1",
  "asof_date": "2026-06-29",
  "pub_date": "2026-06-30",
  "pdf_created": null,
  "source_id": "yuanta_dmv",
  "value": 0.5,
  "intensity": 2,
  "mentioned": 1,
  "calls": [0.5, 0.5, 0.0],
  "split": true,
  "rule_value": 0.5,
  "evidence": "근거 문장 1개 (짧게)",
  "status": "ok",
  "input_hash": "sha256:…",
  "run_id": "2026-12-17T…"
}
```

## 3. 일별 결과 (`daily_unstructured.jsonl`, 날짜 × 요소 = 1행, 용주 님에게 넘김)

```json
{
  "date": "2026-07-01",
  "index": "KOSPI",
  "element_id": "deposit",
  "element_version": "v1",
  "value": 54321.0,
  "asof_date": "2026-06-30",
  "usable_from": "2026-07-01",
  "source_id": "ibk_start",
  "n_docs": 1,
  "dispersion": null,
  "status": "ok",
  "in_llm_training": false
}
```

- `status`: ok / holiday / no_doc / parse_fail / stale / hold
- 글 판단 요소의 일별 `value` = 그날 화이트리스트 문서 값의 평균(언급 없음 제외), `dispersion` = 표준편차(n_docs<2면 null)
- 넓은 표가 필요하면 `date × element_id`로 펼친다.

## 3-1. 용주 님 모델에 맞춘 교정 (2026-12-17, 루트 세션 답 + `예측모델종류.html` 확인)
- 용주 님 모델은 **KRX 거래일 × 칸 넓은 표**를 쓴다 → 긴 표와 함께 pivot 넓은 표 `daily_unstructured_wide.parquet`도 낸다. 열 이름은 소문자 스네이크 `{element_id}`, `{element_id}_n`, `{element_id}_disp`, `{element_id}_ok`(0/1 마스크).
- 날짜 키 `date` = KRX 거래일(KST). **D행 = D일 09:00 전에 발행된 자료** (장 전 예측, 2026-12-17 용주 님과 합의). D일 아침 PDF(D-1 기준 표)는 D행에 들어간다. 정확한 시각은 `usable_ts`로 남겨 다른 규칙에도 맞출 수 있게 한다.
- 빈칸은 채우지 않는다(이어 쓰기·0 채우기 안 함). `_ok`·`status`로 알린다. 용주 님 쪽은 현재 결측 0 전제라 처리 규칙은 용주 님과 맞춘다.
- z점수·차분·변수 선택은 모델 쪽(data_audit, 각 예측 시점 이전 자료)에서 한다 → 우리는 원값과 개수만 넘긴다.
- 영환 님: DB는 PostgreSQL `rag_stock`, "리포트 출처 태그 필수"(12/14) → 문서 단위 표에 `doc_id`, `evidence`, `source_id`, PDF 경로를 둔다.

## 4. 열린 질문
- 감쇠(전날 값 이어 쓰기)를 일별 표에서 할지, 용주 님이 할지
- `evidence`를 리포트 작성(영환)에 그대로 넘길지

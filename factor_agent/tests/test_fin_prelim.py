"""잠정실적 파서(fin/prelim.py) 시험. 원문에서 태그를 지운 글자를 그대로 쓴다."""
from __future__ import annotations

from fin import prelim

HEAD = ("당기실적 2025-10-01 ~ 2025-12-31 전기실적 2025-07-01 ~ 2025-09-30 전년동기실적 2024-10-01 ~ 2024-12-31 "
        "※ 동 정보는 잠정치로서 향후 확정치와는 다를 수 있음. ")
TABLE = ("1. 연결실적내용 단위 : 억원, % 구분 당기실적 전기실적 전기대비 전년동기실적 전년동기대비 "
         "매출액 당해실적 {rev} 56,999 7.7 - 64,512 -4.8 - 누계실적 236,718 - - - 256,196 -7.6 - "
         "영업이익 당해실적 {op} 6,013 -120.3 적자전환 -2,255 45.9 - 누계실적 13,461 - - - 5,754 133.9 - "
         "당기순이익 당해실적 - - - - - - - ")
NOTE = "4. 기타 투자판단과 관련한 중요사항 가. 상기 '1. 연결실적내용'은 K-IFRS 연결 재무제표 기준에 따라 작성된 잠정 실적임"


def test_note_that_mentions_table_title_is_not_taken_as_table():
    """문서 끝 안내문이 표 제목을 인용해도 표를 읽는다 (LG에너지솔루션 20260109800185 서식)."""
    p = prelim.parse_text(HEAD + TABLE.format(rev="61,415", op="-1,220") + NOTE)
    assert p["revenue"] == 61415e8 and p["op"] == -1220e8
    assert p["op_yoy_base"] == -2255e8 and p["ni"] is None


def test_correction_document_reads_the_last_table():
    """정정 문서는 정정 전 표와 정정 후 표가 같이 있다. 뒤의 표를 읽는다."""
    t = HEAD + "정정전 " + TABLE.format(rev="60,000", op="-1,000") + "정정후 " + TABLE.format(rev="61,415", op="-1,220") + NOTE
    p = prelim.parse_text(t)
    assert p["revenue"] == 61415e8 and p["op"] == -1220e8


def test_plain_title_without_consolidated_word_also_marks_table():
    t = HEAD + "정정전 " + TABLE.format(rev="60,000", op="-1,000").replace("1. 연결실적내용", "1. 실적내용") \
        + "정정후 " + TABLE.format(rev="61,415", op="-1,220").replace("1. 연결실적내용", "1. 실적내용")
    assert prelim.parse_text(t)["revenue"] == 61415e8


# ---------------------------------------------------------------- 옛 양식 (2025-09 까지)
OLD_TABLE = ("※ 동 정보는 잠정치로서 향후 확정치와는 다를 수 있음. 1. 연결실적내용 단위 : 백만원, % "
             "구분 당기실적 전기실적 전기대비증감율(%) 전년동기실적 전년동기대비증감율(%) ({lab}) (2023년 4분기) (2023년 1분기) "
             "매출액 당해실적 {rev} 270,844 -1.02 371,213 -27.78 누계실적 268,095 1,302,679 - 371,213 -27.78 "
             "영업이익 당해실적 {op} -5,630 흑자전환 16,674 -25.06 누계실적 12,495 48,937 - 16,674 -25.06 "
             "당기순이익 당해실적 - - - - - 누계실적 - - - - - ")


def test_old_form_reads_five_column_rows_and_period_label():
    """기간 줄이 없는 옛 양식: 머리글 표기로 분기를 정하고, 넷째 칸을 전년동기 값으로 읽는다 (한솔테크닉스 20240430800875 서식)."""
    p = prelim.parse_text(OLD_TABLE.format(lab="2024년 1분기", rev="268,095", op="12,495"), "20240430")
    assert (p["period_start"], p["period_end"], p["period_basis"]) == ("2024-01-01", "2024-03-31", "label")
    assert p["revenue"] == 268095e6 and p["revenue_yoy_base"] == 371213e6
    assert p["op"] == 12495e6 and p["op_yoy_base"] == 16674e6 and p["ni"] is None


def test_old_form_period_label_variants():
    for lab in ("'24.1Q", "2024.1Q", "24년1분기", "1Q24", "Q1.'24", "2024.1.1~ 2024.3.31", "2024.01~03"):
        assert prelim._label_period(lab) == ("2024-01-01", "2024-03-31"), lab
    assert prelim._label_period("2024년1월") == ("2024-01-01", "2024-01-31")   # 월간 실적
    assert prelim._label_period("2023년") == ("2023-01-01", "2023-12-31")      # 연간
    assert prelim._label_period("-") is None


def test_old_form_blank_label_falls_back_to_quarter_before_filing():
    p = prelim.parse_text(OLD_TABLE.format(lab=" ", rev="268,095", op="12,495"), "20240430")
    assert (p["period_start"], p["period_end"], p["period_basis"]) == ("2024-01-01", "2024-03-31", "filed")


def test_old_form_label_that_disagrees_with_filing_date_is_not_trusted():
    """표기가 접수일보다 뒤이거나 150일 넘게 앞이면 오타로 보고 접수일 직전 분기를 쓴다."""
    p = prelim.parse_text(OLD_TABLE.format(lab="2025년 1분기", rev="268,095", op="12,495"), "20240430")
    assert p["period_basis"] == "filed" and p["period_end"] == "2024-03-31"


def test_old_form_correction_document_reads_the_last_table():
    t = "정정전 " + OLD_TABLE.format(lab="2024년 1분기", rev="260,000", op="10,000") \
        + "정정후 " + OLD_TABLE.format(lab="2024년 1분기", rev="268,095", op="12,495")
    p = prelim.parse_text(t, "20240430")
    assert p["revenue"] == 268095e6 and p["op"] == 12495e6


def test_old_form_without_filing_date_and_label_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        prelim.parse_text(OLD_TABLE.format(lab="-", rev="268,095", op="12,495"))

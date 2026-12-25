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

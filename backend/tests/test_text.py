"""문서 텍스트 처리 테스트: 형태소 뽑기와 조각 나누기."""
from app.rag.text import chunk_text, search_tokens


def test_search_tokens_drops_particles() -> None:
    toks = search_tokens("외국인이 HBM을 순매수했다").split()
    assert "외국인" in toks and "hbm" in toks and "이" not in toks and "을" not in toks


def test_chunk_text_respects_max_and_drops_boilerplate() -> None:
    body = "\n".join(["코스피가 외국인 매수에 힘입어 상승했다."] * 60)
    text = body + "\nCompliance Notice 본 조사분석자료는 당사의 저작물이며"
    chunks = chunk_text(text, max_chars=800)
    assert chunks and all(len(c) <= 800 for c in chunks)
    assert not any("Compliance" in c for c in chunks)


def test_chunk_text_drops_number_tables() -> None:
    assert chunk_text("1,234 5,678 -1.2 3.4 " * 20) == []

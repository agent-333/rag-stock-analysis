"""문서 적재 대상 고르기(find_pdfs)와 1~6월 CSV 목록 읽기를 확인합니다."""
import unicodedata

from app.ingest import documents


def test_find_pdfs_filters_by_date_and_category(tmp_path, monkeypatch):
    # 실제 1~6월 폴더처럼 이름을 자모 분리형(NFD)으로 만들어 glob 이 놓치지 않는지도 봄
    base = tmp_path / unicodedata.normalize("NFD", "한경컨센서스 리포트 (2026.01.01~2026.06.08)")
    for rel in ("시장/2026-04/2026-04-30_A증권_구형_1.pdf",
                "시장/2026-05/2026-05-02_A증권_신형_2.pdf",
                "산업/2026-05/2026-05-03_B증권_산업_3.pdf"):
        (base / rel).parent.mkdir(parents=True, exist_ok=True)
        (base / rel).write_bytes(b"")
    (base / "목록_2026-01-01_2026-06-08.csv").write_text(
        "작성일,분류,증권사,제목,리포트번호\n2026-05-02,시장,A증권,신형: 원래 제목,2\n", encoding="utf-8-sig")
    monkeypatch.setattr(documents, "DATA_DIR", tmp_path)

    found = documents.find_pdfs("2026.01.01", since="2026-05-01", only="시장")
    assert [(p.name, c) for p, c in found] == [("2026-05-02_A증권_신형_2.pdf", "시장")]

    row = documents.document_row(found[0][0], "시장", documents.load_meta())
    assert row["title"] == "신형: 원래 제목" and row["published_at"] == "2026-05-02"

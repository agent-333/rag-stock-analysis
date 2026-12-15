"""문서·질문 텍스트 다루기: 키워드 검색용 형태소 뽑기, 조각 나누기."""
import re
from functools import lru_cache

from kiwipiepy import Kiwi

# 검색에 쓸 품사: 명사(N*), 영문(SL), 한자(SH), 숫자(SN), 어근(XR), 동사·형용사 어간(VV, VA)
_KEEP = ("NN", "NR", "NP", "SL", "SH", "SN", "XR", "VV", "VA")
# 증권사 리포트 끝에 붙는 법적 고지문 (검색에 방해만 됨)
_BOILERPLATE = ("Compliance Notice", "본 조사분석자료는", "본 자료는 투자자", "투자판단의 참고")


@lru_cache(maxsize=1)
def _kiwi() -> Kiwi:
    return Kiwi()


def search_tokens(text: str) -> str:
    """키워드 검색용으로 '외국인이 순매수했다' → '외국인 순 매수 하' 처럼 형태소만 띄어 씁니다.
    문서를 넣을 때와 질문할 때 같은 함수를 써야 서로 맞습니다."""
    return " ".join(t.form for t in _kiwi().tokenize(text) if t.tag.startswith(_KEEP)).lower()


def nouns(text: str) -> set[str]:
    """두 글자 이상 일반·고유명사 (글끼리 겹치는 단어 보기용)."""
    return {t.form for t in _kiwi().tokenize(text) if t.tag in ("NNG", "NNP") and len(t.form) >= 2}


def chunk_text(text: str, max_chars: int = 800, min_chars: int = 200) -> list[str]:
    """줄 단위로 이어 붙여 max_chars 이하 조각을 만듭니다. 고지문 줄과 숫자표 위주 조각은 버립니다."""
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.splitlines()]
    chunks, buf = [], ""
    for ln in (x for x in lines if x and not any(b in x for b in _BOILERPLATE)):
        if buf and len(buf) + len(ln) + 1 > max_chars:
            chunks.append(buf)
            buf = ""
        buf = f"{buf} {ln}".strip() if buf else ln[:max_chars]
    if buf:
        if chunks and len(buf) < min_chars:
            chunks[-1] = f"{chunks[-1]} {buf}"
        else:
            chunks.append(buf)
    return [c for c in chunks if _useful(c)]


def _useful(chunk: str) -> bool:
    """한글이 15% 이상인 조각만 남깁니다 (숫자표 위주 조각 제외)."""
    hangul = len(re.findall(r"[가-힣]", chunk))
    return hangul / max(len(chunk), 1) >= 0.15

"""BGE-M3 로 글을 1024차원 벡터로 바꿉니다 (내 컴퓨터에서 실행, API 키 불필요)."""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

MODEL = "BAAI/bge-m3"


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    m = SentenceTransformer(MODEL)
    m.max_seq_length = 512  # 조각이 800자 이하라 충분. 짧을수록 빠름
    return m


def vectors(texts: list[str], batch_size: int = 32):
    """글 목록을 길이 1로 맞춘 벡터(numpy 배열)로 바꿉니다. 두 벡터의 곱 = 코사인 유사도."""
    return _model().encode(texts, batch_size=batch_size, normalize_embeddings=True)


def embed(texts: list[str], batch_size: int = 32) -> list[str]:
    """글 목록을 벡터로 바꿔 DB 에 바로 넣을 수 있는 '[0.1,0.2,...]' 문자열로 돌려줍니다."""
    return ["[" + ",".join(f"{x:.4f}" for x in v) + "]" for v in vectors(texts, batch_size)]

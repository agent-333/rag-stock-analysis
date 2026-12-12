"""backend/.env 에서 설정값을 읽어 오는 곳. 다른 코드는 여기서만 가져다 씁니다."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

DATABASE_URL: str = os.getenv("DATABASE_URL", "")
DATA_DIR: Path = Path(os.getenv("DATA_DIR", "")).expanduser()
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")


def require(name: str, value: object) -> None:
    """값이 비어 있으면 무엇을 채워야 하는지 알려 주고 멈춥니다 (값은 출력하지 않음)."""
    if not value or str(value) == ".":
        raise SystemExit(f"backend/.env 의 {name} 가 비어 있습니다. backend/.env.example 을 참고해 채워 주세요.")

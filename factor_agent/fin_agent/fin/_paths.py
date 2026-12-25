"""자료 위치를 한곳에서 정합니다.

네 묶음(pipeline, pipeline_nasdaq, pipeline_fin, fin)에 같은 파일이 들어 있습니다. 고칠 때는 네 곳을 똑같이 고칩니다.
값은 환경변수 또는 factor_agent/.env 에서 읽습니다. 비워 두면 factor_agent/data/ 아래 기본 위치를 씁니다.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

# pyproject.toml 이 있는 폴더 = factor_agent
FACTOR_AGENT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())


def load_env() -> None:
    """factor_agent/.env 의 '이름=값' 줄을 환경변수로 올립니다. 이미 있는 환경변수는 덮어쓰지 않습니다."""
    env_file = FACTOR_AGENT_ROOT / ".env"
    if not env_file.is_file():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def _dir(names: tuple[str, ...], default: Path) -> Path:
    """환경변수 이름들을 앞에서부터 찾아 처음 나온 값을 폴더로 씁니다. 없으면 기본 위치."""
    for name in names:
        if os.environ.get(name):
            return Path(os.environ[name]).expanduser()
    return default


load_env()

# 공유 드라이브 폴더 (한경 리포트 PDF, OpenDART 공시, KRX 자료). backend 의 DATA_DIR 과 같은 곳
DRIVE_DIR = _dir(("DATA_DIR", "FACTOR_DRIVE_ROOT"), FACTOR_AGENT_ROOT / "data" / "drive")
# 미국 원자료를 푼 폴더 (yfinance/, fred/, sec_edgar/, finnhub/, tavily/, universe/ 가 들어 있는 곳)
US_DATA_DIR = _dir(("US_DATA_DIR",), FACTOR_AGENT_ROOT / "data" / "us")
# 작업용 폴더 (dart_fs 재무제표 정리본, fin_cache, kr_2024_2025, cache_slice)
WORK_DIR = _dir(("FACTOR_DATA_DIR",), FACTOR_AGENT_ROOT / "data" / "work")
# 미국 추가분(7월~12/9) 파일을 모아 둔 폴더
US_ADDON_DIR = _dir(("US_ADDON_DIR",), WORK_DIR / "cache_us_addon")
# 결과물이 쌓이는 폴더
OUTPUTS_DIR = _dir(("FACTOR_OUTPUTS_DIR",), FACTOR_AGENT_ROOT / "outputs")
# Claude Code 실행 파일 (구독 요금제로 채점할 때)
CLAUDE_BIN = os.environ.get("CLAUDE_BIN") or shutil.which("claude") or "claude"

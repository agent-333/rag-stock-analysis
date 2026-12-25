"""fin_theme(off 모드) 만들기: 입력 칸 계산 → 규칙 라벨 → JSON.

사용: python -m fin.build 2026-07-01 2026-09-30 outputs/fin_v1/fin_theme_kr_2026-07_09_off.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from fin._paths import DRIVE_DIR
from fin.inputs import Calendar, Paths, _rp, compute
from fin.rules_label import label_row, load_rubric

RUBRIC = (Path(__file__).resolve().parent / "rules" / "rubric_fin_v1.yaml")
DRIVE_KRX_VAL = (DRIVE_DIR / "KRX Data(2016.01.01~2026.11.30)/KRX_WEB_STATS (1)/2026_h2/index_valuation_daily_kospi_2026h2.json")


def sessions_between(paths: Paths, start: str, end: str) -> list[str]:
    days = _rp(paths.cache / "kospi_total.parquet")["d"].tolist()
    a, b = start.replace("-", ""), end.replace("-", "")
    return [d for d in Calendar(days).days if a <= d <= b]


def fin_theme_row(r: dict, rb: dict, mode: str = "off") -> dict:
    """입력 칸 한 줄(테마 × 요소)을 fin_theme 행으로 만든다. LLM 판정 칸은 빈칸으로 둔다."""
    return {
        "session_date": r["session_date"], "index_target": r["index_target"], "theme_id": r["theme_id"],
        "element": r["element"], "inputs": r["inputs"],
        "label": None, "score": None,          # LLM 판정 칸(off 모드에서는 빈칸)
        **label_row(r, rb),                     # label_rule, score_rule, rule_reason
        "n_runs_agree": None, "evidence_ids": r["evidence_ids"],
        "available_session": r["session_date"], "pre_cutoff": None,
        "status": r["status"], "hold_reason": r.get("hold_reason"),
        "schema_version": r["schema_version"], "map_version": r["map_version"],
        "rubric_version": rb["rubric_version"], "prompt_version": None, "model": None, "mode": mode,
    }


def build_fin_theme(start: str, end: str, paths: Paths | None = None, rubric_path: Path = RUBRIC,
                    mode: str = "off") -> tuple[list[dict], dict]:
    paths = paths or Paths()   # KOSPI 지수 PER·PBR은 캐시(kospi_valuation.parquet)에서 읽는다
    rb = load_rubric(rubric_path)
    rows, meta = compute(paths, sessions_between(paths, start, end), rb)
    out = [fin_theme_row(r, rb, mode) for r in rows]
    return out, meta


def write(rows: list[dict], path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"mode": "off", "n_rows": len(rows), **(extra or {}), "rows": rows}
    path.write_text(json.dumps(doc, ensure_ascii=False, default=str, indent=1), encoding="utf-8")


if __name__ == "__main__":
    start, end, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    rows, meta = build_fin_theme(start, end)
    write(rows, out, {"q4_quarantine": meta["q4_quarantine"]})
    print(len(rows), "rows →", out)

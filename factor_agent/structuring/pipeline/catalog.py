"""Unified H1 + H2 Hankyung report catalog normalizer (2026-01-01 ~ 2026-12-09).

Maps H1 CSV columns:
  ['작성일','분류','증권사','제목','리포트번호','저장한 파일 이름','세부분류','저장 폴더']
onto the canonical H2 schema so 230-day full-year runs work seamlessly.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import DEFAULT_KR_EXTRA_DIR, H01_EXCLUDED_DOC_IDS, H1_DRIVE_SUBDIR, H2_DRIVE_SUBDIR


def _normalize_h1(h1_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(h1_csv)
    out = pd.DataFrame()
    out["report_idx"] = df["리포트번호"].astype(str).str.strip()
    out["작성일"] = df["작성일"].astype(str).str.strip()
    out["대분류"] = df["분류"].astype(str).str.strip()
    out["분류"] = df["세부분류"].fillna(df["분류"]).astype(str).str.strip()
    out["제목"] = df["제목"].fillna("").astype(str).str.strip()
    out["증권사"] = df["증권사"].fillna("").astype(str).str.strip()
    out["원본파일명"] = None  # H1 CSV has no original filename timestamp
    # Reconstruct Drive relative path under H1_DRIVE_SUBDIR
    folder = df["저장 폴더"].fillna("").astype(str).str.strip().str.strip("/\\")
    fname = df["저장한 파일 이름"].fillna("").astype(str).str.strip()
    out["PDF_드라이브경로"] = [
        f"{H1_DRIVE_SUBDIR}/{fld}/{fn}".replace("\\", "/") if fld else f"{H1_DRIVE_SUBDIR}/{fn}"
        for fld, fn in zip(folder, fname)
    ]
    out["종목명"] = None
    out["종목코드"] = None
    out["목표주가"] = None
    out["half"] = "H1"
    return out


def _normalize_h2(h2_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(h2_csv)
    out = pd.DataFrame()
    out["report_idx"] = df["report_idx"].astype(str).str.strip()
    out["작성일"] = df["작성일"].astype(str).str.strip()
    out["대분류"] = df["대분류"].astype(str).str.strip()
    out["분류"] = df["분류"].fillna(df["대분류"]).astype(str).str.strip()
    out["제목"] = df["제목"].fillna("").astype(str).str.strip()
    out["증권사"] = df["증권사"].fillna("").astype(str).str.strip()
    out["원본파일명"] = df["원본파일명"]
    rel = df["PDF_드라이브경로"].fillna("").astype(str).str.strip()
    out["PDF_드라이브경로"] = [
        f"{H2_DRIVE_SUBDIR}/{r}" if (r and not r.startswith("한경컨센서스")) else r
        for r in rel
    ]
    out["종목명"] = df.get("종목명")
    out["종목코드"] = df.get("종목코드")
    out["목표주가"] = df.get("목표주가")
    out["half"] = "H2"
    return out


def load_unified_hankyung_catalog(
    cache_dir: Path | None = None,
    drive_root: Path | None = None,
    extra_csvs: list[Path] | None = None,
) -> pd.DataFrame:
    """Load and merge 2024-2025 (if present) + H1 + H2 Hankyung catalogs, deduplicated and H01-filtered."""
    frames: list[pd.DataFrame] = []

    # Locate 2024-2025 historical CSVs (canonical H2 schema)
    hist_cands: list[Path] = list(extra_csvs or [])
    default_hist = DEFAULT_KR_EXTRA_DIR / "hankyung" / "hk_list_2024_2025.csv"
    if default_hist not in hist_cands:
        hist_cands.append(default_hist)
    if cache_dir:
        hist_cands.append(cache_dir / "meta" / "hk_list_2024_2025.csv")
    seen_hist: set[Path] = set()
    for p in hist_cands:
        if p.exists() and p not in seen_hist:
            seen_hist.add(p)
            df_h = _normalize_h2(p)
            df_h["half"] = "2024_2025"
            frames.append(df_h)

    # Locate H1 CSV
    h1_cands: list[Path] = []
    if cache_dir:
        h1_cands.append(cache_dir / "meta" / "hk_list_h1.csv")
    if drive_root and str(drive_root) not in ("", "."):
        h1_dir = drive_root / H1_DRIVE_SUBDIR
        if h1_dir.exists():
            h1_cands.extend(sorted(h1_dir.glob("*목록*.csv")))
            h1_cands.extend(sorted(h1_dir.glob("*.csv")))
    for p in h1_cands:
        if p.exists():
            frames.append(_normalize_h1(p))
            break

    # Locate H2 CSV
    h2_cands: list[Path] = []
    if cache_dir:
        h2_cands.append(cache_dir / "meta" / "hk_list_h2.csv")
    if drive_root and str(drive_root) not in ("", "."):
        h2_cands.append(
            drive_root / H2_DRIVE_SUBDIR / "1_숫자데이터 (CSV, JSON)" / "리포트목록_전체_4894건.csv"
        )
    for p in h2_cands:
        if p.exists():
            frames.append(_normalize_h2(p))
            break

    if not frames:
        raise FileNotFoundError("Neither H1 nor H2 Hankyung catalog CSV found.")

    merged = pd.concat(frames, ignore_index=True)
    merged = merged[~merged["report_idx"].isin(H01_EXCLUDED_DOC_IDS)]
    merged = merged.drop_duplicates(subset=["report_idx"], keep="first")
    return merged.sort_values(["작성일", "report_idx"]).reset_index(drop=True)

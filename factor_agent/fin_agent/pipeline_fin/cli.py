"""KOSPI 3년치 재무 피처 파이프라인 CLI 엔트리포인트.

사용:
  python -m pipeline_fin.cli --start 2023-07-03 --end 2026-12-01
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import pandas as pd

from pipeline_fin.aggregate_daily import compute_daily_features, save_daily_outputs, save_evidence_jsonl
from pipeline_fin.config import DEFAULT_OUTPUT_DIR, FinConfig, save_schema
from pipeline_fin.extract_facts import KrxCalendar, extract_quarterly_snapshots
from pipeline_fin.qa_report_fin import generate_qa_report


def verify_zero_lookahead(
    snapshots: pd.DataFrame,
    df_raw: pd.DataFrame,
    cal: KrxCalendar,
    n_samples: int = 10,
    seed: int = 42,
) -> bool:
    """무작위 n개 날짜에서 그날까지의 공시만으로 재계산한 값이 전체 계산과 완벽히 일치하는지 검증."""
    rng = random.Random(seed)
    dates = df_raw["date"].tolist()
    if not dates:
        return False
    picks = rng.sample(dates, min(n_samples, len(dates)))
    for d in picks:
        d_ymd = d.replace("-", "")
        trunc_snaps = snapshots[snapshots["available_session"] <= d_ymd].copy()
        _, trunc_raw = compute_daily_features(trunc_snaps, cal, d, d)
        full_row = df_raw[df_raw["date"] == d].iloc[0]
        trunc_row = trunc_raw.iloc[0]
        for col in df_raw.columns:
            a, b = full_row[col], trunc_row[col]
            if pd.isna(a) and pd.isna(b):
                continue
            if a != b:
                return False
    return True


def run_pipeline(cfg: FinConfig) -> dict:
    # 2026-12-01 세션 포함 (kospi_valuation은 20261130 종가까지 -> 다음 세션 20261201)
    cal = KrxCalendar.from_valuation_parquet(cfg.krx_val_path, extra_days=["20261201"])
    snapshots, q4_quarantine = extract_quarterly_snapshots(cfg.fs_tidy_path, cfg.da_final_path, cal)
    df_head, df_raw = compute_daily_features(snapshots, cal, cfg.start_date, cfg.end_date)
    leak_ok = verify_zero_lookahead(snapshots, df_raw, cal, n_samples=15)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    save_schema(cfg.output_dir / "schema_kospi_fin_v1.json")
    save_daily_outputs(df_head, df_raw, cfg.output_dir)
    n_ev = save_evidence_jsonl(snapshots, cfg.output_dir / "fin_evidence.jsonl")
    (cfg.output_dir / "q4_quarantine.json").write_text(
        json.dumps(q4_quarantine, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    generate_qa_report(
        df_head=df_head,
        df_raw=df_raw,
        snapshots=snapshots,
        q4_quarantine=q4_quarantine,
        leak_check_passed=leak_ok,
        out_path=cfg.output_dir / "qa_report_fin.html",
    )

    summary = {
        "date_min": df_raw["date"].iloc[0],
        "date_max": df_raw["date"].iloc[-1],
        "n_days": len(df_raw),
        "ok_days": int((df_raw["fin_ok"] == 1).sum()),
        "n_corps": int(snapshots["corp_code"].nunique()),
        "n_snapshots": len(snapshots),
        "n_evidence": n_ev,
        "q4_quarantine_n": len(q4_quarantine),
        "zero_lookahead_verified": leak_ok,
        "output_dir": str(cfg.output_dir),
    }
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="KOSPI 3-year Point-in-Time Financial Feature Pipeline")
    p.add_argument("--start", default="2023-07-03")
    p.add_argument("--end", default="2026-12-01")
    p.add_argument("--out", default=str(DEFAULT_OUTPUT_DIR))
    args = p.parse_args()

    cfg = FinConfig(start_date=args.start, end_date=args.end, output_dir=Path(args.out))
    summary = run_pipeline(cfg)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

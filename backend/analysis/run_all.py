"""2차 가공과 관계 분석 전체를 한 번에 다시 실행합니다.

실행: python backend/analysis/run_all.py
순서: 단계 2 정제 패널 -> 단계 3 변수·레이블 -> 단계 4 관계 분석 -> 그림·보고서 -> 웹 페이지
"""
from __future__ import annotations

import json
import time

import numpy as np

import config as cfg
import features
import page
import panel
import relations
import report


def main() -> None:
    np.random.seed(cfg.SEED)
    t0 = time.time()
    p = panel.run()
    print(f"[단계 2] 거래일 {p['n_days']:,}일, 지수 {p['index_names']}개, 종목 {p['stock_codes']:,}개 ({time.time() - t0:.0f}초)")
    f = features.run()
    print(f"[단계 3] 변수 파일 5개와 레이블 저장, 생략 {len(f['skipped'])}건 ({time.time() - t0:.0f}초)")
    s = relations.run()
    s["panel"], s["features"] = p, f
    (cfg.OUT_DIR / "analysis_summary.json").write_text(
        json.dumps(s, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"[단계 4] 전체 연결성 {s['F']['total']:.1f}%, 유의한 그랜저 {s['E']['n_significant']}쌍 ({time.time() - t0:.0f}초)")
    figs = report.run()
    print(f"[보고서] 그림 {len(figs)}개, {cfg.REPORT_DIR / 'summary.md'}")
    print(f"[페이지] {page.run()}")
    print(f"끝 ({time.time() - t0:.0f}초)")


if __name__ == "__main__":
    main()

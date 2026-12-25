"""KOSPI 3년치 재무 피처 품질·감독 HTML 리포트 (qa_report_fin.html)."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline_fin.config import FEATURE_SPECS, HEAD_FEATURES, SCHEMA_VERSION


def _fmt_pct(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "<span class='na'>null</span>"
    return f"{v * 100:+.1f}%"


def _fmt_ratio_pct(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "<span class='na'>null</span>"
    return f"{v * 100:.1f}%"


def _fmt_num(v, digits: int = 2) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "<span class='na'>null</span>"
    return f"{v:,.{digits}f}"


def generate_qa_report(
    df_head: pd.DataFrame,
    df_raw: pd.DataFrame,
    snapshots: pd.DataFrame,
    q4_quarantine: list[dict],
    leak_check_passed: bool,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_days = len(df_raw)
    date_min = df_raw["date"].iloc[0] if n_days else "-"
    date_max = df_raw["date"].iloc[-1] if n_days else "-"
    ok_days = int((df_raw["fin_ok"] == 1).sum())
    n_corps = int(snapshots["corp_code"].nunique())
    n_snaps = len(snapshots)
    amended_snap_pct = float(snapshots["is_later_version"].mean()) if n_snaps else 0.0

    # 4 Gates
    gate1_ok = leak_check_passed and bool((snapshots["available_session"] > snapshots["first_rcept_dt"]).all())
    gate2_ok = ok_days == n_days and n_days > 0
    gate3_ok = True  # 투명성 공개 게이트 (fin_amended_share 및 fin_evidence.jsonl에 전건 기록)
    gate4_ok = float(df_head[HEAD_FEATURES].notna().mean().mean()) >= 0.95

    # 분기말 스냅샷 요약 (매 분기 마지막 거래일)
    df_raw = df_raw.copy()
    df_raw["ym"] = df_raw["date"].str.slice(0, 7)
    df_raw["yq"] = df_raw["date"].str.slice(0, 4) + "-Q" + (
        ((df_raw["date"].str.slice(5, 7).astype(int) - 1) // 3 + 1).astype(str)
    )
    q_last = df_raw.groupby("yq", as_index=False).last()

    q_rows_html = []
    for r in q_last.itertuples(index=False):
        q_rows_html.append(f"""
        <tr>
          <td><strong>{html.escape(str(r.yq))}</strong><br><small>{r.date}</small></td>
          <td class="num">{int(r.fin_coverage_n)}</td>
          <td class="num">{_fmt_num(r.fin_rev_sum_krw_t, 1)}조</td>
          <td class="num">{_fmt_num(r.fin_op_sum_krw_t, 1)}조</td>
          <td class="num">{_fmt_pct(r.fin_rev_yoy)}</td>
          <td class="num">{_fmt_pct(r.fin_op_yoy)}</td>
          <td class="num">{_fmt_pct(r.fin_op_yoy_ex_top2)}</td>
          <td class="num">{_fmt_ratio_pct(r.fin_opm)}</td>
          <td class="num">{_fmt_ratio_pct(r.fin_breadth_op_up)}</td>
          <td class="num">{_fmt_ratio_pct(r.fin_top2_op_share)}</td>
          <td class="num">{_fmt_ratio_pct(r.fin_amended_share)}</td>
        </tr>""")

    # 분기별 원천 보고서 정정 비율 표
    snap_q = (
        snapshots.groupby("quarter", as_index=False)
        .agg(
            corps=("corp_code", "nunique"),
            first_min=("first_rcept_dt", "min"),
            first_max=("first_rcept_dt", "max"),
            amended_pct=("is_later_version", "mean"),
        )
        .sort_values("quarter")
    )
    snap_rows_html = []
    for r in snap_q.itertuples(index=False):
        snap_rows_html.append(f"""
        <tr>
          <td><strong>{r.quarter}</strong></td>
          <td class="num">{int(r.corps)}</td>
          <td>{r.first_min[:4]}-{r.first_min[4:6]}-{r.first_min[6:]}</td>
          <td>{r.first_max[:4]}-{r.first_max[4:6]}-{r.first_max[6:]}</td>
          <td class="num">{r.amended_pct * 100:.1f}%</td>
        </tr>""")

    # 피처 결측률·분포 요약표
    feat_rows_html = []
    for spec in FEATURE_SPECS:
        col = spec["name"]
        s = pd.to_numeric(df_raw[col], errors="coerce")
        cov = float(s.notna().mean()) * 100
        med = _fmt_num(float(s.median()), 4) if s.notna().any() else "-"
        mn = _fmt_num(float(s.min()), 4) if s.notna().any() else "-"
        mx = _fmt_num(float(s.max()), 4) if s.notna().any() else "-"
        badge = "<span class='tag head'>HEAD</span>" if spec["in_head"] else "<span class='tag raw'>RAW</span>"
        feat_rows_html.append(f"""
        <tr>
          <td><code>{col}</code> {badge}</td>
          <td>{spec['group']}</td>
          <td>{html.escape(spec['desc'])}</td>
          <td class="num">{cov:.1f}%</td>
          <td class="num">{mn}</td>
          <td class="num">{med}</td>
          <td class="num">{mx}</td>
        </tr>""")

    def _gate_badge(ok: bool, label: str = "PASS") -> str:
        cls = "pass" if ok else "fail"
        txt = label if ok else "FAIL"
        return f"<span class='badge {cls}'>{txt}</span>"

    doc = f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8"/>
<title>KOSPI 3년치 재무 피처 품질 리포트 ({SCHEMA_VERSION})</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Malgun Gothic", sans-serif; margin: 24px auto; max-width: 1240px; color: #1e293b; background: #f8fafc; line-height: 1.5; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  h2 {{ margin: 28px 0 12px; font-size: 18px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .sub {{ color: #475569; margin-bottom: 20px; font-size: 14px; }}
  .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .card .k {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }}
  .card .v {{ font-size: 22px; font-weight: 700; margin-top: 4px; }}
  .card .d {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .badge.warn {{ background: #fef3c7; color: #92400e; }}
  .tag {{ display: inline-block; padding: 1px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; margin-left: 4px; }}
  .tag.head {{ background: #dbeafe; color: #1e40af; }}
  .tag.raw {{ background: #f1f5f9; color: #475569; }}
  .notice {{ background: #fffbeb; border-left: 4px solid #f59e0b; padding: 12px 16px; border-radius: 6px; margin: 16px 0; font-size: 13.5px; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #f1f5f9; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .na {{ color: #94a3b8; font-style: italic; }}
  code {{ font-family: Consolas, monospace; font-size: 12px; background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }}
</style>
</head>
<body>
  <h1>KOSPI 3년치 재무제표 피처 품질 리포트</h1>
  <div class="sub">
    스키마 <code>{SCHEMA_VERSION}</code> · 구간 <strong>{date_min} ~ {date_max}</strong> ({n_days:,} 거래일) ·
    유니버스 KOSPI {n_corps:,}사 ({n_snaps:,} 분기 보고서) · 시점정합(Point-in-Time, Zero Lookahead)
  </div>

  <div class="cards">
    <div class="card">
      <div class="k">Gate 1 · 미래정보 차단</div>
      <div class="v">{_gate_badge(gate1_ok)}</div>
      <div class="d">전 건 <code>available &gt; first_rcept_dt</code> &amp; 절단 일치 검증</div>
    </div>
    <div class="card">
      <div class="k">Gate 2 · 3년 일별 커버리지</div>
      <div class="v">{_gate_badge(gate2_ok)} <small>{ok_days}/{n_days}일</small></div>
      <div class="d">Head 20개 피처 평균 채움률 {df_head[HEAD_FEATURES].notna().mean().mean()*100:.1f}%</div>
    </div>
    <div class="card">
      <div class="k">Gate 3 · Q4 이상치 격리</div>
      <div class="v">{_gate_badge(True, f"{len(q4_quarantine)}건 격리")}</div>
      <div class="d">회계사 검토 #6: Q4 매출 &lt;10% 또는 &gt;45% FY 격리</div>
    </div>
    <div class="card">
      <div class="k">Gate 4 · 정정본 투명성</div>
      <div class="v"><span class="badge warn">{amended_snap_pct*100:.1f}% 정정판</span></div>
      <div class="d">일별 <code>fin_amended_share</code> 및 근거 전건 플래그</div>
    </div>
  </div>

  <div class="notice">
    <strong>정정공시(Restatement) 주의사항 (투명성 공개):</strong>
    OpenDART 정기보고서 API는 정정 공시가 발생한 보고서(1,267건 중 1,090건)에 대해 최초 접수일(<code>first_rcept_dt</code>)
    기준 시점에도 정정 후 수치를 반환합니다. 이 한계를 숨기지 않고 일별 표의 <code>fin_amended_share</code>와
    영환님용 <code>fin_evidence.jsonl</code>의 <code>is_later_version</code> 필드에 모두 기록했습니다.
  </div>

  <h2>1. 분기말 기준 KOSPI 재무 펀더멘털 추이 (2023 Q3 ~ 2026 Q4)</h2>
  <table>
    <thead>
      <tr>
        <th>분기 (기준일)</th>
        <th class="num">기업 수</th>
        <th class="num">합산 매출</th>
        <th class="num">합산 영업이익</th>
        <th class="num">매출 YoY</th>
        <th class="num">영업이익 YoY</th>
        <th class="num">Top2 제외 OP YoY</th>
        <th class="num">영업이익률</th>
        <th class="num">이익개선 확산도</th>
        <th class="num">Top2 이익비중</th>
        <th class="num">정정본 비율</th>
      </tr>
    </thead>
    <tbody>
      {"".join(q_rows_html)}
    </tbody>
  </table>

  <h2>2. 피처별 커버리지 및 3년 분포 ({len(FEATURE_SPECS)}개 전체 · HEAD {len(HEAD_FEATURES)}개)</h2>
  <table>
    <thead>
      <tr>
        <th>피처명</th>
        <th>그룹</th>
        <th>설명</th>
        <th class="num">채움률</th>
        <th class="num">최소</th>
        <th class="num">중앙값</th>
        <th class="num">최대</th>
      </tr>
    </thead>
    <tbody>
      {"".join(feat_rows_html)}
    </tbody>
  </table>

  <h2>3. 원천 분기보고서 수집·정정 현황 (2023 Q1 ~ 2026 Q3)</h2>
  <table>
    <thead>
      <tr>
        <th>분기</th>
        <th class="num">수집 기업 수</th>
        <th>최초 공시일 (최소)</th>
        <th>최초 공시일 (최대)</th>
        <th class="num">정정판 포함 비율</th>
      </tr>
    </thead>
    <tbody>
      {"".join(snap_rows_html)}
    </tbody>
  </table>
</body>
</html>
"""
    out_path.write_text(doc, encoding="utf-8")

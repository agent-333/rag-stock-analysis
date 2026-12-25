"""Honest, self-contained HTML Quality & Supervision Report generator for NASDAQ v1.1.

Includes 5 automated quality gates:
1. Zero Leakage Gate (all docs cutoff <= D 09:00 ET)
2. Zero-Cliff Head Gate (no column in head_3y / head_2026 cliffs to 100% null in Oct-Dec 2026)
3. Honest LLM Reliability Gate (parse_errors=0, full coverage, evidence_verified>=90%, Active alpha>=0.70)
4. VIX / Market Orthogonality Diagnostic (corr of llm_risk_outlook with VIXCLS & ^IXIC 20D vol)
5. Monthly Coverage, Excluded/Capped/Rolled-Over Log & Per-Day Drilldown.
"""

from __future__ import annotations

import html
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from .config import DIR_FIELDS, SCHEMA_VERSION, VOL_FIELDS


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def _fmt_num(val: Any, digits: int = 2) -> str:
    if val is None:
        return '<span class="null-pill">null</span>'
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:,.{digits}f}"
    return _esc(val)


def _fmt_dir(val: Any) -> str:
    if val is None:
        return '<span class="null-pill">null</span>'
    fv = float(val)
    cls = "pos" if fv > 0 else ("neg" if fv < 0 else "neu")
    return f'<span class="score {cls}">{fv:+.2f}</span>'


def _badge(ok: bool, text_ok: str = "PASS", text_fail: str = "CHECK") -> str:
    cls = "b-pass" if ok else "b-warn"
    return f'<span class="badge {cls}">{_esc(text_ok if ok else text_fail)}</span>'


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 5 or len(xs) != len(ys):
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    dy = math.sqrt(sum((b - my) ** 2 for b in ys))
    if dx == 0 or dy == 0:
        return None
    return round(num / (dx * dy), 3)


def check_zero_cliff(head_rows: list[dict[str, Any]]) -> list[str]:
    """Return list of columns that were active in 2026-07..09 but 100% null in 2026-10..12."""
    q3 = [r for r in head_rows if "2026-07-01" <= r["date"] <= "2026-09-30"]
    q4 = [r for r in head_rows if "2026-10-01" <= r["date"] <= "2026-12-31"]
    if not q3 or not q4:
        return []
    cliffs: list[str] = []
    cols = [c for c in head_rows[0].keys() if c not in ("date", "cutoff_ts")]
    for c in cols:
        q3_non_null = sum(1 for r in q3 if r.get(c) is not None)
        q4_non_null = sum(1 for r in q4 if r.get(c) is not None)
        if q3_non_null >= 5 and q4_non_null == 0:
            cliffs.append(c)
    return cliffs


def generate_qa_report_us(
    out_path: Path,
    daily_rows: list[dict[str, Any]],
    head_3y_rows: list[dict[str, Any]],
    head_2026_rows: list[dict[str, Any]],
    doc_records: list[dict[str, Any]],
    excluded_records: list[dict[str, Any]],
    scored_docs: dict[str, dict[str, Any]],
    llm_qa: dict[str, Any],
    parse_errors: list[str],
    vix_map: dict[str, float] | None = None,
    vol_map: dict[str, float] | None = None,
) -> Path:
    # Gate 1: Zero leakage
    leak_violations = sum(1 for d in doc_records if not d.get("cutoff_passed", True))
    gate_leak_ok = leak_violations == 0

    # Gate 2: Zero-Cliff Head Gate
    cliff_cols = check_zero_cliff(head_3y_rows) + check_zero_cliff(head_2026_rows)
    gate_cliff_ok = len(cliff_cols) == 0

    # Gate 3: Honest LLM reliability
    n_scored = llm_qa.get("n_docs_scored", 0)
    ev_total = llm_qa.get("evidence_total", 0)
    ev_pct = llm_qa.get("evidence_verified_pct", 0.0)
    by_field = llm_qa.get("by_field", {})
    act_alphas = [
        v["active_alpha"]
        for k, v in by_field.items()
        if k != "is_recap" and v.get("active_alpha") is not None and v.get("active_n", 0) >= 2
    ]
    min_alpha = min(act_alphas) if act_alphas else None
    gate_llm_ok = (
        len(parse_errors) == 0
        and n_scored == len(doc_records)
        and (len(doc_records) == 0 or (ev_total > 0 and ev_pct >= 90.0))
        and (min_alpha is None or min_alpha >= 0.70)
    )

    # Gate 4: VIX & Realized Vol Orthogonality Diagnostic
    vix_xs, vix_ys = [], []
    vol_xs, vol_ys = [], []
    if vix_map or vol_map:
        for r in daily_rows:
            d = r["date"]
            rk = r.get("llm_risk_outlook_mean")
            if rk is None:
                continue
            if vix_map and d in vix_map:
                vix_xs.append(float(rk))
                vix_ys.append(float(vix_map[d]))
            if vol_map and d in vol_map:
                vol_xs.append(float(rk))
                vol_ys.append(float(vol_map[d]))
    corr_vix = _pearson(vix_xs, vix_ys)
    corr_vol = _pearson(vol_xs, vol_ys)

    n_days = len(daily_rows)
    n_cols = len(daily_rows[0]) if daily_rows else 0
    n_h3y_cols = len(head_3y_rows[0]) if head_3y_rows else 0
    n_h26_cols = len(head_2026_rows[0]) if head_2026_rows else 0

    # Section 1: Honest LLM field agreement table
    llm_field_rows = []
    for f in VOL_FIELDS + ["is_recap"] + DIR_FIELDS:
        st = by_field.get(f, {})
        layer = "위험·변동성" if f in VOL_FIELDS else ("통제" if f == "is_recap" else "방향 판단")
        an = st.get("active_n", 0)
        up_tag = ' <span class="tag tag-warn">표본부족(n&lt;15)</span>' if st.get("underpowered") else ""
        alpha = st.get("active_alpha")
        alpha_str = f"{alpha:.3f}" if alpha is not None else "-"
        llm_field_rows.append(
            f"<tr>"
            f"<td><b>{_esc(f)}</b></td>"
            f"<td><span class='tag'>{layer}</span></td>"
            f"<td class='r'>{_fmt_num(st.get('mention_pct'), 1)}%</td>"
            f"<td class='r'>{an}{up_tag}</td>"
            f"<td class='r'>{_fmt_num(st.get('active_exact3_pct'), 1) if st.get('active_exact3_pct') is not None else '-'}%</td>"
            f"<td class='r'><b>{_fmt_num(st.get('active_within05_pct'), 1) if st.get('active_within05_pct') is not None else '-'}%</b></td>"
            f"<td class='r'><b>{alpha_str}</b></td>"
            f"</tr>"
        )

    # Section 1-B: Monthly coverage table
    by_month: dict[str, list[dict[str, Any]]] = {}
    for r in daily_rows:
        by_month.setdefault(r["date"][:7], []).append(r)
    month_rows_html = []
    for ym, mrows in sorted(by_month.items()):
        mn = len(mrows)
        def _pct(col: str) -> str:
            ok = sum(1 for x in mrows if x.get(col) == 1)
            return f"{ok}/{mn} ({100*ok/mn:.0f}%)"
        sec_202 = sum(int(x.get("cnt_sec_8k_earn_t1") or 0) for x in mrows)
        llm_docs_m = sum(int(x.get("llm_n_docs") or 0) for x in mrows)
        month_rows_html.append(
            f"<tr><td><b>{ym}</b></td><td class='r'>{mn}일</td>"
            f"<td class='r'>{_pct('cnt_sec_ok')}</td>"
            f"<td class='r'>{sec_202:,}건</td>"
            f"<td class='r'>{_pct('cal_ok')}</td>"
            f"<td class='r'>{_pct('llm_block_ok')}</td>"
            f"<td class='r'>{llm_docs_m:,}건</td>"
            f"<td class='r'>{_pct('cnt_fh_ok')}</td></tr>"
        )

    # Section 2: Slim Head 2026 preview (latest 20 rows if large)
    preview_rows = head_2026_rows[-25:] if head_2026_rows else head_3y_rows[-25:]
    head_cols = list(preview_rows[0].keys()) if preview_rows else []
    head_hdr = "".join(f"<th>{_esc(c.replace('head_', ''))}</th>" for c in head_cols if c != "cutoff_ts")
    head_body = []
    for hr in preview_rows:
        cells = []
        for c in head_cols:
            if c == "cutoff_ts":
                continue
            v = hr.get(c)
            if c == "date":
                cells.append(f"<td><b>{_esc(v)}</b></td>")
            elif c in ("head_llm_dir_composite", "head_llm_fed_policy", "head_llm_ai_capex"):
                cells.append(f"<td class='r'>{_fmt_dir(v)}</td>")
            else:
                cells.append(f"<td class='r'>{_fmt_num(v, 3 if isinstance(v, float) and abs(v) < 1 else 2)}</td>")
        head_body.append("<tr>" + "".join(cells) + "</tr>")

    # Section 3: Exclusion summary + sample list
    excl_reason_cnt = Counter(ex.get("reason", "unknown") for ex in excluded_records)
    excl_summary_html = "".join(
        f"<span class='tag tag-warn' style='margin:2px 4px;'>{_esc(k)}: <b>{v:,}</b></span>"
        for k, v in excl_reason_cnt.most_common(20)
    )
    excl_rows_html = []
    for ex in excluded_records[:150]:
        excl_rows_html.append(
            f"<tr>"
            f"<td><code>{_esc(ex.get('doc_id'))}</code></td>"
            f"<td>{_esc(ex.get('doc_date'))}</td>"
            f"<td>{_esc(ex.get('usable_session') or '-')}</td>"
            f"<td><span class='tag tag-warn'>{_esc(ex.get('reason'))}</span></td>"
            f"<td>{_esc(str(ex.get('title', ''))[:65])}</td>"
            f"</tr>"
        )

    # Section 4: Per-day drilldown (only days that have LLM docs or if n_days <= 30)
    docs_by_day: dict[str, list[dict[str, Any]]] = {r["date"]: [] for r in daily_rows}
    for d in doc_records:
        s = d.get("usable_session")
        if s in docs_by_day:
            docs_by_day[s].append(d)

    if n_days > 30:
        active_days = [r for r in daily_rows if docs_by_day.get(r["date"])]
        hold_days = {
            dr["usable_session"]
            for dr in doc_records
            if dr["doc_id"] in scored_docs
            and any(
                scored_docs[dr["doc_id"]]["evidence"].get(f) and scored_docs[dr["doc_id"]]["evidence_checked"].get(f) == 0
                for f in VOL_FIELDS + DIR_FIELDS
            )
        }
        recent_set = {r["date"] for r in active_days[-30:]}
        drill_days = [r for r in active_days if r["date"] in recent_set or r["date"] in hold_days]
    else:
        drill_days = daily_rows
    day_sections = []
    for r in drill_days:
        d = r["date"]
        ddocs = docs_by_day.get(d, [])
        doc_rows_html = []
        for dr in ddocs:
            did = dr["doc_id"]
            sd = scored_docs.get(did)
            if not sd:
                continue
            sc = sd["scores"]
            calls = sd["calls"]
            ev = sd["evidence"]
            ev_ok = sd["evidence_checked"]
            ev_chips = []
            for f in VOL_FIELDS + DIR_FIELDS:
                q = ev.get(f)
                if q:
                    mark = "✓" if ev_ok.get(f) == 1 else "✗"
                    mcls = "ev-ok" if ev_ok.get(f) == 1 else "ev-bad"
                    ev_chips.append(f'<span class="ev-chip {mcls}"><b>{f}</b> {mark} "{_esc(q)}"</span>')
            recap_tag = '<span class="tag tag-recap">요약(1)</span>' if sc["is_recap"] == 1 else '<span class="tag tag-out">전망/사건(0)</span>'
            dir_summary = []
            for f in DIR_FIELDS:
                if sc[f] is not None:
                    c_str = "/".join("·" if x is None else f"{x:+.1f}" for x in calls.get(f, []))
                    dir_summary.append(f"<b>{f}</b>:{_fmt_dir(sc[f])} <small class='muted'>[{c_str}]</small>")
            doc_rows_html.append(
                f"<tr>"
                f"<td><code>{_esc(did)}</code><br><small class='muted'>{_esc(dr['publisher'])}<br>{_esc(dr['query_id'])}</small></td>"
                f"<td><b>{_esc(dr['title'][:65])}</b><br><small class='muted'>{_esc(dr['available_at'] or dr['time_basis'])} · {dr.get('llm_chars', 0):,}자</small></td>"
                f"<td>{recap_tag}</td>"
                f"<td class='r'>R={sc['risk']} <small class='muted'>{calls.get('risk')}</small><br>U={sc['uncertainty']} <small class='muted'>{calls.get('uncertainty')}</small></td>"
                f"<td>{' &nbsp; '.join(dir_summary) if dir_summary else '<span class=muted>방향 판단 없음</span>'}"
                f"<div class='ev-wrap'>{''.join(ev_chips)}</div></td>"
                f"</tr>"
            )

        raw_json_str = _esc(json.dumps(r, ensure_ascii=False, indent=2))
        open_attr = " open" if len(drill_days) <= 10 else ""
        day_sections.append(
            f"""
            <details class="day-card" id="day-{d}"{open_attr}>
              <summary class="day-head">
                <div><h3>{d} <span class="muted">cutoff {r['cutoff_ts']}</span></h3></div>
                <div class="day-kpis">
                  <span>8-K실적 <b>{r.get('cnt_sec_8k_earn_t1') if r.get('cnt_sec_8k_earn_t1') is not None else '-'}</b></span>
                  <span>리더 <b>{r.get('cnt_sec_8k_leaders_t1') if r.get('cnt_sec_8k_leaders_t1') is not None else '-'}</b></span>
                  <span>LLM <b>{r.get('llm_n_docs') or 0}건</b> (전망/사건 {r.get('llm_n_outlook_docs') or 0})</span>
                  <span>Finnhub {_badge(r.get('cnt_fh_ok') == 1, 'OK', 'TierC')}</span>
                </div>
              </summary>
              <div class="sub-block">
                <div class="sub-lbl">① LLM 채점 문서 ({len(doc_rows_html)}건) — 호출값 &amp; 원문 근거 검증(✓/✗)</div>
                <div class="scroll">
                <table>
                  <thead><tr><th>ID / 매체</th><th>기사 / 시각 / 길이</th><th>구분</th><th>위험·불확실</th><th>방향 점수 &amp; 원문 근거</th></tr></thead>
                  <tbody>{''.join(doc_rows_html) or '<tr><td colspan="5" class="muted">해당 거래일 채점 문서 없음</td></tr>'}</tbody>
                </table>
                </div>
              </div>
              <details class="json-box">
                <summary>② 일별 원값 JSON 1행 보기 ({d})</summary>
                <pre>{raw_json_str}</pre>
              </details>
            </details>
            """
        )

    date_range = f"{daily_rows[0]['date']} ~ {daily_rows[-1]['date']}" if daily_rows else "-"
    html_doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NASDAQ 비정형 피처 품질·검수 리포트 {SCHEMA_VERSION} ({date_range})</title>
<style>
:root {{
  --bg:#f4f6f9; --card:#ffffff; --ink:#191f28; --sub:#4e5968; --muted:#8b95a1;
  --line:#e5e8eb; --blue:#3182f6; --blue-soft:#e8f3ff;
  --green:#0d9f6e; --green-soft:#e6f7f0; --red:#e53935; --red-soft:#ffebee; --amber:#b45309; --amber-soft:#fef3c7;
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; font-family:'Pretendard','Malgun Gothic',system-ui,sans-serif; background:var(--bg); color:var(--ink); line-height:1.5; }}
.wrap {{ max-width:1380px; margin:0 auto; padding:26px 24px 64px; }}
header {{ display:flex; justify-content:space-between; align-items:flex-end; flex-wrap:wrap; gap:12px; margin-bottom:20px; }}
h1 {{ margin:0; font-size:25px; font-weight:800; letter-spacing:-0.5px; }}
.meta-line {{ font-size:13px; color:var(--sub); margin-top:4px; }}
.gates {{ display:grid; grid-template-columns:repeat(4,1fr); gap:14px; margin-bottom:20px; }}
.gate {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:15px 18px; }}
.gate .g-top {{ display:flex; justify-content:space-between; align-items:center; font-size:13px; color:var(--sub); font-weight:600; }}
.gate .g-val {{ font-size:22px; font-weight:800; margin:6px 0 4px; font-variant-numeric:tabular-nums; }}
.gate .g-sub {{ font-size:12px; color:var(--muted); }}
.badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:11px; font-weight:700; }}
.b-pass {{ background:var(--green-soft); color:var(--green); }}
.b-warn {{ background:var(--amber-soft); color:var(--amber); }}
.b-fail {{ background:var(--red-soft); color:var(--red); }}
.panel {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:18px 20px; margin-bottom:18px; }}
.panel h2 {{ margin:0 0 10px; font-size:16px; font-weight:800; }}
.scroll {{ overflow-x:auto; }}
table {{ width:100%; border-collapse:collapse; font-size:12.5px; font-variant-numeric:tabular-nums; }}
th {{ text-align:left; font-weight:700; color:var(--sub); padding:7px 8px; border-bottom:1px solid var(--line); white-space:nowrap; background:#fafbfc; }}
td {{ padding:7px 8px; border-bottom:1px solid #f0f2f5; vertical-align:top; }}
.r {{ text-align:right; white-space:nowrap; }}
.muted {{ color:var(--muted); }}
.null-pill {{ display:inline-block; background:#f2f4f6; color:#8b95a1; font-size:11px; padding:1px 6px; border-radius:6px; font-family:ui-monospace,Consolas,monospace; }}
.score {{ font-weight:700; font-family:ui-monospace,Consolas,monospace; }}
.score.pos {{ color:var(--blue); }} .score.neg {{ color:var(--red); }} .score.neu {{ color:var(--sub); }}
.tag {{ display:inline-block; font-size:11px; font-weight:600; padding:2px 7px; border-radius:6px; background:#f2f4f6; color:var(--sub); }}
.tag-recap {{ background:#f2f4f6; color:#6b7684; }}
.tag-out {{ background:var(--blue-soft); color:var(--blue); }}
.tag-warn {{ background:var(--amber-soft); color:var(--amber); }}
.day-card {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:16px 20px; margin-bottom:14px; }}
.day-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; cursor:pointer; list-style:none; }}
.day-head h3 {{ margin:0; font-size:17px; font-weight:800; display:inline; }}
.day-head h3 span.muted {{ font-size:12px; font-weight:500; margin-left:6px; }}
.day-kpis {{ display:flex; gap:8px; flex-wrap:wrap; font-size:12px; align-items:center; }}
.sub-block {{ margin-top:12px; padding-top:10px; border-top:1px solid #f0f2f5; }}
.sub-lbl {{ font-size:12px; font-weight:700; color:var(--sub); margin-bottom:6px; }}
.ev-wrap {{ display:flex; flex-wrap:wrap; gap:5px; margin-top:5px; }}
.ev-chip {{ font-size:11px; padding:2px 7px; border-radius:6px; }}
.ev-ok {{ background:#eef6ff; color:#1e40af; }}
.ev-bad {{ background:var(--red-soft); color:var(--red); }}
.json-box {{ margin-top:10px; border-top:1px dashed var(--line); padding-top:8px; }}
.json-box summary {{ cursor:pointer; font-size:12px; font-weight:700; color:var(--blue); }}
.json-box pre {{ background:#191f28; color:#e5e8eb; padding:12px 14px; border-radius:10px; font-size:11.5px; overflow-x:auto; margin:8px 0 0; }}
@media (max-width:960px) {{ .gates {{ grid-template-columns:repeat(2,1fr); }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>NASDAQ 비정형 피처 품질·검수 리포트 ({SCHEMA_VERSION})</h1>
      <div class="meta-line">기간: <b>{date_range}</b> ({n_days}거래일) · 마감: <b>09:00 ET (DST)</b> · 건수계열: <b>일괄 T-1</b> · Head 3Y({n_h3y_cols}열) / Head 2026({n_h26_cols}열) / 원값({n_cols}열)</div>
    </div>
    <div><span class="badge b-pass">10칸 기준표 · Zero-Cliff ({SCHEMA_VERSION})</span></div>
  </header>

  <section class="gates">
    <div class="gate">
      <div class="g-top"><span>① 시점 누수 검사</span>{_badge(gate_leak_ok, '0건 PASS', f'{leak_violations}건 FAIL')}</div>
      <div class="g-val">{leak_violations}건</div>
      <div class="g-sub">전 원천 cutoff ≤ D 09:00 ET (건수 일괄 T-1)</div>
    </div>
    <div class="gate">
      <div class="g-top"><span>② Zero-Cliff Head</span>{_badge(gate_cliff_ok, '0열 PASS', f'{len(cliff_cols)}열 FAIL')}</div>
      <div class="g-val">{len(cliff_cols)}열</div>
      <div class="g-sub">10~12월 급락 결측 검사 (Tier C Head 차단)</div>
    </div>
    <div class="gate">
      <div class="g-top"><span>③ LLM 채점 신뢰도</span>{_badge(gate_llm_ok, 'PASS', 'CHECK')}</div>
      <div class="g-val">근거 {ev_pct}% ({llm_qa.get('evidence_verified',0)}/{ev_total})</div>
      <div class="g-sub">채점 {n_scored}/{len(doc_records)}건 · active 최소 α={min_alpha if min_alpha is not None else '-'} · 오류 {len(parse_errors)}건</div>
    </div>
    <div class="gate">
      <div class="g-top"><span>④ VIX 직교성 진단</span><span class="badge b-pass">참고 지표</span></div>
      <div class="g-val">r(VIX)={corr_vix if corr_vix is not None else '-'}</div>
      <div class="g-sub">r(IXIC 20D Vol)={corr_vol if corr_vol is not None else '-'} (n={len(vix_xs)}일)</div>
    </div>
  </section>

  <section class="panel">
    <h2>1. 기준표 {SCHEMA_VERSION}-NASDAQ 조건부 일치율 (Active 문서 기준, null==null 제외)</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>항목</th><th>층</th><th class="r">언급률</th><th class="r">Active 건수</th><th class="r">Active 완전일치</th><th class="r">Active ±0.5</th><th class="r">Active α</th></tr></thead>
        <tbody>{''.join(llm_field_rows)}</tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2>1-B. 월별 3티어 커버리지 요약 ({len(by_month)}개월, 총 {n_days}거래일)</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>월</th><th class="r">거래일</th><th class="r">Tier A: 8-K OK</th><th class="r">8-K 실적건수</th><th class="r">Tier A: 캘린더</th><th class="r">Tier B: LLM OK</th><th class="r">LLM 문서</th><th class="r">Tier C: Finnhub</th></tr></thead>
        <tbody>{''.join(month_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2>2. 용주 님 Head 슬림 정상화 표 미리보기 (최근 {len(preview_rows)}거래일)</h2>
    <div class="scroll">
      <table>
        <thead><tr>{head_hdr}</tr></thead>
        <tbody>{''.join(head_body)}</tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2>3. 제외·이월·상한필터 문서 요약 ({len(excluded_records):,}건 투명 기록)</h2>
    <div style="margin-bottom:10px;">{excl_summary_html}</div>
    <div class="scroll">
      <table>
        <thead><tr><th>doc_id</th><th>기사일</th><th>usable_session</th><th>제외/이월 사유</th><th>제목 (상위 150건 표시)</th></tr></thead>
        <tbody>{''.join(excl_rows_html) or '<tr><td colspan="5" class="muted">제외 문서 없음</td></tr>'}</tbody>
      </table>
    </div>
  </section>

  <section>
    <h2 style="font-size:17px;font-weight:800;margin:18px 0 10px;">4. 거래일별 상세 감독 뷰 ({len(drill_days)}거래일)</h2>
    {''.join(day_sections)}
  </section>
</div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path

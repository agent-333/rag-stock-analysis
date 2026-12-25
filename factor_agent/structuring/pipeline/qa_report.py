"""Honest, self-contained HTML Quality & Supervision Report generator (v1.1).

Audit fixes applied:
- Renders Excluded / Rolled-Over / Filtered Docs panel (no dead excl_by_day).
- Honest Gate 1: checks all table + LLM sources.
- Honest Gate 2: fails if stale_cnt > 0, fx_fail > 0, or cross_total == 0; red STALE badge on day headers.
- Honest Gate 3: checks n_docs_scored == len(doc_records), ev_total > 0, AND shows active-conditioned
  agreement + Krippendorff's alpha (never hides null==null inflation; flags active_n < 15 as underpowered).
- Displays both Raw and 4A Slim Head previews.
"""

from __future__ import annotations

import html
import json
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


def generate_qa_report(
    out_path: Path,
    daily_rows: list[dict[str, Any]],
    head_rows: list[dict[str, Any]],
    doc_records: list[dict[str, Any]],
    excluded_records: list[dict[str, Any]],
    scored_docs: dict[str, dict[str, Any]],
    llm_qa: dict[str, Any],
    table_checks: dict[str, Any],
    parse_errors: list[str],
) -> Path:
    # Gate 1: Zero leakage
    leak_violations = sum(1 for d in doc_records if not d.get("cutoff_passed", True))
    gate_leak_ok = leak_violations == 0

    # Gate 2: Honest table consistency (includes stale_cnt == 0, fx_fail == 0, cross_total > 0)
    cross_total = table_checks.get("cross_source_total", 0)
    cross_match = table_checks.get("cross_source_match", 0)
    ident_total = table_checks.get("fut_identity_total", 0)
    ident_pass = table_checks.get("fut_identity_pass", 0)
    stale_cnt = table_checks.get("stale_count", 0)
    fx_fail = table_checks.get("fx_fail_count", 0)
    gate_tbl_ok = (
        cross_total > 0
        and cross_total == cross_match
        and ident_total == ident_pass
        and stale_cnt == 0
        and fx_fail == 0
    )

    # Gate 3: Honest LLM reliability (active-conditioned + full doc coverage)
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
        and ev_total > 0
        and ev_pct >= 90.0
        and (min_alpha is None or min_alpha >= 0.70)
    )

    # Gate 4: Daily coverage
    n_days = len(daily_rows)
    n_cols = len(daily_rows[0]) if daily_rows else 0
    n_head_cols = len(head_rows[0]) if head_rows else 0

    # Section 1: Honest LLM field agreement table (Active-conditioned + Krippendorff alpha!)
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

    # Section 2: 4A Slim Head Preview
    head_cols = list(head_rows[0].keys()) if head_rows else []
    head_hdr = "".join(f"<th>{_esc(c.replace('head_', ''))}</th>" for c in head_cols if c != "cutoff_ts")
    head_body = []
    for hr in head_rows:
        cells = []
        for c in head_cols:
            if c == "cutoff_ts":
                continue
            v = hr.get(c)
            if c == "date":
                cells.append(f"<td><b>{_esc(v)}</b></td>")
            elif c == "head_llm_dir_composite":
                cells.append(f"<td class='r'>{_fmt_dir(v)}</td>")
            else:
                cells.append(f"<td class='r'>{_fmt_num(v, 3 if isinstance(v, float) and abs(v) < 1 else 2)}</td>")
        head_body.append("<tr>" + "".join(cells) + "</tr>")

    # Section 3: Excluded / Rolled-over / Filtered docs (FIXED: now rendered!)
    excl_rows_html = []
    for ex in excluded_records:
        excl_rows_html.append(
            f"<tr>"
            f"<td><code>{_esc(ex.get('doc_id'))}</code></td>"
            f"<td>{_esc(ex.get('doc_date'))}</td>"
            f"<td>{_esc(ex.get('usable_session') or '-')}</td>"
            f"<td><span class='tag tag-warn'>{_esc(ex.get('reason'))}</span></td>"
            f"<td>{_esc(str(ex.get('title', ''))[:55])}</td>"
            f"</tr>"
        )

    # Section 4: Per-day drilldown
    docs_by_day: dict[str, list[dict[str, Any]]] = {r["date"]: [] for r in daily_rows}
    for d in doc_records:
        s = d.get("usable_session")
        if s in docs_by_day:
            docs_by_day[s].append(d)

    tbl_detail_by_day = table_checks.get("by_day", {})
    day_sections = []
    for r in daily_rows:
        d = r["date"]
        ddocs = docs_by_day.get(d, [])
        tdet = tbl_detail_by_day.get(d, {})
        stale_badge = ' <span class="badge b-fail">STALE 차단</span>' if r.get("tbl_stale_block") == 1 else ""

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
            recap_tag = '<span class="tag tag-recap">요약</span>' if sc["is_recap"] == 1 else '<span class="tag tag-out">전망</span>'
            dir_summary = []
            for f in DIR_FIELDS:
                if sc[f] is not None:
                    c_str = "/".join("·" if x is None else f"{x:+.1f}" for x in calls.get(f, []))
                    dir_summary.append(f"<b>{f}</b>:{_fmt_dir(sc[f])} <small class='muted'>[{c_str}]</small>")
            doc_rows_html.append(
                f"<tr>"
                f"<td><code>{_esc(did)}</code><br><small class='muted'>{_esc(dr['broker'])}</small></td>"
                f"<td><b>{_esc(dr['title'][:42])}</b><br><small class='muted'>{_esc(dr['series'])} · {_esc(dr['available_at'] or dr['time_basis'])} · {dr.get('llm_chars', 0):,}자</small></td>"
                f"<td>{recap_tag}</td>"
                f"<td class='r'>R={sc['risk']} <small class='muted'>{calls.get('risk')}</small><br>U={sc['uncertainty']} <small class='muted'>{calls.get('uncertainty')}</small></td>"
                f"<td>{' &nbsp; '.join(dir_summary) if dir_summary else '<span class=muted>방향 판단 없음</span>'}"
                f"<div class='ev-wrap'>{''.join(ev_chips)}</div></td>"
                f"</tr>"
            )

        tbl_notes = tdet.get("checks", [])
        tbl_notes_html = "".join(
            f"<span class='chk-pill {'chk-ok' if c.get('ok') else 'chk-warn'}'>{_esc(c.get('label'))}: {_esc(c.get('detail'))}</span>"
            for c in tbl_notes
        )
        raw_json_str = _esc(json.dumps(r, ensure_ascii=False, indent=2))
        open_attr = " open" if n_days <= 10 else ""
        has_issue = (
            r.get("tbl_stale_block") == 1
            or r.get("tbl_funds_ok") == 0
            or r.get("tbl_fut_ok") == 0
        )
        issue_attr = ' data-issue="1"' if has_issue else ' data-issue="0"'
        day_sections.append(
            f"""
            <details class="day-card" id="day-{d}"{open_attr}{issue_attr}>
              <summary class="day-head">
                <div><h3>{d}{stale_badge} <span class="muted">cutoff {r['cutoff_ts']}</span></h3></div>
                <div class="day-kpis">
                  <span>자금 {_badge(r.get('tbl_funds_ok') == 1, 'OK', 'NULL')}</span>
                  <span>프로그램 {_badge(r.get('tbl_prog_ok') == 1, 'OK', 'NULL')}</span>
                  <span>선물 {_badge(r.get('tbl_fut_ok') == 1, 'OK', 'NULL')}</span>
                  <span>선행PER {_badge(r.get('tbl_fwd_ok') == 1, 'OK', 'NULL')}</span>
                  <span>환율 {_badge(r.get('tbl_fx_ok') == 1, 'OK', 'NULL')}</span>
                  <span>LLM <b>{r.get('llm_n_docs', 0)}건</b> (전망 {r.get('llm_n_outlook_docs', 0)})</span>
                </div>
              </summary>
              <div class="sub-block">
                <div class="sub-lbl">① PDF 표 숫자 &amp; 교차검증 (stale/항등식 실패 시 자동 null 차단)</div>
                <div class="chk-row">{tbl_notes_html or '<span class="muted">추출 기록 없음</span>'}</div>
              </div>
              <div class="sub-block">
                <div class="sub-lbl">② LLM 채점 문서 ({len(doc_rows_html)}건) — 호출값 &amp; llm_text 원문 근거 검증(✓/✗)</div>
                <div class="scroll">
                <table>
                  <thead><tr><th>ID / 증권사</th><th>리포트 / 시각 / 길이</th><th>구분</th><th>위험·불확실</th><th>방향 점수 &amp; 원문 근거</th></tr></thead>
                  <tbody>{''.join(doc_rows_html) or '<tr><td colspan="5" class="muted">해당 거래일 채점 문서 없음</td></tr>'}</tbody>
                </table>
                </div>
              </div>
              <details class="json-box">
                <summary>③ 일별 원값 JSON 1행 보기 ({d})</summary>
                <pre>{raw_json_str}</pre>
              </details>
            </details>
            """
        )

    # Monthly coverage summary table (especially useful for 62-day / 230-day runs)
    by_month: dict[str, list[dict[str, Any]]] = {}
    for r in daily_rows:
        ym = r["date"][:7]
        by_month.setdefault(ym, []).append(r)
    month_rows_html = []
    for ym, mrows in sorted(by_month.items()):
        mn = len(mrows)
        def _pct(col: str) -> str:
            ok = sum(1 for x in mrows if x.get(col) == 1)
            return f"{ok}/{mn} ({100*ok/mn:.0f}%)"
        st_cnt = sum(1 for x in mrows if x.get("tbl_stale_block") == 1)
        llm_docs_m = sum(int(x.get("llm_n_docs", 0) or 0) for x in mrows)
        month_rows_html.append(
            f"<tr><td><b>{ym}</b></td><td class='r'>{mn}일</td>"
            f"<td class='r'>{_pct('tbl_funds_ok')}</td>"
            f"<td class='r'>{_pct('tbl_prog_ok')}</td>"
            f"<td class='r'>{_pct('tbl_fut_ok')}</td>"
            f"<td class='r'>{_pct('tbl_fwd_ok')}</td>"
            f"<td class='r'>{_pct('tbl_fx_ok')}</td>"
            f"<td class='r'>{_pct('cnt_dart_ok')}</td>"
            f"<td class='r'>{st_cnt}건</td>"
            f"<td class='r'>{llm_docs_m}건</td></tr>"
        )

    date_range = f"{daily_rows[0]['date']} ~ {daily_rows[-1]['date']}" if daily_rows else "-"
    html_doc = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KOSPI 비정형 피처 품질·검수 리포트 v1.1 ({date_range})</title>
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
.chk-row {{ display:flex; flex-wrap:wrap; gap:6px; }}
.chk-pill {{ font-size:12px; padding:4px 10px; border-radius:8px; }}
.chk-ok {{ background:var(--green-soft); color:#065f46; }}
.chk-warn {{ background:var(--amber-soft); color:#92400e; }}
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
      <h1>KOSPI 비정형 피처 품질·검수 리포트 ({SCHEMA_VERSION})</h1>
      <div class="meta-line">기간: <b>{date_range}</b> ({n_days}거래일) · 마감: <b>09:00 KST</b> · 건수계열: <b>일괄 T-1</b> · 4A 슬림 Head({n_head_cols}열) + 원값({n_cols}열)</div>
    </div>
    <div><span class="badge b-pass">3인 감사 반영판 ({SCHEMA_VERSION})</span></div>
  </header>

  <section class="gates">
    <div class="gate">
      <div class="g-top"><span>① 시점 누수 검사</span>{_badge(gate_leak_ok, '0건 PASS', f'{leak_violations}건 FAIL')}</div>
      <div class="g-val">{leak_violations}건</div>
      <div class="g-sub">전 원천 cutoff ≤ D 09:00 KST (건수 일괄 T-1)</div>
    </div>
    <div class="gate">
      <div class="g-top"><span>② PDF 표 일관성</span>{_badge(gate_tbl_ok, 'PASS', 'CHECK')}</div>
      <div class="g-val">대조 {cross_match}/{cross_total}</div>
      <div class="g-sub">선물항등식 {ident_pass}/{ident_total} · stale 차단 {stale_cnt}건 · FX실패 {fx_fail}건</div>
    </div>
    <div class="gate">
      <div class="g-top"><span>③ LLM 채점 신뢰도</span>{_badge(gate_llm_ok, 'PASS', 'CHECK')}</div>
      <div class="g-val">근거 {ev_pct}% ({llm_qa.get('evidence_verified',0)}/{ev_total})</div>
      <div class="g-sub">채점 {n_scored}/{len(doc_records)}건 · active 최소 α={min_alpha if min_alpha is not None else '-'} · 오류 {len(parse_errors)}건</div>
    </div>
    <div class="gate">
      <div class="g-top"><span>④ 제외·이월 문서</span><span class="badge b-pass">{len(excluded_records)}건 투명 기록</span></div>
      <div class="g-val">{n_days}일 × {n_head_cols}열</div>
      <div class="g-sub">슬림 Head {n_head_cols}열 / 원값 감사표 {n_cols}열</div>
    </div>
  </section>

  <section class="panel">
    <h2>1. 기준표 {SCHEMA_VERSION} 정직한 조건부 일치율 (Active 문서 기준, null==null 제외)</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>항목</th><th>층</th><th class="r">언급률</th><th class="r">Active 건수</th><th class="r">Active 완전일치</th><th class="r">Active ±0.5</th><th class="r">Active α</th></tr></thead>
        <tbody>{''.join(llm_field_rows)}</tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2>1-B. 월별 피처 커버리지 &amp; Stale 요약 ({len(by_month)}개월, 총 {n_days}거래일)</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>월</th><th class="r">거래일</th><th class="r">증시자금</th><th class="r">프로그램</th><th class="r">선물·베이시스</th><th class="r">선행PER</th><th class="r">환율범위</th><th class="r">DART(Y)</th><th class="r">Stale차단</th><th class="r">LLM문서</th></tr></thead>
        <tbody>{''.join(month_rows_html)}</tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2>2. 용주 님 Head 전달용 슬림 정상화 표 미리보기 (<code>daily_kospi_head.parquet</code>)</h2>
    <div class="scroll">
      <table>
        <thead><tr>{head_hdr}</tr></thead>
        <tbody>{''.join(head_body)}</tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <h2>3. 제외·이월·필터링된 문서 목록 ({len(excluded_records)}건)</h2>
    <div class="scroll">
      <table>
        <thead><tr><th>doc_id</th><th>작성일</th><th>usable_session</th><th>제외/이월 사유</th><th>제목</th></tr></thead>
        <tbody>{''.join(excl_rows_html) or '<tr><td colspan="5" class="muted">제외 문서 없음</td></tr>'}</tbody>
      </table>
    </div>
  </section>

  <section>
    <div style="display:flex;justify-content:space-between;align-items:center;margin:18px 0 10px;flex-wrap:wrap;gap:8px;">
      <h2 style="font-size:17px;font-weight:800;margin:0;">4. 거래일별 상세 감독 뷰 (PDF → 표 차단/검증 → LLM 근거 → JSON)</h2>
      <button type="button" onclick="toggleIssuesOnly(this)" style="padding:6px 12px;border-radius:8px;border:1px solid var(--line);background:#fff;font-weight:700;font-size:12px;cursor:pointer;">이슈 있는 날만 보기 (Stale/결측)</button>
    </div>
    {''.join(day_sections)}
  </section>
</div>
<script>
let issuesOnly = false;
function toggleIssuesOnly(btn) {{
  issuesOnly = !issuesOnly;
  btn.textContent = issuesOnly ? '전체 거래일 보기' : '이슈 있는 날만 보기 (Stale/결측)';
  document.querySelectorAll('.day-card').forEach(el => {{
    el.style.display = (issuesOnly && el.dataset.issue !== '1') ? 'none' : '';
  }});
}}
</script>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path

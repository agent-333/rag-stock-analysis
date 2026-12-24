"""예측 결과를 한 장짜리 웹 페이지(docs/forecast/dashboard.html)로 만듭니다.

결과 파일(docs/forecast/results)을 읽어 페이지 안에 데이터를 함께 넣으므로, 만들어진 HTML 은
인터넷이나 서버 없이 브라우저에서 바로 열립니다.
실행: python build_dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_model import DIST_MODELS, LABELS, LONG_MEAN_MODELS, MEAN_MODELS, TRAIN_END, TRAIN_START
from market_features import index_series

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs" / "forecast"
RES_DIR = DOCS_DIR / "results"


def load_data() -> dict:
    """페이지에 넣을 데이터를 모읍니다."""
    summary = json.loads((RES_DIR / "test_summary.json").read_text(encoding="utf-8"))
    eda = json.loads((RES_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    hist = index_series("kospi_idx", "코스피", TRAIN_START, TRAIN_END)["close"]
    fixed = pd.read_csv(RES_DIR / "fixed_origin_forecast.csv")
    rec = pd.read_csv(RES_DIR / "test_rolling_records.csv")
    val = pd.read_csv(RES_DIR / "validation_performance.csv")
    test = pd.read_csv(RES_DIR / "test_rolling_performance.csv")
    dist = summary["spec"]["dist"]

    def perf_rows(perf: pd.DataFrame) -> dict:
        skill = perf[perf["dist"] == "const"].pivot(index="mean", columns="h", values="skill").reindex(MEAN_MODELS)
        cover = perf[(perf["mean"] == "zero") & perf["dist"].isin(DIST_MODELS)].pivot(index="dist", columns="h", values="coverage").reindex(DIST_MODELS)
        return {"skill": {m: [round(float(v), 2) for v in row] for m, row in skill.iterrows()},
                "coverage": {m: [round(float(v) * 100, 1) for v in row] for m, row in cover.iterrows()}}

    rolling = {}
    for h, g in rec.groupby("h"):
        rolling[int(h)] = {
            "date": g["target_date"].str.slice(0, 10).tolist(),
            "pred": g["close"].round(1).tolist(),
            "lo": (g["close"] * np.exp(g[f"lo_{dist}"])).round(1).tolist(),
            "hi": (g["close"] * np.exp(g[f"hi_{dist}"])).round(1).tolist(),
            "actual": (g["close"] * np.exp(g["actual"])).round(1).tolist(),
        }
    return {
        "summary": summary, "labels": LABELS, "means": LONG_MEAN_MODELS, "dists": DIST_MODELS,
        "eda": {"h1_return": eda["index"]["h1_return_pct"], "ann_vol": eda["index"]["ann_vol_pct"],
                "top2": eda["stocks"]["top2_contrib_pct"], "foreign": eda["investors"]["cum_net_trillion"]["외국인"]},
        "hist": {"date": [f"{d[:4]}-{d[4:6]}-{d[6:]}" for d in hist.index], "close": hist.round(1).tolist()},
        "fixed": {"date": fixed["date"].str.slice(0, 10).tolist(), "actual": fixed["actual"].round(1).tolist(),
                  "models": {f"{m}_{d}": {k: fixed[f"{m}_{d}_{k}"].round(2).tolist() for k in ("lo", "mid", "hi")}
                             for m in LONG_MEAN_MODELS for d in DIST_MODELS}},
        "rolling": rolling, "validation": perf_rows(val), "test": perf_rows(test),
    }


TEMPLATE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KOSPI 예측 대시보드</title>
<style>
  :root { --page:#f9f9f9; --surface:#fff; --ink:#191919; --ink2:#666; --grid:#e7e7e7; --axis:#c2c2c2;
          --s1:#257de0; --s2:#f47230; --s3:#00b894; --s4:#f2a600; --good:#006c10; --bad:#b3261e; --line:#e3e3e3; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--page); color:var(--ink); font-family:"Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif; font-size:14px; line-height:1.5; }
  header { background:var(--surface); border-bottom:1px solid var(--line); padding:18px 32px; display:flex; align-items:baseline; gap:16px; flex-wrap:wrap; }
  header h1 { font-size:20px; margin:0; }
  header span { color:var(--ink2); }
  main { max-width:1180px; margin:0 auto; padding:24px 32px 48px; display:grid; gap:20px; }
  .tiles { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; }
  .tile, .card { background:var(--surface); border:1px solid var(--line); border-radius:10px; }
  .tile { padding:14px 16px; }
  .tile .k { color:var(--ink2); font-size:12px; }
  .tile .v { font-size:24px; font-weight:700; margin:2px 0; font-variant-numeric:tabular-nums; }
  .tile .d { color:var(--ink2); font-size:12px; }
  .card { padding:18px 20px; }
  .card h2 { font-size:16px; margin:0 0 4px; }
  .card p.sub { margin:0 0 12px; color:var(--ink2); font-size:13px; }
  .controls { display:flex; gap:16px; flex-wrap:wrap; align-items:center; margin-bottom:8px; font-size:13px; }
  .controls label { color:var(--ink2); display:flex; align-items:center; gap:6px; }
  select { font:inherit; padding:5px 8px; border:1px solid var(--axis); border-radius:6px; background:#fff; color:var(--ink); }
  .legend { display:flex; gap:16px; flex-wrap:wrap; font-size:12px; color:var(--ink2); margin:4px 0 6px; }
  .legend i { display:inline-block; width:18px; height:3px; border-radius:2px; vertical-align:middle; margin-right:6px; }
  .legend i.band { height:10px; opacity:.25; }
  .chart { position:relative; }
  svg { display:block; width:100%; height:auto; }
  svg text { font-family:inherit; font-size:11px; fill:var(--ink2); }
  .tip { position:absolute; pointer-events:none; background:#fff; border:1px solid var(--axis); border-radius:8px; padding:8px 10px; font-size:12px;
         box-shadow:0 4px 14px rgba(0,0,0,.08); display:none; white-space:nowrap; font-variant-numeric:tabular-nums; }
  .tip b { display:block; margin-bottom:2px; }
  table { border-collapse:collapse; width:100%; font-size:13px; font-variant-numeric:tabular-nums; }
  th, td { padding:7px 10px; border-bottom:1px solid var(--line); text-align:right; }
  th { color:var(--ink2); font-weight:600; background:#fafafa; }
  th:first-child, td:first-child { text-align:left; }
  .pos { color:var(--good); } .neg { color:var(--bad); }
  .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:20px; }
  .note { color:var(--ink2); font-size:12px; }
  .pick { font-weight:700; }
  @media (max-width:900px) { .tiles { grid-template-columns:repeat(2,1fr); } .grid2 { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>KOSPI 예측 대시보드</h1>
  <span>학습 2026.01 ~ 06 · 예측 2026.07 ~ 11 · 확정 모델: 추세 없음 + EWMA 변동성</span>
</header>
<main>
  <section class="tiles" id="tiles"></section>

  <section class="card">
    <h2>6월 30일 고정 예측</h2>
    <p class="sub">6월 30일까지의 정보만으로 11월 30일까지를 한 번에 예측한 결과입니다. 모델을 바꿔 가며 비교할 수 있습니다.</p>
    <div class="controls">
      <label>평균 모델 <select id="selMean"></select></label>
      <label>분포 모델 <select id="selDist"></select></label>
      <label><input type="checkbox" id="chkActual" checked> 7~11월 실제값 표시</label>
    </div>
    <div class="legend">
      <span><i style="background:#191919"></i>실제 (1~6월)</span>
      <span><i style="background:var(--s1)"></i>예측값</span>
      <span><i class="band" style="background:var(--s1)"></i>80% 범위</span>
      <span id="lgActual"><i style="background:var(--s2)"></i>실제 (7~11월)</span>
    </div>
    <div class="chart" id="fanWrap"><svg id="fan" viewBox="0 0 1100 420" role="img" aria-label="6월 30일 고정 예측과 실제 KOSPI"></svg><div class="tip" id="fanTip"></div></div>
    <table id="monthTable" style="margin-top:12px"></table>
  </section>

  <section class="card">
    <h2>매일 갱신 예측</h2>
    <p class="sub">모수는 상반기로 학습한 값으로 고정하고, 그날까지의 자료를 넣어 며칠 뒤 지수의 80% 범위를 예측했습니다. 가로축은 예측 대상 날짜입니다.</p>
    <div class="controls">
      <label>예측 기간 <select id="selH"><option value="1">1거래일 뒤</option><option value="5">5거래일 뒤</option><option value="20" selected>20거래일 뒤</option></select></label>
      <span id="rollStat" class="note"></span>
    </div>
    <div class="legend">
      <span><i style="background:var(--s1)"></i>예측값 (예측 시점의 지수)</span>
      <span><i class="band" style="background:var(--s1)"></i>80% 범위</span>
      <span><i style="background:var(--s2)"></i>실제</span>
    </div>
    <div class="chart" id="rollWrap"><svg id="roll" viewBox="0 0 1100 340" role="img" aria-label="매일 갱신 예측과 실제 KOSPI"></svg><div class="tip" id="rollTip"></div></div>
  </section>

  <section class="grid2">
    <div class="card">
      <h2>랜덤워크 대비 예측력</h2>
      <p class="sub">1 - (모델 제곱오차 ÷ 랜덤워크 제곱오차). 0보다 크면 랜덤워크보다 낫습니다.</p>
      <table id="skillTable"></table>
    </div>
    <div class="card">
      <h2>80% 범위 적중률</h2>
      <p class="sub">평균 모델을 추세 없음으로 두었을 때, 실제값이 범위 안에 들어온 비율입니다. 목표는 80%입니다.</p>
      <table id="coverTable"></table>
    </div>
  </section>
  <p class="note">예측 방법을 연습·검증하기 위한 분석이며 투자 권유가 아닙니다. 데이터: KRX Open API, KRX 정보데이터시스템.</p>
</main>
<script>
const D = __DATA__;
const fmt = (v, d = 0) => v == null ? "-" : v.toLocaleString("ko-KR", { minimumFractionDigits: d, maximumFractionDigits: d });
const pct = (v, d = 1) => (v > 0 ? "+" : "") + v.toFixed(d) + "%";
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };

// ---- 요약 타일
(() => {
  const s = D.summary, f = s.fixed, last = f.months[f.months.length - 1];
  const inside = f.months.filter((m) => m.inside).length;
  const cov20 = D.test.coverage[s.spec.dist][2];
  const tiles = [
    ["6월 30일 종가", fmt(f.origin_close), "상반기 " + pct(D.eda.h1_return)],
    ["11월 말 예측", fmt(Math.floor(last.pred)), "범위 " + fmt(last.lo) + " ~ " + fmt(last.hi)],
    ["11월 말 실제", fmt(last.actual), "6월 말 대비 " + pct(s.test_actual.return_pct)],
    ["월말 범위 적중", inside + " / " + f.months.length, "실제값이 80% 범위 안"],
    ["20일 뒤 범위 적중률", cov20.toFixed(0) + "%", "매일 갱신, 목표 80%"],
  ];
  $("tiles").innerHTML = tiles.map(([k, v, d]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div><div class="d">${d}</div></div>`).join("");
})();

// ---- 공통 차트 그리기
function drawChart(svg, tip, wrap, cfg) {
  // cfg: {W,H, dates[], series:[{vals,color,width,dash}], band:{lo,hi,color}, split, rows(i)->html}
  svg.innerHTML = "";
  const W = cfg.W, H = cfg.H, m = { l: 62, r: 20, t: 14, b: 30 };
  const n = cfg.dates.length;
  const all = [];
  cfg.series.forEach((s) => s.vals.forEach((v) => v != null && all.push(v)));
  if (cfg.band) { cfg.band.lo.forEach((v) => v != null && all.push(v)); cfg.band.hi.forEach((v) => v != null && all.push(v)); }
  let lo = Math.min(...all), hi = Math.max(...all);
  const step = [250, 500, 1000, 2000, 2500, 5000].find((s) => (hi - lo) / s <= 7) || 5000;
  lo = Math.floor(lo / step) * step; hi = Math.ceil(hi / step) * step;
  const x = (i) => m.l + (W - m.l - m.r) * i / (n - 1);
  const y = (v) => m.t + (H - m.t - m.b) * (1 - (v - lo) / (hi - lo));
  for (let v = lo; v <= hi; v += step) {
    el("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "#e7e7e7", "stroke-width": 1 }, svg);
    el("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, svg).textContent = fmt(v);
  }
  let prev = "";
  cfg.dates.forEach((d, i) => { const mon = d.slice(0, 7); if (mon !== prev && (i > 0 || d.slice(8) <= "05")) { el("text", { x: x(i), y: H - 8, "text-anchor": "middle" }, svg).textContent = mon.slice(2).replace("-", "."); el("line", { x1: x(i), x2: x(i), y1: H - m.b, y2: H - m.b + 4, stroke: "#c2c2c2" }, svg); } prev = mon; });
  el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: "#c2c2c2" }, svg);
  if (cfg.split != null) {
    el("line", { x1: x(cfg.split), x2: x(cfg.split), y1: m.t, y2: H - m.b, stroke: "#c2c2c2", "stroke-dasharray": "4 4" }, svg);
    el("text", { x: x(cfg.split) + 6, y: m.t + 10 }, svg).textContent = "예측 시점 6/30";
  }
  const path = (vals) => { let d = "", pen = false; vals.forEach((v, i) => { if (v == null) { pen = false; return; } d += (pen ? "L" : "M") + x(i).toFixed(1) + " " + y(v).toFixed(1); pen = true; }); return d; };
  if (cfg.band) {
    const idx = cfg.band.lo.map((v, i) => v == null ? -1 : i).filter((i) => i >= 0);
    const d = "M" + idx.map((i) => x(i).toFixed(1) + " " + y(cfg.band.hi[i]).toFixed(1)).join("L") + "L" + idx.slice().reverse().map((i) => x(i).toFixed(1) + " " + y(cfg.band.lo[i]).toFixed(1)).join("L") + "Z";
    el("path", { d, fill: cfg.band.color, opacity: 0.18 }, svg);
  }
  cfg.series.forEach((s) => el("path", { d: path(s.vals), fill: "none", stroke: s.color, "stroke-width": s.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round", "stroke-dasharray": s.dash || "" }, svg));
  const cross = el("line", { y1: m.t, y2: H - m.b, stroke: "#666", "stroke-width": 1, visibility: "hidden" }, svg);
  const dots = cfg.series.map((s) => el("circle", { r: 4, fill: s.color, stroke: "#fff", "stroke-width": 2, visibility: "hidden" }, svg));
  const hit = el("rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b, fill: "transparent" }, svg);
  hit.onmousemove = (ev) => {
    const box = svg.getBoundingClientRect(), px = (ev.clientX - box.left) * W / box.width;
    const i = Math.max(0, Math.min(n - 1, Math.round((px - m.l) / (W - m.l - m.r) * (n - 1))));
    cross.setAttribute("x1", x(i)); cross.setAttribute("x2", x(i)); cross.setAttribute("visibility", "visible");
    cfg.series.forEach((s, k) => { const v = s.vals[i]; dots[k].setAttribute("visibility", v == null ? "hidden" : "visible"); if (v != null) { dots[k].setAttribute("cx", x(i)); dots[k].setAttribute("cy", y(v)); } });
    tip.innerHTML = cfg.rows(i); tip.style.display = "block";
    const wbox = wrap.getBoundingClientRect(); let left = ev.clientX - wbox.left + 14;
    if (left + tip.offsetWidth > wbox.width) left = ev.clientX - wbox.left - tip.offsetWidth - 14;
    tip.style.left = left + "px"; tip.style.top = Math.max(0, ev.clientY - wbox.top - 20) + "px";
  };
  hit.onmouseleave = () => { cross.setAttribute("visibility", "hidden"); dots.forEach((d) => d.setAttribute("visibility", "hidden")); tip.style.display = "none"; };
}

// ---- 고정 예측
const spec = D.summary.spec;
D.means.forEach((k) => $("selMean").add(new Option(D.labels[k] + (k === spec.mean ? " (확정)" : ""), k, false, k === spec.mean)));
D.dists.forEach((k) => $("selDist").add(new Option(D.labels[k] + (k === spec.dist ? " (확정)" : ""), k, false, k === spec.dist)));
function drawFan() {
  const key = $("selMean").value + "_" + $("selDist").value, mdl = D.fixed.models[key], show = $("chkActual").checked;
  const nH = D.hist.date.length, pad = new Array(nH - 1).fill(null), c0 = D.hist.close[nH - 1];
  const dates = D.hist.date.concat(D.fixed.date);
  const mid = pad.concat([c0], mdl.mid), lo = pad.concat([c0], mdl.lo), hi = pad.concat([c0], mdl.hi);
  const act = pad.concat([c0], D.fixed.actual), hist = D.hist.close.concat(new Array(D.fixed.date.length).fill(null));
  const series = [{ vals: hist, color: "#191919", width: 1.8 }, { vals: mid, color: "#257de0" }];
  if (show) series.push({ vals: act, color: "#f47230", width: 2.2 });
  $("lgActual").style.display = show ? "" : "none";
  drawChart($("fan"), $("fanTip"), $("fanWrap"), { W: 1100, H: 420, dates, series, band: { lo, hi, color: "#257de0" }, split: nH - 1,
    rows: (i) => i < nH ? `<b>${dates[i]}</b>실제 ${fmt(hist[i], 1)}` : `<b>${dates[i]}</b>예측 ${fmt(mid[i])}<br>80% 범위 ${fmt(lo[i])} ~ ${fmt(hi[i])}` + (show ? `<br>실제 ${fmt(act[i], 1)}` : "") });
  const rows = []; let prev = "";
  for (let i = D.fixed.date.length - 1; i >= 0; i--) { const mon = D.fixed.date[i].slice(0, 7); if (mon !== prev) { rows.unshift(i); prev = mon; } }
  $("monthTable").innerHTML = "<tr><th>월말</th><th>예측값</th><th>80% 범위</th>" + (show ? "<th>실제</th><th>오차</th><th>범위 안</th>" : "") + "</tr>" + rows.map((i) => {
    const a = D.fixed.actual[i], e = (mdl.mid[i] / a - 1) * 100, inside = a >= mdl.lo[i] && a <= mdl.hi[i];
    return `<tr><td>${D.fixed.date[i]}</td><td>${fmt(mdl.mid[i])}</td><td>${fmt(mdl.lo[i])} ~ ${fmt(mdl.hi[i])}</td>` + (show ? `<td>${fmt(a)}</td><td>${pct(e)}</td><td>${inside ? "○ 안" : "× 밖"}</td>` : "") + "</tr>";
  }).join("");
}
["selMean", "selDist", "chkActual"].forEach((id) => $(id).onchange = drawFan);
drawFan();

// ---- 매일 갱신 예측
function drawRoll() {
  const r = D.rolling[$("selH").value];
  const hit = r.actual.filter((a, i) => a >= r.lo[i] && a <= r.hi[i]).length;
  $("rollStat").textContent = `범위 적중 ${hit} / ${r.actual.length}일 (${(hit / r.actual.length * 100).toFixed(1)}%)`;
  drawChart($("roll"), $("rollTip"), $("rollWrap"), { W: 1100, H: 340, dates: r.date, band: { lo: r.lo, hi: r.hi, color: "#257de0" },
    series: [{ vals: r.pred, color: "#257de0" }, { vals: r.actual, color: "#f47230", width: 2.2 }],
    rows: (i) => `<b>${r.date[i]}</b>예측 ${fmt(r.pred[i])}<br>80% 범위 ${fmt(r.lo[i])} ~ ${fmt(r.hi[i])}<br>실제 ${fmt(r.actual[i], 1)}` });
}
$("selH").onchange = drawRoll;
drawRoll();

// ---- 성능 표
function perfTable(id, key, order, picked, cell) {
  const head = "<tr><th rowspan='2'>모델</th><th colspan='3'>검증 (4~6월)</th><th colspan='3'>시험 (7~11월)</th></tr><tr>" + "<th>1일</th><th>5일</th><th>20일</th>".repeat(2) + "</tr>";
  $(id).innerHTML = head + order.map((m) => `<tr><td class="${m === picked ? "pick" : ""}">${D.labels[m]}${m === picked ? " (확정)" : ""}</td>` +
    D.validation[key][m].concat(D.test[key][m]).map(cell).join("") + "</tr>").join("");
}
perfTable("skillTable", "skill", Object.keys(D.validation.skill), spec.mean, (v) => `<td class="${v > 0 ? "pos" : v < 0 ? "neg" : ""}">${v > 0 ? "+" : ""}${v.toFixed(2)}</td>`);
perfTable("coverTable", "coverage", D.dists, spec.dist, (v) => `<td>${v.toFixed(0)}%</td>`);
</script>
</body>
</html>
"""


def main() -> int:
    """dashboard.html 을 만듭니다."""
    data = load_data()
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    out = DOCS_DIR / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"저장: {out} ({len(html) / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

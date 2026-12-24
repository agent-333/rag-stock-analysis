"""웹 서비스 화면을 만듭니다. 팀 시안(홈, 지수·변동성 예측, 자금 흐름, 분석 리포트)의 구성을 따르고,
화면에 들어가는 숫자와 리포트 문장은 실제 분석·실험 결과 파일에서 가져옵니다.

실행: python backend/service_page.py
결과: docs/service/service_mock.html
먼저 analysis/run_all.py 와 kospi_forecast_agent/main.py --mode full 이 실행되어 있어야 합니다.
"""
from __future__ import annotations

import html as html_lib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from data_paths import BACKEND_DIR, PROCESSED_DIR
from eda_krx7 import TEMPLATE

AGENT_OUT = BACKEND_DIR / "kospi_forecast_agent" / "outputs" / "full"
PAGE = BACKEND_DIR.parent / "docs" / "service" / "service_mock.html"
SECTORS = ["전기전자", "화학", "제약", "금속", "기계·장비", "운송장비·부품", "유통", "음식료·담배", "건설", "운송·창고",
           "전기·가스", "통신", "증권", "보험", "일반서비스"]
FAMILY_NAMES = {"ridge": "팩터 회귀", "var": "통계 시계열", "naive": "기준선", "lgbm": "트리 기반 ML",
                "gnn": "그래프 신경망", "deep": "딥러닝 시계열", "chronos3": "사전학습", "timesfm": "사전학습", "ensemble": "온라인 결합"}
HN = 10  # 예측 기간 (거래일). load() 가 실험 설정에서 다시 읽습니다.
N_REPORTS = 3  # 리포트 목록에 넣는 최근 일일 리포트 수
SUBNAV = '''  <span class="name">4 · 서비스 화면</span>
  <span class="links"><span class="plain">아래 화면 안의 메뉴(홈, 지수·변동성 예측, 자금 흐름, 분석 리포트)를 눌러 보세요</span></span>'''
FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>화면 구성은 팀 시안(KOSPI 예측 웹 서비스 시안)을 따랐고, 숫자는 2번·3번 메뉴에서 만든 결과 파일의 값입니다.</li>
    <li>리포트 문장과 질문 답변은 결과 파일의 숫자를 정해진 문장 틀에 넣어 만든 것입니다. 아직 언어 모델(LLM)이나 문서 검색(RAG)은 연결되어 있지 않습니다.</li>
    <li>서버 없이 열리는 정적 화면입니다. 실제 서비스의 프런트엔드와 백엔드는 따로 만들어야 합니다.</li>
    <li>만든 방법: <code>python backend/service_page.py</code></li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''

# ---------- 색과 공통 모양 (시안과 같은 값) ----------
INK, MUTED, SOFT, LINE, BG = "#12161F", "#5B6472", "#3A4250", "#E1E4EA", "#F5F6F8"
ACCENT, UP, DOWN, WARM, COOL = "#4A32A8", "#C8233A", "#1F5FD1", "#D9622B", "#1F5FD1"
CARD = f"background: #FFFFFF; border: 1px solid {LINE}; border-radius: 14px; padding: 20px; display: flex; flex-direction: column; gap: 6px"
DARK_CARD = f"background: {INK}; color: #FFFFFF; border-radius: 14px; padding: 20px; display: flex; flex-direction: column; gap: 6px"
PANEL = f"background: #FFFFFF; border: 1px solid {LINE}; border-radius: 16px; padding: 22px 24px; display: flex; flex-direction: column"
CSS = """
*{box-sizing:border-box}
.app{background:#F5F6F8;color:#12161F;font-family:'IBM Plex Sans KR','Noto Sans KR',system-ui,sans-serif;font-size:14px;line-height:1.4;
  letter-spacing:0;font-variant-numeric:tabular-nums;text-align:left;border:1px solid #E1E4EA;border-radius:18px;overflow:hidden}
.app h1,.app h2,.app h3,.app p,.app figure,.app ul{margin:0}
.app button{font-family:inherit;color:inherit;cursor:pointer}
.app button:disabled{cursor:default}
.app button:focus-visible,.app input:focus-visible{outline:2px solid #4A32A8;outline-offset:2px}
.top{background:#FFFFFF;border-bottom:1px solid #E1E4EA}
.top>div{max-width:1280px;margin:0 auto;padding:0 32px;min-height:64px;display:flex;flex-wrap:wrap;align-items:center;gap:16px 32px}
.brand{font-size:18px;font-weight:700;border:none;background:none;padding:0}
.tabs{display:flex;flex-wrap:wrap;gap:4px;flex:1}
.tab{padding:10px 14px;border-radius:8px;font-size:14px;font-weight:500;border:none;background:none}
.tab:hover{color:#4A32A8}
.tab[aria-current=page]{background:#12161F;color:#FFFFFF;font-weight:600}
.screen{max-width:1280px;margin:0 auto;padding:36px 32px 56px;display:flex;flex-direction:column;gap:28px}
.screen[hidden]{display:none}
.t{width:100%;border-collapse:separate;border-spacing:0;font-size:14px}
.t th,.t td{padding:11px 14px;border-bottom:1px solid #E7E9EE;text-align:right;font-weight:400}
.t thead th{font-size:12px;font-weight:600;color:#5B6472;background:#F7F8FA}
.t tbody tr:last-child td,.t tbody tr:last-child th{border-bottom:none}
.t tr.on td,.t tr.on th{background:#F4F1FE}
.go{text-align:left;text-decoration:none;background:#FFFFFF;border:1px solid #E1E4EA;border-radius:16px;padding:24px;display:flex;flex-direction:column;gap:10px}
.go:hover{border-color:#4A32A8}
.btn{display:inline-flex;align-items:center;min-height:48px;padding:0 22px;border-radius:10px;font-size:15px;font-weight:600;border:1px solid #C9CED8;background:#FFFFFF}
.btn.pri{background:#12161F;color:#FFFFFF;border-color:#12161F}
.day{min-height:44px;border-radius:9px;border:1px solid #3A4250;font-size:14px;font-weight:600;background:transparent;color:#DDE1E8}
.day[aria-pressed=true]{background:#FFFFFF;color:#12161F}
.plot{position:absolute;top:0;bottom:0;right:0}
.plot svg{width:100%;height:100%;display:block}
.cross{position:absolute;top:0;bottom:0;width:1px;background:#9AA1AD;display:none;pointer-events:none}
.tip{position:absolute;top:6px;z-index:2;display:none;pointer-events:none;background:#12161F;color:#FFFFFF;border-radius:8px;padding:8px 10px;font-size:12px;line-height:1.6;white-space:nowrap}
.tip b{font-weight:600}
.rep{padding:10px 12px;border-radius:8px;font-size:14px;text-align:left;border:1px solid transparent;background:none;color:#3A4250}
.rep[aria-current=page]{background:#FFFFFF;border-color:#E1E4EA;font-weight:600;color:#12161F}
.rep:disabled{color:#9AA1AD}
.src{display:flex;flex-wrap:wrap;gap:6px;font-size:12px}
.src span{padding:3px 10px;border-radius:999px;background:#EEE9FD;color:#4A32A8}
.nosrc .src{display:none}
.pill{min-height:36px;padding:0 14px;border-radius:999px;border:1px solid #C9CED8;background:#FFFFFF;font-size:13px;font-weight:600}
.pill[aria-pressed=true]{background:#12161F;color:#FFFFFF}
.chip{min-height:36px;padding:0 12px;border-radius:999px;border:1px solid #C9CED8;background:#FFFFFF;font-size:12px}
.chip:hover{border-color:#4A32A8;color:#4A32A8}
.qa-q{align-self:flex-end;max-width:90%;padding:10px 14px;border-radius:14px 14px 4px 14px;background:#12161F;color:#FFFFFF;font-size:14px;line-height:1.55}
.qa-a{padding:12px 14px;border-radius:14px 14px 14px 4px;background:#F3F4F7;font-size:14px;line-height:1.65;display:flex;flex-direction:column;gap:8px}
.foot{font-size:12px;line-height:1.6;color:#5B6472;border-top:1px solid #E1E4EA;padding-top:18px}
"""
JS = """
(function () {
  var host = document.querySelector('[data-svc-host]'), tpl = document.querySelector('template[data-svc-tpl]');
  if (!host || !tpl || host.shadowRoot) return;
  var root = host.attachShadow({ mode: 'open' });
  root.appendChild(tpl.content.cloneNode(true));
  var DATA = JSON.parse(root.querySelector('[data-svc-data]').textContent);
  var all = function (q) { return Array.prototype.slice.call(root.querySelectorAll(q)); };

  // 1) 화면 전환
  function go(name) {
    all('[data-screen]').forEach(function (s) { s.hidden = s.getAttribute('data-screen') !== name; });
    all('.tab').forEach(function (t) {
      if (t.getAttribute('data-go') === name) t.setAttribute('aria-current', 'page'); else t.removeAttribute('aria-current');
    });
    var top = host.getBoundingClientRect().top;
    if (top < 0) window.scrollTo(0, window.scrollY + top - 110);
  }
  all('[data-go]').forEach(function (b) { b.addEventListener('click', function () { go(b.getAttribute('data-go')); }); });

  // 2) 예측일 고르기
  function pick(h) {
    var f = DATA.days[h - 1];
    all('.day').forEach(function (b) { b.setAttribute('aria-pressed', b.getAttribute('data-h') === String(h) ? 'true' : 'false'); });
    all('[data-f]').forEach(function (el) { el.textContent = f[el.getAttribute('data-f')]; });
    all('[data-row]').forEach(function (r) { r.classList.toggle('on', r.getAttribute('data-row') === String(h)); });
  }
  all('.day').forEach(function (b) { b.addEventListener('click', function () { pick(+b.getAttribute('data-h')); }); });
  pick(DATA.days.length);

  // 3) 리포트 고르기, 근거 표시, 질문
  var article = root.querySelector('[data-article]'), log = root.querySelector('[data-qa-log]'), chips = root.querySelector('[data-qa-chips]');
  var current = 0;
  function answer(q, a, src) {
    log.textContent = '';
    var qe = document.createElement('span'); qe.className = 'qa-q'; qe.textContent = q; log.appendChild(qe);
    var ae = document.createElement('div'); ae.className = 'qa-a';
    a.forEach(function (line) { var s = document.createElement('span'); s.textContent = line; ae.appendChild(s); });
    if (src && src.length) {
      var se = document.createElement('span'); se.className = 'src';
      src.forEach(function (x) { var c = document.createElement('span'); c.textContent = x; se.appendChild(c); });
      ae.appendChild(se);
    }
    log.appendChild(ae);
  }
  function showReport(i) {
    current = i;
    var r = DATA.reports[i];
    article.innerHTML = r.html;
    all('.rep[data-rep]').forEach(function (b) {
      if (+b.getAttribute('data-rep') === i) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
    });
    chips.textContent = '';
    r.qa.forEach(function (x, k) {
      var b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.textContent = x.q;
      b.addEventListener('click', function () { answer(x.q, x.a, x.src); });
      chips.appendChild(b);
    });
    answer(r.qa[0].q, r.qa[0].a, r.qa[0].src);
    var t = article.querySelector('[data-src-toggle]');
    t.addEventListener('click', function () {
      var off = article.classList.toggle('nosrc');
      t.setAttribute('aria-pressed', off ? 'false' : 'true');
      t.textContent = off ? '근거 보기' : '근거 숨기기';
    });
  }
  all('.rep[data-rep]').forEach(function (b) { b.addEventListener('click', function () { showReport(+b.getAttribute('data-rep')); }); });
  showReport(0);
  var form = root.querySelector('[data-qa-form]');
  form.addEventListener('submit', function (e) {
    e.preventDefault();
    var input = form.querySelector('input'), q = input.value.trim();
    if (!q) return;
    answer(q, ['이 화면은 서버가 없는 시안이라, 아래에 준비된 질문 네 개만 답할 수 있습니다.',
      '실제 서비스에서는 이 날짜의 결과 파일과 분석 문서에서 답을 찾아 근거와 함께 보여 줄 계획입니다.'], []);
    input.value = '';
  });

  // 4) 선 차트 위에 마우스를 올리면 값 보기
  all('[data-chart]').forEach(function (el) {
    var c = DATA.charts[el.getAttribute('data-chart')], n = c.x.length;
    var cross = document.createElement('div'); cross.className = 'cross';
    var tip = document.createElement('div'); tip.className = 'tip';
    el.appendChild(cross); el.appendChild(tip);
    el.addEventListener('pointermove', function (e) {
      var r = el.getBoundingClientRect();
      var i = Math.max(0, Math.min(n - 1, Math.round((e.clientX - r.left) / r.width * (n - 1))));
      var x = i / (n - 1) * r.width;
      cross.style.left = x + 'px'; cross.style.display = 'block';
      tip.textContent = '';
      var d = document.createElement('b'); d.textContent = c.x[i]; tip.appendChild(d);
      c.s.forEach(function (s) {
        if (s.v[i] === null) return;
        var row = document.createElement('div');
        row.textContent = s.n + ' ' + s.v[i].toLocaleString('ko-KR', { minimumFractionDigits: c.d, maximumFractionDigits: c.d }) + (c.u || '');
        tip.appendChild(row);
      });
      tip.style.display = 'block';
      if (x > r.width / 2) { tip.style.left = 'auto'; tip.style.right = (r.width - x + 10) + 'px'; }
      else { tip.style.right = 'auto'; tip.style.left = (x + 10) + 'px'; }
    });
    el.addEventListener('pointerleave', function () { cross.style.display = 'none'; tip.style.display = 'none'; });
  });
})();
"""


# ---------- 작은 도구 ----------
def esc(text: object) -> str:
    return html_lib.escape(str(text), quote=True)


def sgn(v: float, dec: int = 1, unit: str = "%") -> str:
    """부호를 붙인 숫자. 음수는 긴 빼기 기호(−)로 적습니다."""
    return f"{v:+,.{dec}f}{unit}".replace("-", "−")


def md(d: pd.Timestamp) -> str:
    return f"{d.month}월 {d.day}일"


def ymd_kr(d: pd.Timestamp) -> str:
    return f"{d.year}년 {d.month}월 {d.day}일"


def color(v: float) -> str:
    """오르면 빨강, 내리면 파랑 (한국 시장 표기)."""
    return UP if v > 0 else DOWN if v < 0 else INK


def nums(s: pd.Series, dec: int) -> list:
    return [None if pd.isna(v) else round(float(v), dec) for v in s]


def path(values: list, w: float, h: float, lo: float, hi: float, x0: int = 0, n: int | None = None) -> str:
    """값 목록을 SVG 선 좌표로 바꿉니다. x0 은 첫 값의 위치, n 은 가로 칸 수."""
    n = n or len(values)
    pts = [f"{(x0 + i) / (n - 1) * w:.1f},{(hi - v) / (hi - lo) * h:.1f}" for i, v in enumerate(values) if v is not None]
    return "M" + " L".join(pts)


def nice_ticks(lo: float, hi: float, count: int = 4, cover: bool = False) -> list[float]:
    """축 눈금: 보기 좋은 간격(1, 2, 2.5, 5 × 10ⁿ)으로 고릅니다. cover 이면 눈금이 값의 범위를 모두 덮습니다."""
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = (math.floor if cover else math.ceil)(lo / step) * step
    last = math.ceil(hi / step) * step if cover else hi
    return [round(first + i * step, 10) for i in range(int(round((last - first) / step + 1e-9)) + 1) if first + i * step <= last + 1e-9]


def line_chart(key: str, series: list[tuple[list, str, float, str]], lo: float, hi: float, ticks: list[float], height: int,
               pad: int, label: str, tick_fmt: str = "{:,.0f}", extra: str = "", zero: float | None = None) -> str:
    """선 차트 한 장. series = [(값, 색, 굵기, 점선 모양)]. 축 글자는 HTML로, 선은 SVG로 그립니다."""
    w, h = 800, 300
    y = lambda v: (hi - v) / (hi - lo) * h  # noqa: E731
    grid = "".join(f'<line x1="0" y1="{y(t):.1f}" x2="{w}" y2="{y(t):.1f}"></line>' for t in ticks if t != zero)
    zero_line = (f'<line x1="0" y1="{y(zero):.1f}" x2="{w}" y2="{y(zero):.1f}" stroke="{INK}" stroke-width="1" '
                 'vector-effect="non-scaling-stroke"></line>') if zero is not None else ""
    lines = "".join(
        f'<path d="{path(v, w, h, lo, hi)}" fill="none" stroke="{c}" stroke-width="{sw}" '
        f'{f"stroke-dasharray=\"{dash}\" " if dash else ""}vector-effect="non-scaling-stroke"></path>' for v, c, sw, dash in series)
    labels = "".join(
        f'<span style="position: absolute; left: 0; top: {y(t) / h * 100:.1f}%; transform: translateY(-50%); font-size: 11px; '
        f'color: {INK if t == zero else MUTED}; font-weight: {600 if t == zero else 400}">{tick_fmt.format(t).replace("-", "−")}</span>'
        for t in ticks)
    return (f'<div style="position: relative; height: {height}px">{labels}'
            f'<div class="plot" data-chart="{key}" style="left: {pad}px">'
            f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" aria-label="{esc(label)}">'
            f'<g stroke="#E7E9EE" stroke-width="1" vector-effect="non-scaling-stroke">{grid}</g>{extra}{zero_line}{lines}</svg></div></div>')


def x_labels(labels: list[str], pad: int, bold: int | None = None) -> str:
    spans = "".join(f'<span{f" style=\"color: {INK}; font-weight: 600\"" if i == bold else ""}>{t}</span>' for i, t in enumerate(labels))
    return f'<div style="display: flex; justify-content: space-between; padding-left: {pad}px; font-size: 11px; color: {MUTED}">{spans}</div>'


def legend(items: list[tuple[str, str]]) -> str:
    """items = [(이름, 표식 모양 CSS)]."""
    return ('<span style="display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: #3A4250">'
            + "".join(f'<span style="display: flex; align-items: center; gap: 6px"><span style="{css}"></span>{name}</span>' for name, css in items)
            + '</span>')


def card(title: str, value: str, note: str, dark: bool = False, value_color: str = "", tag: str = "h2", size: int = 30) -> str:
    c_title, c_note = ("#C3C8D2", "#DDE1E8") if dark else (MUTED, SOFT)
    vc = f"; color: {value_color}" if value_color else ""
    return (f'<article style="{DARK_CARD if dark else CARD}"><{tag} style="font-size: 13px; font-weight: 600; color: {c_title}">{title}</{tag}>'
            f'<p style="font-size: {size}px; font-weight: 700{vc}">{value}</p><p style="font-size: 13px; color: {c_note}">{note}</p></article>')


def bar_rows(rows: list[tuple[str, float]], lim: float, fmt, diverging: bool, height: int = 14, value_w: int = 48) -> str:
    """가로 막대 목록. diverging 이면 가운데 0을 기준으로 주황(+)과 파랑(−)."""
    out = []
    for name, v in rows:
        if diverging:
            w = min(abs(v) / lim * 50, 50)
            bar = (f'<span style="flex: 1; position: relative; height: {height}px">'
                   f'<span style="position: absolute; left: 50%; top: -3px; width: 1px; height: {height + 6}px; background: #C9CED8"></span>'
                   f'<span style="position: absolute; top: 0; height: {height}px; border-radius: 3px; left: {50 if v >= 0 else 50 - w:.2f}%; '
                   f'width: {w:.2f}%; background: {WARM if v >= 0 else COOL}"></span></span>')
        else:
            bar = (f'<span style="flex: 1; height: {height}px; display: flex; background: #F1F2F5; border-radius: 3px">'
                   f'<span style="border-radius: 3px; background: {INK}; width: {min(v / lim * 100, 100):.2f}%"></span></span>')
        out.append(f'<div style="display: flex; align-items: center; gap: 10px; font-size: 13px"><span style="width: 104px; flex-shrink: 0">{name}</span>'
                   f'{bar}<span style="width: {value_w}px; text-align: right; font-weight: 600">{fmt(v)}</span></div>')
    return "".join(out)


def src(*names: str) -> str:
    return '<p class="src">' + "".join(f"<span>{n}</span>" for n in names) + "</p>"


# ---------- 자료 읽기 ----------
@dataclass
class Store:
    """결과 파일을 한 번만 읽어 담아 둡니다."""
    top: pd.Series            # 서비스에 쓰는 모델 (리더보드 1위)
    board: pd.DataFrame
    by_h: pd.DataFrame
    pred: pd.DataFrame        # 서비스 모델의 예측만 (평가 구간 + 그 뒤 최신 날짜까지)
    test: pd.DataFrame        # 그중 평가 구간만 (검증 성적 계산용)
    imp_of: pd.Series         # 변수 영향력을 읽을 실험 (앙상블이면 가중치가 가장 큰 실험)
    xai: pd.DataFrame
    labels: dict
    stats: pd.DataFrame
    exp: dict                 # 실험 요약 (실험 수 등)
    summary: dict             # 관계 분석 요약
    daily: pd.DataFrame       # KOSPI 일별 정리본 (투자자, PER 등)
    close: pd.Series
    risk: pd.DataFrame
    fidx: pd.DataFrame
    breadth: pd.DataFrame
    regime: pd.Series
    market: pd.DataFrame
    flow: pd.DataFrame
    conn: pd.DataFrame
    pairs: pd.DataFrame
    rolling: pd.DataFrame


def load() -> Store:
    board = pd.read_csv(AGENT_OUT / "leaderboard.csv")
    top = board[board.family != "naive"].iloc[0]
    pred = pd.read_parquet(AGENT_OUT / "predictions.parquet")
    pred = pred[(pred.family == top.family) & (pred.lookback == top.lookback) & (pred.feature_set == top.feature_set) & ~pred.warmup]
    exp = json.loads((AGENT_OUT / "summary.json").read_text(encoding="utf-8"))
    global HN
    HN = int(exp["config"]["horizon"])
    imp_of = top
    if top.family == "ensemble":  # 앙상블은 변수 영향력을 직접 계산하지 않으므로, 가중치가 가장 큰 실험의 것을 보여 줍니다.
        w = pd.read_csv(AGENT_OUT / "ensemble_weights.csv")
        w = w[w.family != "naive"].groupby(["family", "model", "lookback", "feature_set"]).weight.mean().sort_values(ascending=False)
        imp_of = pd.Series(dict(zip(["family", "model", "lookback", "feature_set"], w.index[0])))
    return Store(
        top=top, board=board, by_h=pd.read_csv(AGENT_OUT / "leaderboard_by_horizon.csv"), pred=pred,
        test=pred[~pred.holdout] if "holdout" in pred else pred, imp_of=imp_of,
        xai=pd.read_csv(AGENT_OUT / "xai_importance.csv"), stats=pd.read_csv(AGENT_OUT / "feature_stats.csv").set_index("feature"),
        exp=exp, labels=exp["feature_labels"],
        summary=json.loads((PROCESSED_DIR / "analysis_summary.json").read_text(encoding="utf-8")),
        daily=pd.read_csv(PROCESSED_DIR / "kospi_daily_2016_2026.csv", parse_dates=["date"]).set_index("date"),
        close=pd.read_parquet(PROCESSED_DIR / "index_close_wide.parquet")["코스피"],
        risk=pd.read_parquet(PROCESSED_DIR / "features_risk.parquet"),
        fidx=pd.read_parquet(PROCESSED_DIR / "features_index.parquet"),
        breadth=pd.read_parquet(PROCESSED_DIR / "features_breadth.parquet"),
        regime=pd.read_parquet(PROCESSED_DIR / "analysis_regime.parquet").set_index("date").p_high_filtered,
        market=pd.read_parquet(PROCESSED_DIR / "features_market.parquet").set_index("date"),
        flow=pd.read_parquet(PROCESSED_DIR / "features_flow.parquet"),
        conn=pd.read_parquet(PROCESSED_DIR / "analysis_connectedness_summary.parquet").set_index("name"),
        pairs=pd.read_parquet(PROCESSED_DIR / "analysis_connectedness_pairs.parquet"),
        rolling=pd.read_parquet(PROCESSED_DIR / "analysis_connectedness_rolling.parquet").set_index("date"),
    )


def metrics(s: Store, t: pd.Timestamp) -> dict:
    """기준일 t 의 화면 값. t 까지의 자료만 씁니다."""
    close = s.close.loc[:t]
    base, prev = float(close.iloc[-1]), float(close.iloc[-2])
    fc = s.pred[s.pred.origin == t].sort_values("h")
    ahead = list(s.close.loc[t:].index[1:len(fc) + 1])   # 자료에 있는 다음 거래일들
    ahead += list(pd.bdate_range((ahead[-1] if ahead else t) + pd.Timedelta(days=1), periods=len(fc) - len(ahead)))  # 없으면 평일로 채움
    days = [{"h": int(r.h), "date": ahead[int(r.h) - 1], "mid": float(r.q50), "chg": (r.q50 / base - 1) * 100,
             "lo80": float(r.q10), "hi80": float(r.q90), "lo90": float(r.q05), "hi90": float(r.q95),
             "width": (r.q95 - r.q05) / base * 100} for r in fc.itertuples()]
    kb = s.breadth[s.breadth.market == "KOSPI"].set_index("date").loc[t]
    kr = s.risk[s.risk.name == "코스피"].set_index("date").loc[:t]
    garch, rv20 = float(kr.garch_vol.iloc[-1]) * 100, float(kr.rv20.iloc[-1]) * 100
    daily = s.daily.loc[:t]
    inv = daily[["foreign_net", "inst_net", "indiv_net"]] / 1e12  # 조 원
    f20 = inv.foreign_net.rolling(20).sum()
    sign_now = f20.iloc[-1] < 0
    flipped = f20[(f20 < 0) != sign_now]
    since = f20.loc[flipped.index[-1]:].index[1] if len(flipped) else f20.dropna().index[0]
    f = s.flow[s.flow.date <= t]
    share = (f.pivot(index="date", columns="sector", values="value_share").iloc[-20:].mean() * 100).sort_values(ascending=False)
    vs20 = (f[f.date == t].set_index("sector").value_share_vs20 * 100).sort_values(ascending=False)
    ra = s.market.risk_appetite.loc[:t]
    rs = (s.fidx[(s.fidx.date == t) & s.fidx.name.isin(SECTORS)].set_index("name").rs20 * 100).sort_values(ascending=False)
    beta = s.risk[(s.risk.date == t) & s.risk.name.isin(SECTORS)].set_index("name").beta60.sort_values(ascending=False)
    roll = s.rolling.total.loc[:t]
    return {
        "t": t, "base": base, "chg": (base / prev - 1) * 100, "close": close, "days": days, "d1": days[0], "d7": days[-1],
        "adv": float(kb.adv_ratio) * 100, "above": float(kb.above_ma20_ratio) * 100, "top10": float(kb.top10_share) * 100,
        "garch": garch, "rv20": rv20, "garch_s": kr.garch_vol * 100, "rv_s": kr.rv20 * 100,
        "move": garch / math.sqrt(252), "p_high": float(s.regime.loc[t]) * 100, "regime": s.regime.loc[:t] * 100,
        "inv20": inv.iloc[-20:].sum(), "inv_all": inv.sum(), "sell_days": int((inv.foreign_net.iloc[-20:] < 0).sum()), "since": since,
        "corr0": inv.corrwith(daily.ret), "corr1": inv.corrwith(daily.ret.shift(-1)),
        "share": share, "vs20": vs20, "ra": ra, "rs": rs, "beta": beta, "roll": roll,
        "per": float(daily.per.iloc[-1]), "per_med": float(daily.per.median()),
    }


# ---------- 화면 1: 홈 ----------
def home_screen(s: Store, m: dict, v: dict) -> str:
    d1, d7, top = m["d1"], m["d7"], s.top
    hist = m["close"].iloc[-120:]
    lo, hi = float(hist.min()), float(hist.max())
    spark = path(nums(hist, 2), 400, 80, lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.08)
    wide = d7["lo80"] < m["base"] < d7["hi80"]
    tail = (f'다만 80% 구간({d7["lo80"]:,.0f} ~ {d7["hi80"]:,.0f})이 오늘 종가를 포함할 만큼 넓고 고변동성 국면 확률이 {m["p_high"]:.0f}%라, '
            '방향보다 <b>흔들림의 크기</b>를 먼저 보셔야 하는 시점입니다.' if wide and m["p_high"] > 50 else
            f'80% 구간은 {d7["lo80"]:,.0f} ~ {d7["hi80"]:,.0f}, 고변동성 국면 확률은 {m["p_high"]:.0f}%입니다.')
    arrow = "▲" if m["chg"] > 0 else "▼" if m["chg"] < 0 else "–"
    hero = f'''
<section aria-label="오늘의 지수" style="display: flex; flex-wrap: wrap; gap: 32px; align-items: stretch">
<div style="flex: 1 1 520px; min-width: 0; display: flex; flex-direction: column; gap: 14px; justify-content: center">
<p style="font-size: 14px; font-weight: 600; color: {ACCENT}">오늘의 KOSPI</p>
<div style="display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px 20px">
<h1 style="font-size: 64px; font-weight: 700; letter-spacing: -0.02em; line-height: 1">{m["base"]:,.2f}</h1>
<span style="font-size: 24px; font-weight: 700; color: {color(m["chg"])}">{arrow} {sgn(m["chg"], 2)}</span>
</div>
<p style="font-size: 17px; line-height: 1.6; color: {SOFT}; max-width: 600px">모델이 본 §H§거래일 뒤 중앙값은 <b>{d7["mid"]:,.0f} ({sgn(d7["chg"], 2)})</b>입니다. {tail}</p>
<div style="display: flex; flex-wrap: wrap; gap: 12px; margin-top: 6px">
<button type="button" class="btn pri" data-go="forecast">예측 자세히 보기</button>
<button type="button" class="btn" data-go="report">오늘의 리포트</button>
</div>
</div>
<figure style="flex: 1 1 460px; min-width: 0; {PANEL}; padding: 20px 22px; gap: 10px">
<figcaption style="display: flex; justify-content: space-between; font-size: 13px; color: {MUTED}"><span style="font-weight: 600; color: {INK}">최근 120거래일</span><span>{hist.index[0]:%Y-%m-%d} ~ {hist.index[-1]:%m-%d}</span></figcaption>
<div style="position: relative; height: 170px"><div class="plot" data-chart="home" style="left: 0">
<svg viewBox="0 0 400 80" preserveAspectRatio="none" role="img" aria-label="KOSPI 최근 120거래일 종가 추이: 고점 {hi:,.0f}, 저점 {lo:,.0f}, 기준일 {m["base"]:,.0f}">
<path d="{spark}" fill="none" stroke="{INK}" stroke-width="2" vector-effect="non-scaling-stroke"></path></svg></div></div>
<div style="display: flex; justify-content: space-between; font-size: 12px; color: {MUTED}"><span>고점 {hi:,.0f} ({hist.idxmax().month}/{hist.idxmax().day})</span><span>저점 {lo:,.0f} ({hist.idxmin().month}/{hist.idxmin().day})</span></div>
</figure>
</section>'''
    v["charts"]["home"] = {"x": [f"{d:%Y-%m-%d}" for d in hist.index], "d": 2, "s": [{"n": "KOSPI 종가", "v": nums(hist, 2)}]}
    risk_word = "높음" if m["p_high"] > 50 else "보통"
    cards = (
        '<section aria-label="핵심 지표" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(260px, 100%), 1fr)); gap: 16px">'
        + card("내일(D+1) 예측 중앙값", f'{d1["mid"]:,.0f}', f'{sgn(d1["chg"], 2)} · 80% 구간 {d1["lo80"]:,.0f} ~ {d1["hi80"]:,.0f}', value_color=ACCENT)
        + card("§H§거래일 뒤(D+§H§) 예측 중앙값", f'{d7["mid"]:,.0f}', f'{sgn(d7["chg"], 2)} · 80% 구간 {d7["lo80"]:,.0f} ~ {d7["hi80"]:,.0f}', value_color=ACCENT)
        + card("시장 위험 수준", risk_word, f'고변동성 국면 확률 {m["p_high"]:.0f}% · 예상 변동성 연 {m["garch"]:.0f}%', dark=True,
               value_color="#FFB27A" if risk_word == "높음" else "")
        + card("오늘 오른 종목 비율", f'{m["adv"]:.0f}%', f'20일 평균 위에 있는 종목은 {m["above"]:.0f}%')
        + '</section>')

    def go_card(name: str, eyebrow: str, title: str, text: str, link: str) -> str:
        return (f'<button type="button" class="go" data-go="{name}"><span style="font-size: 13px; font-weight: 600; color: {ACCENT}">{eyebrow}</span>'
                f'<span style="font-size: 20px; font-weight: 700">{title}</span><span style="font-size: 14px; line-height: 1.55; color: {SOFT}">{text}</span>'
                f'<span style="font-size: 13px; font-weight: 600; margin-top: 4px">{link} →</span></button>')

    f20 = m["inv20"].foreign_net
    nav = ('<section aria-label="화면 이동" style="display: flex; flex-direction: column; gap: 16px"><h2 style="font-size: 22px; font-weight: 700">무엇을 보시겠어요?</h2>'
           '<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(340px, 100%), 1fr)); gap: 16px">'
           + go_card("forecast", "지수·변동성 예측", "앞으로 §H§거래일, 어디까지 움직일 수 있나",
                     "D+1 ~ D+§H§ 예측 중앙값과 80·90% 구간, GARCH 예상 변동성, 고변동성 국면 확률", "예측 화면으로")
           + go_card("flow", "자금 흐름", "거래는 어디에 몰리고, 누가 사고 있나",
                     f'{m["share"].index[0]} 거래대금 비중 {m["share"].iloc[0]:.1f}%, 외국인 최근 20일 {abs(f20):.1f}조 원 '
                     f'{"순매도" if f20 < 0 else "순매수"}, 위험선호 지표 {sgn(float(m["ra"].iloc[-1]), 2, "")}', "자금 흐름으로")
           + go_card("report", "분석 리포트", "숫자를 문장으로, 근거와 함께",
                     "매일 장 마감 후 결과 파일에서 자동으로 쓰는 리포트. 문장마다 근거 데이터가 붙습니다.", "리포트 읽기")
           + '</div></section>')

    def fact(value: str, text: str) -> str:
        return (f'<div style="display: flex; flex-direction: column; gap: 4px"><span style="font-size: 26px; font-weight: 700">{value}</span>'
                f'<span style="font-size: 13px; line-height: 1.5; color: {SOFT}">{text}</span></div>')

    trust = (f'<section aria-label="예측 검증 성적" style="{PANEL}; padding: 24px 28px; gap: 16px">'
             '<div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px">'
             '<h2 style="font-size: 18px; font-weight: 700">이 예측, 얼마나 믿을 수 있나</h2>'
             f'<span style="font-size: 13px; color: {MUTED}">{v["model_label"]} · 최근 {v["n_test"]}거래일 하루씩 전진 검증</span></div>'
             '<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr)); gap: 20px">'
             + fact(f"{top.MASE:.3f}", f"랜덤워크 대비 오차 비율(MASE). 1보다 작아야 랜덤워크보다 정확합니다. " + (f"랜덤워크보다 오차가 {(1 - top.MASE) * 100:.1f}% 작습니다." if top.MASE < 1 else f"랜덤워크보다 오차가 {(top.MASE - 1) * 100:.1f}% 큽니다."))
             + fact(f"{top.PICP90 * 100:.1f}%", "90% 구간에 실제값이 들어온 비율. 목표는 90%입니다.")
             + fact(f"{top.DA * 100:.1f}%", f'방향 적중률. 같은 기간 실제 상승 비율이 {v["up_share"]:.1f}%라 그만큼 감안해 보셔야 합니다.')
             + fact(f'{v["n_beat"]} / {v["n_exp"]}', f'실험 {v["n_exp"]}개 중 랜덤워크를 이긴 수. 그래서 점이 아니라 구간으로 보여 드립니다.')
             + '</div></section>')
    foot = (f'<footer class="foot" style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px">'
            f'<span>데이터: KRX Open API(지수·종목 시세, 채권·변동성 지수), KRX 정보데이터시스템(투자자별 순매수, PER·PBR, 외국인 보유, 공매도) · '
            f'{s.close.index[0]:%Y-%m-%d} ~ {s.close.index[-1]:%Y-%m-%d}</span><span>분석 연습용 자료이며 투자 권유가 아닙니다.</span></footer>')
    return f'<main class="screen" data-screen="home" style="padding-top: 40px; gap: 32px">{hero}{cards}{nav}{trust}{foot}</main>'


# ---------- 화면 2: 지수·변동성 예측 ----------
def forecast_screen(s: Store, m: dict, v: dict) -> str:
    t, base, days, top = m["t"], m["base"], m["days"], s.top
    hist = m["close"].iloc[-40:]
    n_h, n = len(hist), len(hist) + len(days)
    lows, highs = [d["lo90"] for d in days], [d["hi90"] for d in days]
    lo_v, hi_v = min(float(hist.min()), min(lows)), max(float(hist.max()), max(highs))
    ticks = nice_ticks(lo_v, hi_v, cover=True)
    lo, hi = ticks[0] - (ticks[-1] - ticks[0]) * 0.03, ticks[-1] + (ticks[-1] - ticks[0]) * 0.03
    w, h = 800, 300
    x = lambda i: i / (n - 1) * w  # noqa: E731
    y = lambda val: (hi - val) / (hi - lo) * h  # noqa: E731
    upper = [(n_h - 1, base)] + [(n_h + i, hv) for i, hv in enumerate(highs)]
    lower = [(n_h - 1, base)] + [(n_h + i, lv) for i, lv in enumerate(lows)]
    band = "M" + " L".join(f"{x(i):.1f},{y(val):.1f}" for i, val in upper + lower[::-1]) + " Z"
    extra = (f'<path d="{band}" fill="#E4DCFB"></path><line x1="{x(n_h - 1):.1f}" y1="0" x2="{x(n_h - 1):.1f}" y2="{h}" stroke="#9AA1AD" '
             'stroke-dasharray="4 4" vector-effect="non-scaling-stroke"></line>')
    actual = nums(hist, 2) + [None] * len(days)
    median = [None] * (n_h - 1) + [round(base, 2)] + [round(d["mid"], 0) for d in days]
    chart = line_chart("fan", [(actual, INK, 2, ""), (median, "#6B4FD8", 2.5, "6 4")], lo, hi, ticks, 340, 48,
                       f'KOSPI 최근 40거래일은 {hist.iloc[0]:,.0f}에서 {base:,.0f}. §H§거래일 뒤 예측 중앙값은 {days[-1]["mid"]:,.0f}, '
                       f'90% 구간은 {days[-1]["lo90"]:,.0f}에서 {days[-1]["hi90"]:,.0f}', extra=extra)
    v["charts"]["fan"] = {"x": [f"{d:%Y-%m-%d}" for d in hist.index] + [f'{d["date"]:%Y-%m-%d}' for d in days], "d": 0, "s": [
        {"n": "실제 종가", "v": actual}, {"n": "예측 중앙값", "v": [None] * n_h + median[n_h:]},
        {"n": "90% 구간 상한", "v": [None] * n_h + [round(a) for a in highs]}, {"n": "90% 구간 하한", "v": [None] * n_h + [round(a) for a in lows]}]}
    # 가로축 글자: 처음, 중간 두 곳, 기준일, 마지막 예측일
    marks = [0, n_h // 3, n_h * 2 // 3]
    xl = (f'<div style="position: relative; height: 16px; margin-left: 48px; font-size: 11px; color: {MUTED}">'
          + "".join(f'<span style="position: absolute; left: {x(i) / w * 100:.1f}%; transform: translateX({0 if i == 0 else -50}%)">{md(hist.index[i])}</span>' for i in marks)
          + f'<span style="position: absolute; left: {x(n_h - 1) / w * 100:.1f}%; transform: translateX(-50%); color: {INK}; font-weight: 600; white-space: nowrap">{md(t)} (기준일)</span>'
          + f'<span style="position: absolute; right: 0">{md(days[-1]["date"])}</span></div>')
    fig_fan = (f'<figure style="flex: 999 1 620px; min-width: 0; {PANEL}; gap: 14px">'
               '<figcaption style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px"><span style="font-size: 16px; font-weight: 700">최근 40거래일과 §H§거래일 예측</span>'
               + legend([("실제 종가", f"width: 16px; height: 2px; background: {INK}"), ("예측 중앙값", "width: 16px; height: 0; border-top: 2px dashed #6B4FD8"),
                         ("90% 구간", "width: 14px; height: 10px; background: #E4DCFB; border-radius: 2px")])
               + f'</figcaption>{chart}{xl}</figure>')
    v["days"] = [{"h": f'D+{d["h"]}', "date": md(d["date"]), "mid": f'{d["mid"]:,.0f}', "chg": sgn(d["chg"], 2),
                  "r80": f'{d["lo80"]:,.0f} ~ {d["hi80"]:,.0f}', "r90": f'{d["lo90"]:,.0f} ~ {d["hi90"]:,.0f}', "width": f'{d["width"]:.1f}%'} for d in days]

    def row(label: str, key: str) -> str:
        return f'<div style="display: flex; justify-content: space-between"><span style="color: #C3C8D2">{label}</span><span style="font-weight: 600" data-f="{key}"></span></div>'

    picker = (f'<aside aria-label="선택한 예측일" style="flex: 1 1 300px; min-width: 0; background: {INK}; color: #FFFFFF; border-radius: 16px; padding: 22px 24px; display: flex; flex-direction: column; gap: 16px">'
              '<p style="font-size: 13px; font-weight: 600; color: #C3C8D2">예측일 고르기</p>'
              '<div style="display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 6px">'
              + "".join(f'<button type="button" class="day" data-h="{d["h"]}" aria-pressed="false">D+{d["h"]}</button>' for d in days)
              + '</div><div style="display: flex; flex-direction: column; gap: 4px">'
              '<span style="font-size: 13px; color: #C3C8D2"><span data-f="date"></span> (<span data-f="h"></span>) 예측 중앙값</span>'
              '<span style="font-size: 44px; font-weight: 700; line-height: 1.1" data-f="mid"></span>'
              '<span style="font-size: 15px; font-weight: 600; color: #8FB4FF">기준일 대비 <span data-f="chg"></span></span></div>'
              '<div style="display: flex; flex-direction: column; gap: 8px; border-top: 1px solid #2E3440; padding-top: 14px; font-size: 14px">'
              + row("80% 구간", "r80") + row("90% 구간", "r90") + row("90% 구간 폭", "width")
              + f'</div><p style="font-size: 12px; line-height: 1.6; color: #C3C8D2">10번 중 9번은 실제 종가가 90% 구간 안에 들어오도록 보정한 값입니다'
                f'(최근 {v["n_test"]}거래일 적중률 {top.PICP90 * 100:.1f}%).</p></aside>')
    table = (f'<section aria-label="예측일별 값" style="{PANEL}; gap: 14px"><h2 style="font-size: 16px; font-weight: 700">예측일별 값</h2><div style="overflow-x: auto"><table class="t">'
             '<thead><tr><th scope="col" style="width: 16%; text-align: left">예측일</th><th scope="col" style="width: 10%; text-align: left">거래일</th>'
             '<th scope="col" style="width: 16%">예측 중앙값</th><th scope="col" style="width: 14%">기준일 대비</th><th scope="col" style="width: 22%">80% 구간</th>'
             '<th scope="col" style="width: 22%">90% 구간</th></tr></thead><tbody>'
             + "".join(f'<tr data-row="{d["h"]}"><th scope="row" style="text-align: left; font-weight: 500">{md(d["date"])}</th><td style="text-align: left">D+{d["h"]}</td>'
                       f'<td style="font-weight: 600">{d["mid"]:,.0f}</td><td style="color: {color(d["chg"])}">{sgn(d["chg"], 2)}</td>'
                       f'<td>{d["lo80"]:,.0f} ~ {d["hi80"]:,.0f}</td><td>{d["lo90"]:,.0f} ~ {d["hi90"]:,.0f}</td></tr>' for d in days)
             + '</tbody></table></div></section>')

    # 변동성
    g, r = m["garch_s"].iloc[-v["n_test"]:], m["rv_s"].iloc[-v["n_test"]:]
    v_hi = max(float(g.max()), float(r.max()))
    v_ticks = nice_ticks(0, v_hi, 3)
    direction = "높아, 모델은 변동성이 줄어드는 쪽으로 봄" if m["rv20"] > m["garch"] else "낮아, 모델은 변동성이 늘어나는 쪽으로 봄"
    G = s.summary["G"]
    vol_cards = ('<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(240px, 100%), 1fr)); gap: 16px">'
                 + card("다음 날 예상 변동성 (GARCH, 연율)", f'{m["garch"]:.1f}%', f'최근 {v["n_test"]}일 범위 {g.min():.1f}% ~ {g.max():.1f}%', tag="h3")
                 + card("하루 예상 움직임 (±1 표준편차)", f'±{m["move"]:.1f}%', f'기준 종가로 약 ±{base * m["move"] / 100:,.0f}포인트 ({m["garch"]:.1f}% ÷ √252)', tag="h3")
                 + card("최근 20일 실현 변동성", f'{m["rv20"]:.1f}%', f"GARCH 예상보다 {direction}", tag="h3")
                 + card("고변동성 국면 확률", f'{m["p_high"]:.1f}%', f'평온 국면 하루 {G["sigma_low_daily_pct"]:.2f}% vs 고변동성 {G["sigma_high_daily_pct"]:.2f}%',
                        dark=True, value_color="#FFB27A" if m["p_high"] > 50 else "", tag="h3")
                 + '</div>')
    vol_chart = line_chart("vol", [(nums(r, 1), "#9AA1AD", 1.8, ""), (nums(g, 1), WARM, 2, "")], 0, max(v_hi, v_ticks[-1]) * 1.04, v_ticks, 240, 36,
                           f'최근 {v["n_test"]}거래일 변동성: GARCH 예상 변동성 최고 {g.max():.0f}%, 기준일 {m["garch"]:.1f}%')
    v["charts"]["vol"] = {"x": [f"{d:%Y-%m-%d}" for d in g.index], "d": 1, "u": "%", "s": [{"n": "GARCH 예상", "v": nums(g, 1)}, {"n": "20일 실현", "v": nums(r, 1)}]}
    mid_date = f"{g.index[len(g) // 2]:%Y-%m-%d}"
    fig_vol = (f'<figure style="flex: 3 1 560px; min-width: 0; {PANEL}; gap: 12px"><figcaption style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px">'
               '<span style="font-size: 16px; font-weight: 700">예상 변동성과 실현 변동성 (연율 %)</span>'
               + legend([("GARCH 예상", f"width: 16px; height: 2px; background: {WARM}"), ("20일 실현", "width: 16px; height: 2px; background: #9AA1AD")])
               + f'</figcaption>{vol_chart}{x_labels([f"{g.index[0]:%Y-%m-%d}", mid_date, f"{g.index[-1]:%Y-%m-%d}"], 36)}</figure>')
    p = m["regime"].iloc[-v["n_test"]:]
    area = path(nums(p, 1), 800, 120, -3.5, 103.5) + " L800,116.1 L0,116.1 Z"
    year_share = float((p > 50).mean()) * 100
    v["charts"]["regime"] = {"x": [f"{d:%Y-%m-%d}" for d in p.index], "d": 1, "u": "%", "s": [{"n": "고변동성 국면 확률", "v": nums(p, 1)}]}
    fig_reg = (f'<figure style="flex: 2 1 380px; min-width: 0; {PANEL}; gap: 12px"><figcaption style="font-size: 16px; font-weight: 700">고변동성 국면 확률 (최근 {v["n_test"]}거래일)</figcaption>'
               '<div style="position: relative; height: 200px"><div class="plot" data-chart="regime" style="left: 0">'
               f'<svg viewBox="0 0 800 120" preserveAspectRatio="none" role="img" aria-label="고변동성 국면 확률: 최근 {v["n_test"]}거래일 중 {year_share:.0f}%의 날이 50%를 넘었고 기준일은 {m["p_high"]:.1f}%">'
               '<line x1="0" y1="60" x2="800" y2="60" stroke="#C9CED8" stroke-dasharray="4 4" vector-effect="non-scaling-stroke"></line>'
               f'<path d="{area}" fill="#FFD9BF"></path></svg></div></div>'
               + f'<div style="display: flex; justify-content: space-between; font-size: 11px; color: {MUTED}"><span>{p.index[0]:%Y-%m-%d}</span><span>점선 = 50%</span><span>{p.index[-1]:%Y-%m-%d}</span></div>'
               f'<p style="font-size: 12px; line-height: 1.6; color: {SOFT}">2016년 이후 전체 기간 중 고변동성 국면은 {G["share_high"] * 100:.0f}%였지만, '
               f'최근 {v["n_test"]}거래일은 {year_share:.0f}%의 날이 이 국면이었습니다.</p></figure>')

    # 모델 검증 성적: 모델군별 최고 실험
    best = s.board.groupby("family", sort=False).first().sort_values("MASE")
    rows = []
    for fam, b in best.iterrows():
        d7 = s.by_h[(s.by_h.family == fam) & (s.by_h.lookback == b.lookback) & (s.by_h.feature_set == b.feature_set) & (s.by_h.h == HN)].DA
        da7 = f"{d7.iloc[0] * 100:.1f}%" if len(d7) and pd.notna(d7.iloc[0]) else "–"
        used = fam == s.top.family
        dim = f"color: {MUTED}" if fam == "naive" else ""
        tag = f' <span style="font-size: 11px; font-weight: 600; color: {ACCENT}; background: #EEE9FD; padding: 2px 8px; border-radius: 999px">서비스 사용</span>' if used else ""
        fw = 600 if used else 400
        rows.append(f'<tr><th scope="row" style="text-align: left; font-weight: {600 if used else 500}; {dim}">{FAMILY_NAMES.get(fam, fam)} · {b.model}{tag}</th>'
                    f'<td style="font-weight: {fw}; {dim}">{b.MASE:.3f}</td><td style="font-weight: {fw}; {dim}">{b.PICP90 * 100:.1f}%</td><td style="{dim}">{da7}</td></tr>')
    ev = s.test.origin
    models = (f'<section aria-label="모델 검증 성적" style="{PANEL}; gap: 14px"><div style="display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; align-items: baseline">'
              f'<h2 style="font-size: 16px; font-weight: 700">모델 검증 성적</h2><span style="font-size: 12px; color: {MUTED}">{ev.min():%Y-%m-%d} ~ {ev.max():%Y-%m-%d}, '
              f'예측 시점 {v["n_test"]}개 · 모델군별 최고 실험</span></div><div style="overflow-x: auto"><table class="t"><thead><tr>'
              '<th scope="col" style="width: 40%; text-align: left">모델</th><th scope="col" style="width: 20%">MASE (1 미만이 좋음)</th>'
              '<th scope="col" style="width: 20%">90% 구간 적중률</th><th scope="col" style="width: 20%">D+§H§ 방향 적중률</th></tr></thead><tbody>'
              + "".join(rows) + f'</tbody></table></div><p style="font-size: 12px; line-height: 1.6; color: {SOFT}">실험 {v["n_exp"]}개 중 최고를 고른 결과라 1위 성적은 '
              '실제보다 좋게 보일 수 있습니다. 평가 구간은 변동성이 매우 컸던 시기여서 다른 시기에는 순위가 달라질 수 있습니다.</p></section>')
    head = ('<div style="display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px"><div style="display: flex; flex-direction: column; gap: 6px">'
            '<h1 style="font-size: 32px; font-weight: 700">KOSPI 지수·변동성 예측</h1>'
            f'<p style="font-size: 15px; color: {SOFT}">기준 종가 {base:,.2f} · 예측은 한 점이 아니라 구간으로 보여 드립니다</p></div>'
            '<div style="display: flex; gap: 4px; background: #E9EBF0; border-radius: 12px; padding: 4px" role="group" aria-label="예측 기간">'
            f'<button type="button" aria-pressed="true" style="min-height: 40px; padding: 0 16px; border: none; border-radius: 9px; background: {INK}; color: #FFFFFF; font-size: 14px; font-weight: 600">1~§H§거래일</button>'
            + "".join(f'<button type="button" disabled style="min-height: 40px; padding: 0 16px; border: none; border-radius: 9px; background: transparent; color: #6B7280; font-size: 14px">{x_} (준비 중)</button>' for x_ in ("1개월", "3개월"))
            + '</div></div>')
    foot = (f'<footer class="foot">예측: 국내·미국 시장 자료 변수 {len(s.labels)}개 기반 {v["model_label"]} · 변동성: GARCH(1,1), 약 3개월마다 재추정 · 국면: 2국면 마르코프 전환 · '
            '분석 연습용 자료이며 투자 권유가 아닙니다.</footer>')
    return (f'<main class="screen" data-screen="forecast" hidden>{head}<section aria-label="지수 예측" style="display: flex; flex-wrap: wrap; gap: 20px">{fig_fan}{picker}</section>'
            f'{table}<section aria-label="변동성 예측" style="display: flex; flex-direction: column; gap: 16px"><h2 style="font-size: 22px; font-weight: 700">변동성 예측</h2>'
            f'{vol_cards}<div style="display: flex; flex-wrap: wrap; gap: 20px">{fig_vol}{fig_reg}</div></section>{models}{foot}</main>')


# ---------- 화면 3: 자금 흐름 ----------
def flow_screen(s: Store, m: dict, v: dict) -> str:
    t, share, vs20, inv20, inv_all = m["t"], m["share"], m["vs20"], m["inv20"], m["inv_all"]
    ra = m["ra"].iloc[-120:]
    ra_now = float(ra.iloc[-1])
    ra_word = "0 근처: 중립" if abs(ra_now) < 0.5 else "0보다 큼: 위험선호 쪽" if ra_now > 0 else "0보다 작음: 위험회피 쪽"
    cards = ('<section aria-label="요약" style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(240px, 100%), 1fr)); gap: 16px">'
             + card("거래대금 비중 1위 (최근 20일)", f"{share.index[0]} {share.iloc[0]:.1f}%", f"2위 {share.index[1]} {share.iloc[1]:.1f}%", size=28)
             + card("오늘 거래가 가장 늘어난 업종", f"{vs20.index[0]} {sgn(vs20.iloc[0], 0)}", "전날까지 20일 평균 대비", size=28)
             + card("외국인 순매수 (최근 20거래일)", f"{sgn(inv20.foreign_net, 1, '조 원')}", f"기관 {sgn(inv20.inst_net, 1, '조 원')} · 개인 {sgn(inv20.indiv_net, 1, '조 원')}",
                    value_color=color(inv20.foreign_net), size=28)
             + card("위험선호 지표", sgn(ra_now, 2, ""), f"{ra_word}. 최근 120거래일 최저 {sgn(float(ra.min()), 2, '')} ({md(ra.idxmin())})", dark=True, size=28)
             + '</section>')

    def fig(title: str, sub: str, body: str, gap: int = 10) -> str:
        return (f'<figure style="flex: 1 1 480px; min-width: 0; {PANEL}; gap: {gap}px"><figcaption style="display: flex; flex-direction: column; gap: 2px">'
                f'<span style="font-size: 16px; font-weight: 700">{title}</span><span style="font-size: 12px; color: {MUTED}">{sub}</span></figcaption>{body}</figure>')

    lim_share = math.ceil(share.iloc[0] / 10) * 10
    lim_chg = math.ceil(vs20.abs().max() / 50) * 50
    bars = ('<section aria-label="업종별 거래대금" style="display: flex; flex-wrap: wrap; gap: 20px">'
            + fig("업종별 거래대금 비중", "최근 20거래일 평균, 코스피 전체 대비", bar_rows(list(share.items()), lim_share, lambda x: f"{x:.1f}%", False))
            + fig("오늘의 거래대금 변화", "전날까지 20일 평균 대비, 주황 = 증가, 파랑 = 감소", bar_rows(list(vs20.items()), lim_chg, lambda x: sgn(x, 0), True))
            + '</section>')

    def inv_row(name: str, key: str) -> str:
        return (f'<tr><th scope="row" style="text-align: left; font-weight: 600">{name}</th><td style="font-weight: 600; color: {color(inv20[key])}">{sgn(inv20[key], 1, "")}</td>'
                f'<td style="color: {color(inv_all[key])}">{sgn(inv_all[key], 1, "")}</td></tr>')

    c0, c1 = m["corr0"], m["corr1"]
    who = (f'<div style="flex: 1 1 420px; min-width: 0; {PANEL}; gap: 14px"><div style="display: flex; flex-direction: column; gap: 2px"><h2 style="font-size: 16px; font-weight: 700">누가 사고팔았나</h2>'
           f'<span style="font-size: 12px; color: {MUTED}">KOSPI 투자자별 순매수, 단위 조 원</span></div><table class="t"><thead><tr><th scope="col" style="width: 34%; text-align: left">투자자</th>'
           '<th scope="col" style="width: 33%">최근 20거래일</th><th scope="col" style="width: 33%">2016년 이후 누적</th></tr></thead><tbody>'
           + inv_row("외국인", "foreign_net") + inv_row("기관", "inst_net") + inv_row("개인", "indiv_net")
           + f'</tbody></table><p style="font-size: 12px; line-height: 1.6; color: {SOFT}">같은 날 기준으로 외국인 순매수와 지수 수익률의 상관은 {sgn(c0.foreign_net, 2, "")}, '
             f'개인은 {sgn(c0.indiv_net, 2, "")}입니다. 다음 날 수익률과의 관계는 ±{c1.abs().max():.2f} 안으로 약합니다.</p></div>')
    r_lo, r_hi = min(float(ra.min()), -1) - 0.3, max(float(ra.max()), 1) + 0.3
    ra_chart = line_chart("ra", [(nums(ra, 2), WARM, 2, "")], r_lo, r_hi, [x_ for x_ in range(math.ceil(r_lo), math.floor(r_hi) + 1)], 220, 30,
                          f"위험선호 지표: 최근 120거래일 최저 {ra.min():.2f}, 최고 {ra.max():.2f}, 기준일 {ra_now:.2f}", tick_fmt="{:+.0f}", zero=0)
    ra_chart = ra_chart.replace(">+0<", ">0<")
    v["charts"]["ra"] = {"x": [f"{d:%Y-%m-%d}" for d in ra.index], "d": 2, "s": [{"n": "위험선호 지표", "v": nums(ra, 2)}]}
    fig_ra = (f'<figure style="flex: 2 1 560px; min-width: 0; {PANEL}; gap: 10px"><figcaption style="display: flex; flex-direction: column; gap: 2px">'
              '<span style="font-size: 16px; font-weight: 700">위험선호 지표 (최근 120거래일)</span>'
              f'<span style="font-size: 12px; color: {MUTED}">코스피 20일 수익률, 코스닥−코스피, 소형주−대형주, 변동성지수(VKOSPI), 주식-채권 상관의 다섯 항목을 표준화해 평균. '
              f'0보다 크면 위험선호</span></figcaption>{ra_chart}{x_labels([md(ra.index[0]), md(ra.index[len(ra) // 2]), md(ra.index[-1])], 30)}</figure>')

    net = s.conn.net.sort_values(ascending=False)
    lim_net = math.ceil(net.abs().max() / 10) * 10
    top_pairs = s.pairs.head(6)
    paths = "".join(
        f'<div style="display: flex; align-items: center; gap: 10px; font-size: 14px"><span style="min-width: 84px; padding: 5px 10px; border-radius: 8px; background: #FFE8D9; text-align: center; font-weight: 600">{p.source}</span>'
        f'<svg width="28" height="12" viewBox="0 0 28 12" fill="none" stroke="{INK}" stroke-width="1.8" aria-hidden="true"><path d="M1 6h24M20 1l5 5-5 5"></path></svg>'
        f'<span style="min-width: 84px; padding: 5px 10px; border-radius: 8px; background: #E1EBFD; text-align: center; font-weight: 600">{p.target}</span>'
        f'<span style="margin-left: auto; font-weight: 600">{p.net:.1f}%p</span></div>' for p in top_pairs.itertuples())
    roll = m["roll"]
    year = roll.loc[t - pd.Timedelta(days=365):]
    c_ticks = nice_ticks(float(year.min()), float(year.max()), 3)
    c_lo, c_hi = min(float(year.min()), c_ticks[0]) - 1.5, max(float(year.max()), c_ticks[-1]) + 1.5
    conn_chart = line_chart("conn", [(nums(year, 1), INK, 2, "")], c_lo, c_hi, c_ticks, 140, 30,
                            f"전체 연결성: 1년 전 {year.iloc[0]:.0f}%에서 최근 {year.iloc[-1]:.1f}%")
    v["charts"]["conn"] = {"x": [f"{d:%Y-%m-%d}" for d in year.index], "d": 1, "u": "%", "s": [{"n": "전체 연결성", "v": nums(year, 1)}]}
    sync = ('<section aria-label="업종 간 동조 구조" style="display: flex; flex-direction: column; gap: 16px"><div style="display: flex; flex-direction: column; gap: 4px">'
            '<h2 style="font-size: 22px; font-weight: 700">업종 간 동조 구조</h2>'
            f'<p style="font-size: 14px; color: {SOFT}">Diebold-Yilmaz 연결성: 한 업종의 변동 중 다른 업종에서 온 몫. 날짜를 두고 돈이 옮겨 간 순서가 아니라 <b>같은 날 함께 움직인 정도</b>입니다.</p></div>'
            '<div style="display: flex; flex-wrap: wrap; gap: 20px">'
            + fig("주는 쪽 · 받는 쪽 (순 파급, %p)", "주황 = 다른 업종에 영향을 주는 쪽, 파랑 = 받는 쪽 · 2016년 이후 전체 기간",
                  bar_rows(list(net.items()), lim_net, lambda x: sgn(x, 1, ""), True, height=12, value_w=52), gap=9).replace("flex: 1 1 480px", "flex: 1 1 440px")
            + f'<div style="flex: 1 1 440px; min-width: 0; display: flex; flex-direction: column; gap: 20px"><div style="{PANEL}; gap: 12px"><h3 style="font-size: 16px; font-weight: 700">가장 강한 동조 경로</h3>{paths}</div>'
            f'<figure style="{PANEL}; gap: 10px"><figcaption style="display: flex; justify-content: space-between; align-items: baseline"><span style="font-size: 16px; font-weight: 700">전체 연결성 (250일 창)</span>'
            f'<span style="font-size: 22px; font-weight: 700">{roll.iloc[-1]:.1f}%</span></figcaption>{conn_chart}'
            f'{x_labels([f"{year.index[0]:%Y-%m-%d}", f"{year.index[-1]:%Y-%m-%d}"], 30)}'
            f'<p style="font-size: 12px; line-height: 1.6; color: {SOFT}">80%가 넘으면 업종을 나눠 담아도 함께 흔들리기 쉬운 상태입니다. {roll.index[0].year}년 이후 범위 {roll.min():.1f}% ~ {roll.max():.1f}%. '
            f'주 1회 계산하며 마지막 계산일은 {md(roll.index[-1])}입니다.</p></figure></div></div></section>')
    head = ('<div style="display: flex; flex-direction: column; gap: 6px"><h1 style="font-size: 32px; font-weight: 700">자금 흐름</h1>'
            f'<p style="font-size: 15px; color: {SOFT}">거래가 어느 업종에 몰리는지, 누가 사고팔았는지, 업종끼리 어떻게 함께 움직이는지</p></div>')
    foot = ('<footer class="foot">업종 거래대금은 업종지수 거래대금으로 만든 대리 변수라 ‘누가 샀는지’가 아니라 ‘어디에 거래가 몰렸는지’를 보여 줍니다. '
            '투자자별 순매수는 KRX 정보데이터시스템 자료입니다. 분석 연습용 자료이며 투자 권유가 아닙니다.</footer>')
    return (f'<main class="screen" data-screen="flow" hidden>{head}{cards}{bars}<section aria-label="투자자와 위험선호" style="display: flex; flex-wrap: wrap; gap: 20px">{who}{fig_ra}</section>'
            f'{sync}{foot}</main>')


# ---------- 화면 4: 분석 리포트 ----------
def report(s: Store, m: dict, v: dict) -> dict:
    """기준일 하나의 일일 리포트. 문장은 결과 파일의 숫자를 정해진 틀에 넣어 만듭니다."""
    t, base, chg, d1, d7, top = m["t"], m["base"], m["chg"], m["d1"], m["d7"], s.top
    G = s.summary["G"]
    high = m["p_high"] > 50
    up = chg > 0
    inv20, share, vs20, rs, beta = m["inv20"], m["share"], m["vs20"], m["rs"], m["beta"]
    ra_now = float(m["ra"].iloc[-1])
    move_word = {(True, True): "올랐지만", (True, False): "올랐고", (False, True): "내렸고", (False, False): "내렸지만"}[(up, high)]
    title = f'{move_word} {"고변동성 국면" if high else "평온 국면"}, §H§거래일 뒤 90% 구간 폭은 {d7["width"]:.0f}%'
    wide = d7["lo80"] < base < d7["hi80"]
    summary = (f'KOSPI는 {abs(chg):.2f}% {"올라" if up else "내려"} {base:,.2f}에 마감했고 고변동성 국면 확률은 {m["p_high"]:.1f}%입니다. '
               f'모델의 §H§거래일 뒤 중앙값은 {d7["mid"]:,.0f}({sgn(d7["chg"], 2)})입니다. 80% 구간({d7["lo80"]:,.0f} ~ {d7["hi80"]:,.0f})'
               + ("이 오늘 종가를 포함할 만큼 넓어, 방향보다 변동 폭을 먼저 보는 것이 맞는 시점입니다." if wide else "도 함께 보시기 바랍니다."))
    p1 = (f'KOSPI 종가는 {base:,.2f}({sgn(chg, 2)})입니다. 오른 종목 비율은 {m["adv"]:.0f}%, 20일 평균 위에 있는 종목은 {m["above"]:.0f}%입니다. '
          + ("오른 종목은 절반을 넘었지만 20일 평균 위 종목은 절반에 못 미쳐, 하루 반등이 추세 회복까지 이어졌다고 보기는 이릅니다. " if up and m["adv"] > 50 > m["above"] else "")
          + f'상위 10종목이 시가총액의 {m["top10"]:.1f}%를 차지해 지수가 소수 대형주에 크게 좌우되는 구조입니다.')
    mid_word = "하락 쪽" if d7["chg"] < 0 else "상승 쪽"
    p2 = (f'내일(D+1) 중앙값은 {d1["mid"]:,.0f}({sgn(d1["chg"], 2)}), §H§거래일 뒤(D+§H§)는 {d7["mid"]:,.0f}({sgn(d7["chg"], 2)})입니다. '
          f'D+§H§의 90% 구간({d7["lo90"]:,.0f} ~ {d7["hi90"]:,.0f})은 폭이 기준 종가의 {d7["width"]:.1f}%에 이릅니다. '
          f'이 모델은 최근 {v["n_test"]}거래일 검증에서 랜덤워크보다 오차가 {abs(1 - top.MASE) * 100:.1f}% {"작았고" if top.MASE < 1 else "컸고"}(MASE {top.MASE:.3f}) 90% 구간 적중률은 {top.PICP90 * 100:.1f}%였습니다. '
          '방향을 맞히는 힘은 약하지만 구간은 믿을 만하다는 뜻입니다.')
    ratio = G["sigma_high_daily_pct"] / G["sigma_low_daily_pct"]
    p3 = (f'GARCH가 본 다음 날 변동성은 연 {m["garch"]:.1f}%로, 하루에 약 ±{m["move"]:.1f}%(±{base * m["move"] / 100:,.0f}포인트) 움직일 수 있는 수준입니다. '
          f'최근 20일 실현 변동성 {m["rv20"]:.1f}%보다 {"낮아 모델은 변동성이 줄어드는 쪽으로" if m["garch"] < m["rv20"] else "높아 모델은 변동성이 늘어나는 쪽으로"} 보고 있습니다. '
          f'고변동성 국면 확률은 {m["p_high"]:.1f}%이고, 이 국면의 하루 변동성({G["sigma_high_daily_pct"]:.2f}%)은 평온 국면({G["sigma_low_daily_pct"]:.2f}%)의 {ratio:.1f}배입니다.')

    def trade(x: float) -> str:
        return f'{abs(x):.1f}조 원을 {"순매도" if x < 0 else "순매수"}'

    ra_word = "중립 근처" if abs(ra_now) < 0.5 else "위험선호 쪽" if ra_now > 0 else "위험회피 쪽"
    p4 = (f'외국인은 최근 20거래일 동안 {trade(inv20.foreign_net)}했고, 기관은 {trade(inv20.inst_net)}했습니다. '
          f'거래대금은 {share.index[0]} 한 업종에 {share.iloc[0]:.1f}%가 몰려 있고, 오늘은 {vs20.index[0]} 업종 거래가 20일 평균보다 {vs20.iloc[0]:.0f}% 늘었습니다. '
          f'위험선호 지표는 {sgn(ra_now, 2, "")}({ra_word})입니다.')
    fx = s.xai[(s.xai.family == s.imp_of.family) & (s.xai.lookback == s.imp_of.lookback)]
    imp = fx.pivot(index="feature", columns="horizon", values="importance")[["h1", f"h{HN}"]].sort_values("h1", ascending=False)
    imp.columns = ["h1", "hH"]
    imp_name = s.imp_of.model + (" (앙상블에서 가중치가 가장 큰 모델)" if top.family == "ensemble" else "")
    key = imp.index[0]
    p5 = (f'모델이 가장 크게 기댄 변수는 ‘{s.labels[key]}’입니다. 지수 PER은 {m["per"]:.1f}배로 2016년 이후 중간값({m["per_med"]:.1f}배)보다 '
          f'{"낮습니다" if m["per"] < m["per_med"] else "높습니다"}. 영향력은 모델이 그 변수에 많이 기댔다는 뜻일 뿐, 그 변수가 미래를 잘 맞힌다는 뜻은 아닙니다.')
    imp_rows = "".join(
        f'<tr><th scope="row" style="text-align: left; font-weight: {600 if i == 0 else 500}">{s.labels[k]}</th>'
        f'<td style="font-weight: {600 if i == 0 else 400}">{r.h1:.2f}</td><td style="font-weight: {600 if i == 0 else 400}">{r.hH:.2f}</td></tr>'
        for i, (k, r) in enumerate(imp.iterrows()))
    strong, weak = rs.iloc[:3], rs.iloc[::-1].iloc[:3]
    p6 = ('최근 20일 강했던 세 업종의 코스피 민감도(베타)는 ' + ", ".join(f"{n} {beta[n]:.2f}".replace("-", "−") for n in strong.index)
          + f'입니다. {beta.index[0]}는 코스피가 1% 움직일 때 {beta.iloc[0]:.2f}% 움직여, 지수 변동에 가장 민감한 업종입니다.')

    def box(bg: str, fg: str, label: str, lines: list[str]) -> str:
        return (f'<div style="background: {bg}; border-radius: 12px; padding: 16px 18px; display: flex; flex-direction: column; gap: 6px">'
                f'<span style="font-size: 12px; font-weight: 600; color: {fg}">{label}</span><span style="font-size: 15px; line-height: 1.7">{"<br>".join(lines)}</span></div>')

    used: list[str] = []  # 리포트에 쓴 근거 이름 (중복 없이 셉니다)

    def sec(title_: str, text: str, sources: list[str], before: str = "", after: str = "") -> str:
        used.extend(n for n in sources if n not in used)
        return (f'<section style="display: flex; flex-direction: column; gap: {12 if before or after else 10}px"><h2 style="font-size: 20px; font-weight: 700">{title_}</h2>'
                f'{before}<p style="font-size: 15px; line-height: 1.75; color: #2A303C">{text}</p>{after}{src(*sources)}</section>')

    boxes = ('<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(min(220px, 100%), 1fr)); gap: 12px">'
             + box("#FFF4EC", "#8A3C12", "코스피보다 강한 업종 (20일)", [f"{n} {sgn(x, 1, '%p')}" for n, x in strong.items()])
             + box("#EDF3FE", "#154AA8", "코스피보다 약한 업종 (20일)", [f"{n} {sgn(x, 1, '%p')}" for n, x in weak.items()])
             + box("#F3F4F7", SOFT, "코스피 민감도 (60일 베타)", [f"가장 높음 {beta.index[0]} {beta.iloc[0]:.2f}", f"가장 낮음 {beta.index[-1]} {beta.iloc[-1]:.2f}".replace("-", "−")])
             + '</div>')
    imp_table = ('<table class="t"><thead><tr><th scope="col" style="width: 52%; text-align: left">변수</th><th scope="col" style="width: 24%">D+1 영향력</th>'
                 f'<th scope="col" style="width: 24%">D+§H§ 영향력</th></tr></thead><tbody>{imp_rows}</tbody></table>')
    sections = (
        sec("1. 오늘의 시장", p1, ["KOSPI 지수 일별 시세", "features_breadth", "KOSPI 종목별 일별 시세"])
        + sec(f"2. 예측: {mid_word} 중앙값, {'넓은 구간' if wide else '구간과 함께'}", p2, ["predictions.parquet", "leaderboard.csv"])
        + sec("3. 변동성과 위험", p3, ["features_risk.garch_vol", "analysis_regime"])
        + sec("4. 자금 흐름", p4, ["투자자별 순매수 금액", "features_flow", "features_market.risk_appetite"])
        + sec("5. 예측의 근거가 된 변수", p5, [f"xai_importance.csv ({imp_name})", "지수 PER·PBR·배당수익률"], after=imp_table)
        + sec("6. 업종 강약", p6, ["features_index.rs20", "features_risk.beta60"], before=boxes))
    body = (
        '<div style="display: flex; flex-direction: column; gap: 10px">'
        f'<p style="font-size: 13px; font-weight: 600; color: {ACCENT}">일일 리포트 · 결과 파일에서 자동 작성</p>'
        f'<h1 style="font-size: 30px; font-weight: 700; line-height: 1.35">{title}</h1>'
        f'<div style="display: flex; flex-wrap: wrap; align-items: center; gap: 10px 16px; font-size: 13px; color: {MUTED}"><span>{ymd_kr(t)} 장 마감 후</span><span>근거 데이터 {len(used)}개</span>'
        '<button type="button" class="pill" data-src-toggle aria-pressed="true">근거 숨기기</button></div></div>'
        f'<div style="background: {INK}; color: #FFFFFF; border-radius: 14px; padding: 20px 24px; display: flex; flex-direction: column; gap: 8px">'
        f'<p style="font-size: 13px; font-weight: 600; color: #C3C8D2">한 줄 요약</p><p style="font-size: 17px; line-height: 1.65">{summary}</p></div>'
        + sections
        + '<section style="border-top: 1px solid #E7E9EE; padding-top: 20px; display: flex; flex-direction: column; gap: 8px"><h2 style="font-size: 16px; font-weight: 700">이 리포트를 읽을 때</h2>'
        f'<ul style="padding-left: 20px; font-size: 14px; line-height: 1.8; color: {SOFT}"><li>문장 속 숫자는 모두 결과 파일에서 가져왔고, 해석 문장은 그 숫자로만 씁니다.</li>'
        f'<li>예측 모델은 {v["n_exp"]}개 실험 중 검증 성적이 가장 좋았던 것이라 실제 성능은 이보다 낮을 수 있습니다.</li><li>분석 연습용 자료이며 투자 권유가 아닙니다.</li></ul></section>')

    # 준비된 질문과 답 (결과 파일의 값으로 만듭니다)
    st = s.stats.loc[key]
    f20 = inv20.foreign_net
    word = "순매도" if f20 < 0 else "순매수"
    sigma7 = m["move"] * math.sqrt(HN)
    e_share, e_name = share.iloc[0], share.index[0]
    qa = [
        {"q": f"가장 크게 쓰인 변수가 ‘{s.labels[key]}’인 이유는?",
         "a": [f'{imp_name}은(는) ‘{s.labels[key]}’에 D+1 {imp.loc[key, "h1"]:.2f}, D+§H§ {imp.loc[key, "hH"]:.2f}의 영향력을 줬습니다.'
               + (f' 지금 지수 PER은 {m["per"]:.1f}배로 2016년 이후 중간값({m["per_med"]:.1f}배)보다 {"낮습니다" if m["per"] < m["per_med"] else "높습니다"}.'
                  if key == "per_dev" else ""),
               f'다만 이 변수와 이후 수익률의 상관은 D+1 {abs(st.spearman_fwd1):.3f}, D+§H§ {abs(st[f"spearman_fwd{HN}"]):.3f}에 그쳐, 영향력이 크다고 예측력이 크다는 뜻은 아닙니다.'],
         "src": ["xai_importance.csv", "변수 선택 통계"]},
        {"q": f"외국인 {word}는 언제부터?",
         "a": [f'외국인의 최근 20거래일 합계는 {sgn(f20, 1, "조 원")}입니다. 20일 합계가 {word}로 바뀐 날은 {ymd_kr(m["since"])}이고, '
               f'최근 20거래일 중 {m["sell_days"]}일이 순매도였습니다.',
               f'2016년 이후 누적은 {sgn(m["inv_all"].foreign_net, 1, "조 원")}입니다.'],
         "src": ["투자자별 순매수 금액"]},
        {"q": "구간이 왜 이렇게 넓나요?",
         "a": [f'GARCH 예상 변동성이 연 {m["garch"]:.1f}%로 하루 약 ±{m["move"]:.1f}%입니다. §H§거래일로 늘리면 √§H§배인 약 ±{sigma7:.1f}%이고, '
               f'90% 구간은 그 1.64배의 양쪽이라 폭이 약 {sigma7 * 1.645 * 2:.0f}%가 됩니다.',
               f'화면의 D+§H§ 90% 구간 폭은 {d7["width"]:.1f}%입니다. 이 구간은 최근 예측 오차에 맞춰 넓히거나 좁히는 보정(ACI)을 거친 값입니다.'],
         "src": ["features_risk.garch_vol", "predictions.parquet"]},
        {"q": f"{e_name} 쏠림의 영향은?",
         "a": [f'{e_name}는 최근 20일 거래대금의 {e_share:.1f}%를 차지하고, 60일 베타는 {beta[e_name]:.2f}입니다. 상위 10종목의 시가총액 비중은 {m["top10"]:.1f}%입니다.',
               f'지수가 소수 대형주와 한 업종에 크게 좌우된다는 뜻입니다. 업종 간 연결성에서 {e_name}의 순 파급은 {sgn(float(s.conn.net[e_name]), 1, "%p")}입니다.'],
         "src": ["features_flow", "features_risk.beta60", "analysis_connectedness_summary"]},
    ]
    return {"label": f"{md(t)} 일일 리포트", "html": body, "qa": qa}


def report_screen(s: Store, reports: list[dict]) -> str:
    items = "".join(f'<button type="button" class="rep" data-rep="{i}">{r["label"]}</button>' for i, r in enumerate(reports))
    items += "".join(f'<button type="button" class="rep" disabled>{name} (준비 중)</button>' for name in ("주간 리포트", "모델 검증 리포트 (월간)"))
    side = (f'<aside aria-label="리포트에 질문하기" style="flex: 1 1 300px; min-width: 0; max-width: 360px; display: flex; flex-direction: column; gap: 16px">'
            f'<div style="{PANEL}; padding: 20px; gap: 14px"><h2 style="font-size: 16px; font-weight: 700">리포트에 질문하기</h2>'
            '<div data-qa-log style="display: flex; flex-direction: column; gap: 6px" aria-live="polite"></div>'
            '<div data-qa-chips style="display: flex; flex-wrap: wrap; gap: 6px"></div>'
            '<form data-qa-form style="display: flex; gap: 8px"><input type="text" aria-label="질문 입력" placeholder="이 리포트의 데이터로 답합니다" '
            'style="flex: 1; min-width: 0; min-height: 44px; padding: 0 12px; border-radius: 10px; border: 1px solid #C9CED8; font-family: inherit; font-size: 14px">'
            f'<button type="submit" style="min-height: 44px; padding: 0 16px; border-radius: 10px; border: none; background: {INK}; color: #FFFFFF; font-size: 14px; font-weight: 600">질문</button></form>'
            f'<p style="font-size: 12px; line-height: 1.6; color: {MUTED}">답변은 이 날짜의 결과 파일과 분석 문서에서만 찾아 쓰고, 근거 파일을 함께 표시합니다. 지금은 준비된 질문만 답합니다.</p></div>'
            f'<div style="{PANEL}; padding: 20px; gap: 10px"><h2 style="font-size: 16px; font-weight: 700">근거 데이터</h2>'
            f'<ul style="padding-left: 18px; font-size: 13px; line-height: 1.8; color: {SOFT}"><li>KRX Open API: KOSPI·KOSDAQ 지수, KOSPI 종목 시세, 채권·변동성 지수</li>'
            '<li>KRX 정보데이터시스템: 투자자별 순매수, PER·PBR, 외국인 보유, 공매도</li><li>예측 결과: predictions, leaderboard, xai_importance</li>'
            '<li>2차 가공: features_risk·flow·breadth·index·market, analysis_regime</li></ul></div></aside>')
    return ('<div class="screen" data-screen="report" hidden style="flex-direction: row; flex-wrap: wrap; align-items: flex-start; padding-top: 32px">'
            f'<nav aria-label="리포트 목록" style="flex: 1 1 200px; min-width: 0; max-width: 240px; display: flex; flex-direction: column; gap: 4px">'
            f'<p style="margin: 0 0 8px; font-size: 12px; font-weight: 600; color: {MUTED}">리포트</p>{items}</nav>'
            f'<article data-article style="flex: 999 1 560px; min-width: 0; background: #FFFFFF; border: 1px solid {LINE}; border-radius: 18px; padding: 36px 40px; display: flex; flex-direction: column; gap: 28px"></article>'
            f'{side}</div>')


# ---------- 조립 ----------
def build() -> tuple[dict, str]:
    s = load()
    origins = sorted(s.pred.origin.unique())
    t = pd.Timestamp(origins[-1])
    ev = s.test
    label = (f"{s.top.model} (실험 {int(s.exp['ensemble'].get('n_experts', 0))}개의 예측을 날마다 가중 평균)" if s.top.family == "ensemble"
             else f"{s.top.model} (입력 {int(s.top.lookback)}거래일)")
    exps = s.board[~s.board.family.isin(["naive", "ensemble"])]   # 실험(모델 × 입력 기간 × 변수 조합)만
    v: dict = {"charts": {}, "n_test": int(ev.origin.nunique()), "n_exp": int(len(exps)), "n_beat": int((exps.MASE < 1).sum()),
               "up_share": float((ev.actual > ev.base).mean()) * 100, "model_label": label}
    m = metrics(s, t)
    screens = home_screen(s, m, v) + forecast_screen(s, m, v) + flow_screen(s, m, v)
    reports = [report(s, m if pd.Timestamp(o) == t else metrics(s, pd.Timestamp(o)), v) for o in origins[::-1][:N_REPORTS]]
    screens += report_screen(s, reports)
    data = {"days": v["days"], "charts": v["charts"], "reports": reports}
    tabs = "".join(f'<button type="button" class="tab" data-go="{k}"{" aria-current=\"page\"" if k == "home" else ""}>{name}</button>'
                   for k, name in (("home", "홈"), ("forecast", "지수·변동성 예측"), ("flow", "자금 흐름"), ("report", "분석 리포트")))
    app = (f'<style>{CSS}</style><div class="app"><header class="top"><div><button type="button" class="brand" data-go="home">RAG Stock Analysis</button>'
           f'<nav class="tabs" aria-label="주요 메뉴">{tabs}</nav><span style="font-size: 13px; color: {MUTED}">{ymd_kr(t)} 장 마감 기준 · 매일 장 마감 후 갱신</span></div></header>'
           f'{screens}<script type="application/json" data-svc-data>{json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")}</script></div>')
    body = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600;700&display=swap">'
            '<section class="tile parchment svc-tile"><div class="inner" style="max-width: 1360px">'
            f'<div data-svc-host></div><template data-svc-tpl>{app}</template></div></section><script>{JS}</script>')
    return {"dates": [], "charts": {}}, body.replace("§H§", str(HN))


def main() -> None:
    data, body = build()
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--TITLE-->", "서비스 화면").replace("<!--SUBNAV-->", SUBNAV).replace("<!--FOOTER-->", FOOTER)
    html = html.replace("<!--BODY-->", body).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(html, encoding="utf-8")
    print(f"저장: {PAGE} ({PAGE.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

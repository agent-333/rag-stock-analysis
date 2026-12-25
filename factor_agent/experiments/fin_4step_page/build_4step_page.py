import json, sys
from pathlib import Path
import os
Y = Path("outputs/fin_v1/yongju")
css = "\n".join(Path("design/html_style/team4_style.css").read_text(encoding="utf-8").splitlines()[:165])
css = css.replace("<style>", "").replace("</style>", "")
DAY = "2026-11-05"
BL = [("idx", "지수", "KRX가 내는 지수 PER·PBR에서 주가 부분과 이익 부분을 나눈 칸", "2016~2026, 2,675일"),
      ("dis", "공시", "실적 시즌이 얼마나 진행됐고 큰 발표가 언제인지", "2026년, 224일"),
      ("fwd", "예상 EPS", "증권사 이익 전망이 오르는 중인지, 얼마나 빨리", "2026년, 224일"),
      ("ern", "실적 숫자", "발표된 영업이익 합계가 1년 전보다 얼마나 늘었는지", "2026년, 224일")]
blocks, series = [], []
for b, nm, what, rng in BL:
    d = json.loads((Y / f"fin_{b}_kospi_daily.json").read_text(encoding="utf-8"))
    r = next(x for x in d["rows"] if x["date"] == DAY)
    cols = [{"k": k.replace(f"fin_{b}_", ""), "d": v, "v": r["values"][k]} for k, v in d["columns"].items()]
    blocks.append({"id": b, "name": nm, "what": what, "range": rng, "ver": d["schema_version"], "cols": cols})
    if b == "ern":
        series = [{"d": x["date"], "ex2": x["values"]["fin_ern_op_yoy_ex2"], "cov": x["values"]["fin_ern_cov_cap"]} for x in d["rows"]]
facts = {x["rcept_no"]: x for x in json.loads(Path("outputs/fin_v1/facts/fin_facts_company_2026.json").read_text(encoding="utf-8"))["rows"]}
fil = {x["rcept_no"]: x for x in json.loads((Path(os.environ.get("FACTOR_DATA_DIR", "data/work")) / "fin_cache/dis_filings.json").read_text(encoding="utf-8"))}
EX = [("20261103800087", "영업이익은 늘고 순이익은 적자"), ("20260428800061", "적자가 줄었지만 아직 적자"), ("20260730800288", "작년 이익이 거의 0"), ("20260205800646", "금융회사")]
ex = []
for no, tag in EX:
    f, r = facts[no], fil[no]
    e8 = lambda v: None if v is None else round(v / 1e8)
    ex.append({"no": no, "tag": tag, "name": f["name"], "q": f["quarter"], "dt": f["rcept_dt"],
               "raw": {"매출": [e8(r["revenue"]), e8(r["revenue_yoy_base"])], "영업이익": [e8(r["op"]), e8(r["op_yoy_base"])],
                       "순이익": [e8(r["ni"]), e8(r["ni_yoy_base"])], "지배주주 순이익": [e8(r.get("ni_owner")), e8(r.get("ni_owner_yoy_base"))]},
               "facts": {k: f[k] for k in ("op_dir", "op_yoy", "still_loss", "ni_dir", "ni_yoy", "ni_basis", "split", "financial", "rev_yoy", "margin_chg_pp", "basis")}})
DATA = json.dumps({"day": DAY, "blocks": blocks, "series": series, "ex": ex}, ensure_ascii=False)
n_cols = sum(len(b["cols"]) for b in blocks)
HTML = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>재무 숫자를 ML 입력 칸으로: 4단계 안내</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;600&display=swap" rel="stylesheet">
<style>__CSS__
.step-tag{display:inline-block;margin:0 auto 12px;padding:4px 12px;border-radius:999px;background:var(--primary,#0066cc);color:#fff;font-size:13px;font-weight:600;letter-spacing:0}
.center{text-align:center}
.cards{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:20px;margin-top:48px}
.card{background:#fff;border:1px solid var(--hairline,#e0e0e0);border-radius:18px;padding:24px}
.tile.light .card{background:#f5f5f7;border-color:transparent}
.tile.dark .card{background:#1d1d1f;border-color:#3a3a3c;color:#f5f5f7}
.card h3{margin:0 0 8px;font-size:19px;font-weight:600;letter-spacing:-.2px}
.card p{margin:0;font-size:15px;line-height:1.5;color:inherit;opacity:.86}
.card .n{font-size:13px;font-weight:600;color:var(--primary,#0066cc);margin-bottom:6px}
.tile.dark .card .n{color:#2997ff}
.pick{display:flex;flex-wrap:wrap;gap:8px;justify-content:center;margin-top:32px}
.pick button{font:inherit;font-size:14px;padding:8px 16px;border-radius:999px;border:1px solid #c7c7cc;background:#fff;color:#1d1d1f;cursor:pointer}
.pick button[aria-pressed=true]{background:#1d1d1f;color:#fff;border-color:#1d1d1f}
.pick button:focus-visible{outline:2px solid #0066cc;outline-offset:2px}
.flow{display:grid;grid-template-columns:minmax(0,1fr) 28px minmax(0,1fr) 28px minmax(0,1fr);gap:8px;align-items:stretch;margin-top:24px}
.flow .arrow{align-self:center;text-align:center;color:#86868b;font-size:22px}
.box{background:#fff;border:1px solid var(--hairline,#e0e0e0);border-radius:18px;padding:20px;min-width:0}
.box h4{margin:0 0 10px;font-size:14px;font-weight:600;color:#6e6e73}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;font-size:14px;line-height:1.5}
.kv dt{color:#6e6e73}.kv dd{margin:0;text-align:right;font-variant-numeric:tabular-nums;font-weight:500}
.kv dd.hi{color:#0066cc;font-weight:600}
table.t{width:100%;border-collapse:collapse;font-size:14px}
table.t th{text-align:left;font-weight:600;color:#6e6e73;padding:10px 8px;border-bottom:1px solid #e0e0e0}
table.t td{padding:9px 8px;border-bottom:1px solid #f0f0f0;vertical-align:top}
table.t td.r,table.t th.r{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.t code{font-size:13px;background:#f5f5f7;padding:1px 6px;border-radius:6px}
.note{max-width:760px;margin:32px auto 0;font-size:15px;line-height:1.55;color:#6e6e73}
.tile.dark .note{color:#a1a1a6}
.warn{max-width:760px;margin:32px auto 0;padding:16px 20px;border-radius:14px;background:#fff4e5;color:#7a4b00;font-size:15px;line-height:1.5}
@media (max-width:833px){.cards{grid-template-columns:1fr}.flow{grid-template-columns:1fr}.flow .arrow{transform:rotate(90deg)}h1{font-size:36px}h2{font-size:28px}}
</style></head><body>
<nav class="global-nav"><span class="brand">4팀 · 재무 에이전트</span><span class="links"><a href="#s1">STEP 1</a><a href="#s2">STEP 2</a><a href="#s3">STEP 3</a><a href="#s4">STEP 4</a><a href="#limit">한계</a></span></nav>
<main>
<section class="tile light hero"><div class="inner">
<p class="eyebrow">재무 에이전트 · 2026-12-19 기준</p>
<h1>재무 숫자를<br>ML 입력 칸으로</h1>
<p class="lead">공시와 시세에서 숫자를 뽑아, 코드로 계산한 날짜별 칸 __NCOLS__개를 용주 님께 넘깁니다. LLM은 계산에 쓰지 않았습니다.</p>
<ul class="findings">
<li><b>모든 칸은 그날 09:00 전에 공개된 자료로만 만듭니다.</b> 그날까지의 자료만으로 다시 계산해도 값이 같은지 블록마다 시험합니다.</li>
<li><b>판정(좋다·나쁘다)은 넘기지 않고 숫자를 넘깁니다.</b> 검토자 셋이 모두 판정보다 원래 숫자가 ML 입력으로 낫다고 봤습니다.</li>
<li><b>2026년 한 해 자료가 대부분입니다.</b> 이 칸들이 예측에 도움이 되는지는 아직 판단할 수 없습니다.</li>
</ul>
<div class="stats">
<div class="stat"><div class="stat-num">__NCOLS__</div><div class="stat-label">날짜별 칸 (블록 4개)</div></div>
<div class="stat"><div class="stat-num">1,345</div><div class="stat-label">읽은 분기 잠정실적 공시</div></div>
<div class="stat"><div class="stat-num">224</div><div class="stat-label">2026년 거래일</div></div>
<div class="stat"><div class="stat-num">126</div><div class="stat-label">통과한 자동 시험</div></div>
</div></div></section>

<section class="tile parchment" id="s1"><div class="inner">
<p class="center"><span class="step-tag">STEP 1</span></p>
<p class="eyebrow">어떤 자료에서 무엇을 뽑았나</p>
<h2>표에 있는 숫자만 뽑았습니다</h2>
<p class="lead">비정형 쪽은 PDF 본문을 읽지만, 재무 쪽은 답이 정해진 칸에 있는 숫자를 가져옵니다.</p>
<div class="cards">
<div class="card"><div class="n">공시 (DART)</div><h3>잠정실적과 정기보고서</h3><p>분기 잠정실적 1,345건에서 매출·영업이익·순이익과 전년 동기 값. 정기보고서에서 같은 분기의 확정 값. 접수일을 같이 가져와 "언제부터 알 수 있었나"를 정합니다.</p></div>
<div class="card"><div class="n">시세 (KRX)</div><h3>지수와 종목의 종가·시총</h3><p>지수 PER·PBR 10년치, 코스피 965종목의 일별 시총과 수익률. 시총은 회사 비중을 정하는 데 씁니다.</p></div>
<div class="card"><div class="n">증권사 일일 자료</div><h3>코스피 예상 EPS 한 줄</h3><p>한 증권사 일일 자료 첫 장의 예상 PER과 EPS 증가율 204일치. 지수 전체 값 하나이고 종목별 예상치는 없습니다.</p></div>
<div class="card"><div class="n">뽑지 않은 것</div><h3>공시의 글, 종목별 예상치</h3><p>인수·일회성 비용 같은 설명은 공시의 글에 있고 아직 읽지 않았습니다. 종목별 시장 예상치, 사업부 실적은 자료가 없습니다.</p></div>
</div>
<p class="note">읽다가 고친 것: 공시 끝 안내문을 표로 잘못 읽어 73건을 놓치던 문제를 고쳐 1,345건을 모두 읽습니다. 단위를 잘못 적은 공시 9건(예: 100배 큰 값)은 작년 보고 값과 견줘 버립니다.</p>
</div></section>

<section class="tile light" id="s2"><div class="inner">
<p class="center"><span class="step-tag">STEP 2</span></p>
<p class="eyebrow">어떤 규칙을 만들었나</p>
<h2>기준값 없이 숫자만으로 정해지는 규칙만 남겼습니다</h2>
<p class="lead">"±10%면 개선" 같은 규칙은 그 숫자의 근거가 없어서 뺐습니다. 자르는 일은 ML이 합니다.</p>
<div class="cards">
<div class="card"><div class="n">시점</div><h3>그날 09:00 전 자료만</h3><p>공시는 접수일 다음 거래일부터 씁니다. 무작위 20일을 골라 그날까지의 자료만으로 다시 계산해 전체 계산과 같은지 봅니다.</p></div>
<div class="card"><div class="n">빈칸</div><h3>없는 값은 0으로 채우지 않습니다</h3><p>값이 없으면 빈칸이고 "있음/없음" 표시를 따로 줍니다. 적자가 끼면 증감률(%)을 내지 않습니다. 영업이익 210건, 순이익 376건이 여기에 해당합니다.</p></div>
<div class="card"><div class="n">부호</div><h3>방향은 일곱 가지 이름으로</h3><p>증가, 감소, 흑자전환, 적자전환, 적자축소, 적자확대, 같음. 부호로만 정하고 크기는 숫자로 같이 줍니다.</p></div>
<div class="card"><div class="n">쏠림</div><h3>삼성전자·SK하이닉스를 뺀 값을 따로</h3><p>두 회사가 시총의 40~50%라 전체 합계는 두 회사 이야기가 됩니다. 뺀 값과 "이익이 늘어난 회사 비율"을 같이 줍니다.</p></div>
<div class="card"><div class="n">중복</div><h3>SK스퀘어는 합계에서 뺍니다</h3><p>이 회사의 영업이익(2분기 19.2조)은 지분을 가진 회사의 이익 몫입니다(지분법이익 19.3조). 넣으면 "두 회사 제외" 값이 +89%로 부풀고, 빼면 +58%입니다.</p></div>
<div class="card"><div class="n">업종</div><h3>금융회사는 매출과 이익률을 비웁니다</h3><p>은행·증권·보험의 매출은 평가손익이 섞여 제조업 매출과 뜻이 다릅니다. 재무제표 계정 구조로 32사를 가렸습니다.</p></div>
</div>
<p class="note">왜 LLM 판정을 뺐나: 판정 규칙을 세 번 고쳐 시험 점수는 만점이 됐지만, 규칙을 코드로 옮겨 전체 자료에 돌리자 시험이 못 본 문제(판정이 없는 구간 5%, 2026년 내내 붙는 꼬리표)가 나왔습니다. 애널리스트·회계사·퀀트 역할의 검토자 셋(Claude 하위 에이전트, 실제 전문가 아님)도 예측 입력으로는 원래 숫자가 낫다고 봤습니다.</p>
</div></section>

<section class="tile parchment" id="s3"><div class="inner">
<p class="center"><span class="step-tag">STEP 3</span></p>
<p class="eyebrow">공시 한 건이 어떻게 칸이 되나</p>
<h2>공시 → 회사별 사실 → 날짜별 칸</h2>
<p class="lead">실제 공시를 골라 따라가 보세요.</p>
<div class="pick" id="exPick" role="group" aria-label="공시 고르기"></div>
<div class="flow">
<div class="box"><h4>① 공시의 숫자 (억원, 당기 / 전년 동기)</h4><dl class="kv" id="exRaw"></dl></div>
<div class="arrow" aria-hidden="true">→</div>
<div class="box"><h4>② 코드가 정리한 사실</h4><dl class="kv" id="exFacts"></dl></div>
<div class="arrow" aria-hidden="true">→</div>
<div class="box"><h4>③ 날짜별 칸으로</h4><dl class="kv" id="exCols"></dl></div>
</div>
<p class="note" id="exNote"></p>
<div class="figs"><figure class="fig wide"><figcaption><div class="fig-title">합계는 공시가 쌓이면서 채워집니다</div><div class="fig-note">2026년 224일. 파란 선은 삼성전자·SK하이닉스를 뺀 영업이익 합계의 전년 대비(왼쪽 축), 회색 면은 합계에 들어간 회사의 시총 비율(오른쪽 축). 시즌 초에는 선이 비어 있습니다.</figcaption>
<div class="legend"><span><i style="background:#0066cc"></i>상위 2사 제외 증가율</span><span><i style="background:#c7c7cc;height:10px"></i>합계에 반영된 시총 비율</span></div>
<div class="chart" id="ch"><svg viewBox="0 0 980 300" role="img" aria-label="상위 2사 제외 영업이익 증가율과 반영 비율의 2026년 추이"></svg><div class="tip" id="tip"></div></div></figure></div>
</div></section>

<section class="tile light" id="s4"><div class="inner">
<p class="center"><span class="step-tag">STEP 4</span></p>
<p class="eyebrow">무엇이 나와서 ML로 갔나</p>
<h2>블록 넷, 칸 __NCOLS__개</h2>
<p class="lead">아래는 실제 하루(<span id="dayLbl"></span>)의 값입니다. 블록을 눌러 보세요.</p>
<div class="pick" id="blPick" role="group" aria-label="블록 고르기"></div>
<p class="note" id="blWhat" style="text-align:center"></p>
<div class="table-card" style="margin-top:24px"><table class="t"><thead><tr><th>칸</th><th>뜻</th><th class="r">이날 값</th></tr></thead><tbody id="blBody"></tbody></table></div>
<p class="note">파일은 블록마다 JSON과 CSV 하나씩, 설명서 하나씩입니다(<code>outputs/fin_v1/yongju/</code>). 회사·분기별 사실 표 1,184건은 <code>outputs/fin_v1/facts/</code>에 있고, 아직 날짜별 칸으로 모으지 않았습니다.</p>
</div></section>

<section class="tile dark" id="limit"><div class="inner">
<p class="eyebrow">쓰기 전에 알아야 할 것</p>
<h2>확인한 것과 아직 모르는 것</h2>
<div class="cards">
<div class="card"><div class="n">모르는 것</div><h3>예측에 도움이 되는지</h3><p>공시·예상 EPS·실적 숫자 블록은 2026년 한 해뿐이고, 실적 값은 사실상 시즌 네 번의 값입니다. 효과를 판단할 수 없습니다. 10년으로 늘리려면 2016~2025년 공시 목록을 새로 받아야 합니다.</p></div>
<div class="card"><div class="n">남은 문제</div><h3>지주회사와 상장 자회사의 중복</h3><p>모회사 연결 이익에 이미 든 상장 자회사 12곳을 빼면 "두 회사 제외" 증가율이 3~7%p 더 낮아집니다. 지배 관계를 자료로 확인하지 못해 적용하지 않았습니다.</p></div>
<div class="card"><div class="n">숫자에 없는 것</div><h3>인수·일회성 여부</h3><p>매출이 73% 뛴 회사가 사업이 커진 것인지 다른 회사를 합친 것인지는 숫자 세 줄로 알 수 없습니다. 공시의 글을 읽어야 하고, 그 글에 쓸 내용이 있는지는 아직 보지 않았습니다.</p></div>
<div class="card"><div class="n">확인한 것</div><h3>값이 원문과 맞는지</h3><p>잠정 값과 정기보고서 값을 전수 대조했습니다. 기준이 같은 998쌍의 94%가 1% 안으로 같고, 크게 다른 25쌍 중 20쌍은 4분기입니다(감사 전 값).</p></div>
</div></div></section>
</main>
<footer><div class="inner"><h3>자료와 방법</h3><ul>
<li>공시: OpenDART 잠정실적·정기보고서. 시세: KRX. 예상 EPS: 증권사 일일 자료 첫 장.</li>
<li>코드: <code>fin/index_block.py</code>, <code>fin/disclosure_block.py</code>, <code>fin/forward_block.py</code>, <code>fin/earnings_block.py</code>, <code>fin/facts.py</code>. 시험: <code>tests/</code> 126개.</li>
<li>검토: <code>reviews/fin_judge_rules_review_종합.md</code>. 검토자는 Claude 하위 에이전트입니다.</li></ul>
<p class="legal">이 페이지의 값은 파일에서 읽어 넣은 것입니다. 투자 판단의 근거로 쓰지 않습니다.</p></div></footer>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const pct = (v, d=1) => v == null ? '빈칸' : (v >= 0 ? '+' : '') + (v * 100).toFixed(d) + '%';
const won = v => v == null ? '없음' : v.toLocaleString('ko-KR');
const esc = s => String(s).replace(/[&<>]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
function pick(el, items, label, onPick) {
  items.forEach((it, i) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = label(it); b.setAttribute('aria-pressed', i === 0);
    b.onclick = () => { [...el.children].forEach(c => c.setAttribute('aria-pressed', c === b)); onPick(it); }; el.appendChild(b); });
  onPick(items[0]);
}
function showEx(e) {
  $('exRaw').innerHTML = Object.entries(e.raw).map(([k, v]) => `<dt>${k}</dt><dd>${won(v[0])} / ${won(v[1])}</dd>`).join('');
  const f = e.facts;
  const rows = [['영업이익 방향', f.op_dir, 1], ['영업이익 증감률', f.op_yoy == null ? '빈칸 (적자가 낌)' : pct(f.op_yoy)], ['당기 영업적자', f.still_loss ? '예' : '아니오'],
    ['순이익 방향 (' + (f.ni_basis || '없음') + ')', f.ni_dir, 1], ['순이익 증감률', f.ni_yoy == null ? '빈칸' : pct(f.ni_yoy)],
    ['영업·순이익 갈림', f.split || '없음', f.split ? 1 : 0], ['매출 증감률', f.financial ? '비움 (금융업)' : pct(f.rev_yoy)],
    ['이익률 변화', f.margin_chg_pp == null ? '비움' : (f.margin_chg_pp >= 0 ? '+' : '') + f.margin_chg_pp.toFixed(1) + '%p'], ['기준', f.basis]];
  $('exFacts').innerHTML = rows.map(r => `<dt>${r[0]}</dt><dd class="${r[2] ? 'hi' : ''}">${esc(r[1])}</dd>`).join('');
  const d = e.dt, day = `${d.slice(0,4)}-${d.slice(4,6)}-${d.slice(6)}`;
  $('exCols').innerHTML = `<dt>접수일</dt><dd>${day}</dd><dt>쓰기 시작하는 날</dt><dd class="hi">다음 거래일</dd><dt>실적 숫자 블록</dt><dd>영업이익이 합계에 더해짐</dd><dt>공시 블록</dt><dd>진행률이 이 회사 시총만큼 오름</dd><dt>회사별 사실 표</dt><dd>한 줄 추가</dd>`;
  $('exNote').textContent = `${e.name} ${e.q.replace('Q', '년 ').replace(/(\d)$/, '$1분기')} · 접수번호 ${e.no}. 원인(왜 순이익이 줄었나 등)은 이 숫자에 없어서 적지 않습니다.`;
}
pick($('exPick'), D.ex, e => `${e.name} · ${e.tag}`, showEx);
function showBl(b) {
  $('blWhat').textContent = `${b.name} 블록 (${b.ver}) · ${b.what} · 범위 ${b.range}`;
  $('blBody').innerHTML = b.cols.map(c => `<tr><td><code>${c.k}</code></td><td>${esc(c.d)}</td><td class="r">${c.v == null ? '빈칸' : c.v}</td></tr>`).join('');
}
$('dayLbl').textContent = D.day;
pick($('blPick'), D.blocks, b => `${b.name} · ${b.cols.length}칸`, showBl);
(function chart() {
  const svg = $('ch').querySelector('svg'), W = 980, H = 300, L = 56, R = 56, T = 16, B = 34, s = D.series, n = s.length;
  const x = i => L + (W - L - R) * i / (n - 1), ymax = 0.7, ymin = -0.2, y = v => T + (H - T - B) * (1 - (v - ymin) / (ymax - ymin)), yc = v => T + (H - T - B) * (1 - v);
  let g = '';
  [-0.2, 0, 0.2, 0.4, 0.6].forEach(v => { g += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${v === 0 ? '#86868b' : '#e8e8ed'}" stroke-width="1"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" font-size="12" fill="#6e6e73">${(v * 100).toFixed(0)}%</text>`; });
  [0, 0.5, 1].forEach(v => { g += `<text x="${W - R + 8}" y="${yc(v) + 4}" font-size="12" fill="#a1a1a6">${v * 100}%</text>`; });
  g += `<path d="M${x(0)},${yc(0)} ${s.map((p, i) => `L${x(i)},${yc(p.cov)}`).join(' ')} L${x(n - 1)},${yc(0)} Z" fill="#e8e8ed"/>`;
  let d = '', pen = false;
  s.forEach((p, i) => { if (p.ex2 == null) { pen = false; return; } d += (pen ? 'L' : 'M') + x(i) + ',' + y(Math.max(ymin, Math.min(ymax, p.ex2))) + ' '; pen = true; });
  g += `<path d="${d}" fill="none" stroke="#0066cc" stroke-width="2.5" stroke-linejoin="round"/>`;
  let last = '';
  s.forEach((p, i) => { const m = p.d.slice(5, 7); if (m !== last && i > 0 || i === 0) { g += `<text x="${x(i)}" y="${H - 10}" font-size="12" fill="#6e6e73">${+m}월</text>`; } last = m; });
  g += `<line id="cur" x1="0" x2="0" y1="${T}" y2="${H - B}" stroke="#1d1d1f" stroke-width="1" visibility="hidden"/>`;
  svg.innerHTML = g;
  const tip = $('tip'), cur = svg.querySelector('#cur');
  svg.addEventListener('mousemove', ev => { const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) / r.width * W, i = Math.max(0, Math.min(n - 1, Math.round((px - L) / (W - L - R) * (n - 1)))), p = s[i];
    cur.setAttribute('x1', x(i)); cur.setAttribute('x2', x(i)); cur.setAttribute('visibility', 'visible');
    tip.style.display = 'block'; tip.style.left = Math.min(r.width - 190, Math.max(0, x(i) / W * r.width + 10)) + 'px'; tip.style.top = '8px';
    tip.innerHTML = `<b>${p.d}</b><br>상위 2사 제외 ${pct(p.ex2)}<br>반영 비율 ${(p.cov * 100).toFixed(0)}%`; });
  svg.addEventListener('mouseleave', () => { tip.style.display = 'none'; cur.setAttribute('visibility', 'hidden'); });
})();
</script></body></html>"""
out = Path("outputs/fin_v1/재무_ML입력_4단계_안내.html")
out.write_text(HTML.replace("__CSS__", css).replace("__DATA__", DATA).replace("__NCOLS__", str(n_cols)), encoding="utf-8")
print(out, out.stat().st_size, n_cols, [(e["name"], e["q"]) for e in ex], max(p["ex2"] or 0 for p in series), min(p["ex2"] if p["ex2"] is not None else 0 for p in series))

"""저장된 아침 리포트를 그래프가 있는 HTML 한 장으로 만듭니다 (DB만 읽음, Claude 안 씀).

칸 순서는 그날 틀(evidence.frame)이 정하고, 문장 끝에는 근거 번호가 붙습니다.

실행: cd backend && .venv/bin/python -m app.report.render 2026-09-07 --out ../리포트.html
"""
import argparse
import json
import math
from datetime import date
from html import escape
from pathlib import Path

from app.report.charts import WINDOW, build_charts
from app.report.evidence import all_sentences
from app.report.store import load_report

W, H, L, R, T, B = 560, 250, 52, 112, 14, 28  # 그래프 크기와 여백 (오른쪽은 이름 자리)


def ticks(lo: float, hi: float) -> list[float]:
    """눈금 4개 안팎 (1·2·5 단위)."""
    raw = (hi - lo) / 4 or 1
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
    return [round(i * step, 6) for i in range(math.ceil(lo / step), math.floor(hi / step) + 1)]


def spread(ys: list[float], gap: float = 15) -> list[float]:
    """겹치는 이름표를 위아래로 떼어 놓습니다. 그래프 밖으로 나가면 전체를 안으로 밉니다."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    over = max(0, max(out) - (H - B)) if out else 0
    return [y - over for y in out]


def fmt(v: float, kind: str) -> str:
    """그래프 값 글자. 변화는 +·- 를 붙입니다."""
    return {"pct": f"{v:+.1f}%", "bp": f"{v:+.0f}bp", "sum": f"{v:+.1f}조"}.get(kind, f"{v:,.1f}" if v < 1000 else f"{v:,.0f}")


def chart_svg(title: str, kind: str, series: list[dict], ranges: list[dict] | None = None) -> str:
    """선 그래프 하나 (SVG + 마우스 값 보기용 자료 + 표). ranges = 예측 구간 막대 [{date, lo, hi, mid, label}]."""
    ranges = ranges or []
    days = sorted({d for s in series for d, _ in s["points"]} | {r["date"] for r in ranges})
    nums = [v for s in series for _, v in s["points"]] + [x for r in ranges for x in (r["lo"], r["hi"])]
    lo, hi = min(nums), max(nums)
    if kind in ("pct", "bp", "sum"):
        lo, hi = min(lo, 0), max(hi, 0)
    pad = (hi - lo) * 0.06 or 1
    lo, hi = lo - pad, hi + pad
    span = (days[-1] - days[0]).days or 1
    x = lambda d: round(L + (d - days[0]).days / span * (W - L - R), 1)
    y = lambda v: round(T + (hi - v) / (hi - lo) * (H - T - B), 1)
    svg = [f'<line class="{"zero" if t == 0 else "grid"}" x1="{L}" x2="{W - R}" y1="{y(t)}" y2="{y(t)}"/>'
           f'<text x="{L - 6}" y="{y(t) + 4}" text-anchor="end">{t:,.10g}</text>' for t in ticks(lo, hi)]
    shown = [days[0], days[len(days) // 2], days[-1]]
    svg += [f'<text x="{x(d)}" y="{H - 8}" text-anchor="middle">{d.month}/{d.day}</text>' for d in shown]
    for i, s in enumerate(series, 1):
        pts = " ".join(f"{x(d)},{y(v)}" for d, v in s["points"])
        d, v = s["points"][-1]
        svg.append(f'<polyline class="s{i}" points="{pts}"/><circle class="f{i}" cx="{x(d)}" cy="{y(v)}" r="4"/>')
    if ranges:
        svg += [f'<line class="range" x1="{x(r["date"])}" x2="{x(r["date"])}" y1="{y(r["lo"])}" y2="{y(r["hi"])}"/>'
                f'<circle class="f2" cx="{x(r["date"])}" cy="{y(r["mid"])}" r="4"/>' for r in ranges]
        svg.append(f'<text class="name" x="{W - R + 12}" y="{y(ranges[-1]["mid"]) + 4}">예측 범위</text>')
    else:
        ends = spread([y(s["points"][-1][1]) for s in series])
        svg += [f'<text class="name" x="{W - R + 8}" y="{ey + 4}">{escape(s["name"])}</text>' for s, ey in zip(series, ends)]
    svg.append(f'<line class="cross" y1="{T}" y2="{H - B}" visibility="hidden"/>')
    by = [dict(s["points"]) for s in series]
    hover = [{"x": x(d), "t": f"{d.month}/{d.day}", "v": [fmt(m[d], kind) if d in m else None for m in by]}
             for d in days if any(d in m for m in by)]
    hover += [{"x": x(r["date"]), "t": r["label"], "v": [f'{r["lo"]:,.0f}~{r["hi"]:,.0f} (가운데 {r["mid"]:,.0f})']} for r in ranges]
    legend = "".join(f'<span><i class="b{i}"></i>{escape(s["name"])} <b>{fmt(s["points"][-1][1], kind)}</b></span>'
                     for i, s in enumerate(series, 1))
    if ranges:
        legend += '<span><i class="b2"></i>예측 가운데 값과 90% 범위</span>'
    rows = "".join(f'<tr><td>{h["t"]}</td>' + "".join(f"<td>{v or '-'}</td>" for v in h["v"]) + "</tr>" for h in hover)
    head = "".join(f"<th>{escape(s['name'])}</th>" for s in series)
    data = escape(json.dumps({"names": [s["name"] for s in series], "rows": hover}, ensure_ascii=False))
    return (f'<figure class="card"><figcaption>{escape(title)}</figcaption><div class="legend">{legend}</div>'
            f'<div class="plot" data-chart="{data}"><svg viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)} 그래프">'
            f'{"".join(svg)}</svg><div class="tip" hidden></div></div>'
            f'<details><summary>숫자로 보기</summary><div class="scroll"><table><tr><th>날짜</th>{head}</tr>{rows}</table></div></details></figure>')


def _delta(r: dict) -> str:
    """등락 칸: 한국식으로 오르면 빨강 ▲, 내리면 파랑 ▼. 금리는 %p 로 씁니다."""
    cls, arrow = ("up", "▲") if r["change"] > 0 else ("down", "▼") if r["change"] < 0 else ("", "―")
    text = (f'{abs(r["change"]):.2f}%p' if r["name"].startswith(("국고채", "미 국채"))
            else f'{abs(r["change"]):,.2f} ({abs(r["change_pct"]):.2f}%)')
    return f'<td class="{cls}">{arrow} {text}</td>'


def price_table(rows: list[dict]) -> str:
    """지수·환율·금리 표."""
    body = "".join(f'<tr><td>{escape(r["name"])}</td><td>{r["close"]:,.2f}</td>{_delta(r)}</tr>' for r in rows)
    return f'<div class="scroll"><table><tr><th>이름</th><th>값</th><th>등락</th></tr>{body}</table></div>'


def sector_table(rows: list[dict]) -> str:
    """코드가 고른 업종 표."""
    cell = lambda v, unit: f'<td class="{"up" if v > 0 else "down" if v < 0 else ""}">{v:+.2f}{unit}</td>'
    body = "".join(f'<tr><td>{escape(r["name"])}</td>{cell(r["change_pct"], "%")}{cell(r["excess_pct"], "%p")}<td>{r["mentions"]}건</td><td>{r["score"]}</td></tr>'
                   for r in rows)
    return ('<p class="sub">코스피와 다르게 움직인 폭(50점)과 리포트 제목·뉴스에 나온 횟수(50점)로 코드가 매일 3개를 고릅니다.</p>'
            f'<div class="scroll"><table><tr><th>업종</th><th>어제 등락</th><th>코스피 대비</th><th>나온 글</th><th>점수</th></tr>{body}</table></div>')


def flow_table(rows: list[dict]) -> str:
    """투자자별 순매수 표 (억 원)."""
    cell = lambda v: f'<td class="{"up" if v > 0 else "down" if v < 0 else ""}">{v:+,}</td>'
    body = "".join(f'<tr><td>{r["market"]} {r["who"]}</td>{cell(r["net_eok"])}{cell(r["net_5d_eok"])}</tr>' for r in rows)
    return f'<div class="scroll"><table><tr><th>순매수 (억 원)</th><th>하루</th><th>최근 5일 합</th></tr>{body}</table></div>'


def render(body: dict, charts: dict) -> str:
    """리포트 JSON(evidence 칸 있음) + 그래프 값 → HTML 한 장. 칸 설명은 docs/report-format.md 1번 표."""
    e, ev = escape, body["evidence"]
    sec, frame, led = ev["sections"], ev["frame"], {r["id"]: r for r in ev["ledger"]}

    def tag(i: str) -> str:
        r = led[i]
        who = f' {r["name"].split(" 「")[0]} {int(r["date"][5:7])}/{int(r["date"][8:10])}' if "doc_id" in r else ""
        return f'<a class="cite" href="#{i}" title="{e(r["name"])} {e(r["text"])} ({r["date"]})">{i}{e(who)}</a>'

    def prose(ss: list[dict]) -> str:
        """문장 + 근거 번호. 같은 근거가 이어지면 마지막 문장 뒤에 한 번만 적습니다."""
        return " ".join(e(s["text"]) + ("" if n and n["evidence"] == s["evidence"] else " " + "".join(map(tag, s["evidence"])))
                        for s, n in zip(ss, [*ss[1:], None]))
    g = {c["id"]: chart_svg(f'{c["title"]}' + ("" if c["kind"] == "level" else f' ({c["unit"]}, {charts["start"]:%m/%d} = 0)'),
                            c["kind"], c["series"]) for c in charts["charts"]}
    grid = lambda *ids: '<div class="grid">' + "".join(g.get(i, "") for i in ids) + "</div>"
    p = body["prediction"]
    ranges = [{"date": date.fromisoformat(h["target_date"]), "lo": h["range90"][0], "hi": h["range90"][1], "mid": h["q50"],
               "label": f'{h["target_date"][5:].replace("-", "/")} (D+{h["h"]})'} for h in p.get("horizons", []) if h["range90"]]
    fan = chart_svg("KOSPI 최근 종가와 예측 범위", "level", [{"name": "KOSPI 종가", "points": charts["kospi"]}], ranges) if ranges else ""
    macro = " · ".join(f'{e(m["name"])} {m["value"]}{m["unit"]}' for m in body["macro"])
    items = lambda key, name: "".join(f'<li><b>{e(i[name])}</b><br>{prose(i["sentences"])}</li>' for i in sec[key])
    part = {
        "forecast": f'<section><h2>오늘 예측</h2><p>{prose(sec["forecast"])}</p><div class="grid">{fan}</div></section>',
        "yesterday": f'<section><h2>어제 한국 장과 자금 흐름</h2><div class="grid"><div>{price_table(body["korea"])}<p class="sub">{macro}</p></div>'
                     f'{flow_table(body["flows"])}</div><p>{prose(sec["yesterday"])}</p>{grid("korea", "flows")}</section>',
        "overnight": f'<section><h2>간밤 미국·글로벌</h2>{price_table(body["overnight"]) if body["overnight"] else "<p>반영할 간밤 미국 장 자료가 없습니다.</p>"}'
                     f'<p>{prose(sec["us_impact"])}</p>{grid("us", "vix")}</section>',
        "factors": f'<section><h2>오늘 볼 요인</h2><ol>{items("factors", "title")}</ol></section>',
        "sectors": f'<section><h2>{"오늘 볼 업종" if body.get("sector_rank") else "섹터"}</h2>{sector_table(body["sector_rank"]) if body.get("sector_rank") else ""}<ul>{items("sectors", "name")}</ul></section>' if sec["sectors"] else "",
        "risks": f'<section><h2>조심할 점</h2><ul>{"".join(f"<li>{prose(r)}</li>" for r in sec["risks"])}</ul></section>',
    }
    main_html = "\n".join(part[k] for k in frame["order"])
    used = {i for s in all_sentences(sec) for i in s["evidence"]}
    ledger = "".join(f'<tr id="{i}"><td>{i}</td><td class="wrap">{e(r["name"])}</td><td class="wrap">{e(r["text"])}</td><td>{e(r["src"])}</td><td>{r["date"]}</td></tr>'
                     for i, r in led.items() if i in used)
    checks = "".join(f'<tr><td>{e(c["name"])}</td><td>{e(c["detail"])}</td><td>{"통과" if c["ok"] else "실패"}</td></tr>' for c in ev["checks"])
    fixed = "".join(f'<li>{e(r["where"])}: {e(r["why"])}</li>' for r in ev["replaced"])
    by_code = body["check"].get("writer") == "코드"
    return f"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>아침 시황 리포트 {body["as_of"]}</title><style>{CSS}</style></head><body><main>
<header><p class="sub">아침 시황 리포트 · {body["as_of"]} 장 시작 전</p><h1>{prose(sec["one_line"])}</h1>
<p class="sub">한국 자료: {e(body["cutoff"]["한국"])} · 미국 자료: {e(body["cutoff"]["미국·글로벌"])}{" · 뉴스: " + e(body["cutoff"]["뉴스"]) if "뉴스" in body["cutoff"] else ""}</p>
<p class="frame"><b>오늘의 틀: {frame["name"]}</b> {e(frame["why"])}{" AI를 쓸 수 없어 표와 예측 값만으로 코드가 쓴 리포트입니다." if by_code else ""}</p></header>
{main_html}
<section><h2>환율·금리·원자재 변화 (최근 {WINDOW}거래일)</h2>{grid("fx", "rates", "commodities").replace("grid", "grid three", 1)}</section>
<section><h2>근거 목록</h2><p class="sub">본문 문장 끝의 번호입니다. 같은 근거가 이어지면 마지막 문장에만 적었습니다. 번호는 숫자와 이름을 맞춰 코드가 붙입니다.</p>
<div class="scroll"><table class="ledger"><tr><th>번호</th><th>근거</th><th>값</th><th>자료</th><th>날짜</th></tr>{ledger}</table></div></section>
<section><h2>코드 점검</h2><div class="scroll"><table><tr><th>점검</th><th>결과</th><th>판정</th></tr>{checks}</table></div>
<p class="sub">점검에 걸려 뺀 문장 {len(ev["replaced"])}개</p>{f'<ul class="sub">{fixed}</ul>' if fixed else ""}
<p class="sub">표와 그래프의 숫자는 AI가 아니라 코드가 DB에서 계산 · 투자 권유가 아닌 학습용 리포트</p></section>
</main><script>{JS}</script></body></html>"""


CSS = """:root{--bg:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;--up:#c9282d;--down:#1b64be;
--c1:#257de0;--c2:#f47230;--c3:#00b894;--c4:#f2a600;color-scheme:light}
@media(prefers-color-scheme:dark){:root{--bg:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--grid:#303030;--axis:#474747;--up:#f0787a;--down:#6aabf1;
--c1:#338ced;--c2:#e76624;--c3:#00a888;--c4:#d28e05;color-scheme:dark}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,-apple-system,"Apple SD Gothic Neo","Malgun Gothic",sans-serif;word-break:keep-all}
main{max-width:1040px;margin:auto;padding:32px 20px 64px}h1{font-size:1.45rem;line-height:1.45;margin:.3em 0}h2{font-size:1.15rem;margin:2.2em 0 .7em}
.sub{color:var(--ink2);font-size:.88rem;margin:.4em 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:16px;align-items:start}.grid>.card:only-child{max-width:620px}
.card{margin:0;background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:14px}figcaption{font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:2px 14px;font-size:.85rem;color:var(--ink2);margin:4px 0}.legend b{color:var(--ink)}.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}
table{border-collapse:collapse;width:100%;background:var(--card);font-variant-numeric:tabular-nums;font-size:.93rem}th,td{padding:6px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--ink2);font-weight:500}th:first-child,td:first-child{text-align:left}.scroll{overflow-x:auto}.up{color:var(--up)}.down{color:var(--down)}
li{margin:.6em 0}.cite{font-size:.72rem;font-weight:400;color:var(--down);text-decoration:none;margin-right:5px;white-space:nowrap}
.frame{background:var(--card);border:1px solid var(--grid);border-radius:8px;padding:10px 14px;font-size:.93rem}.ledger td,.ledger th{text-align:left}.wrap{white-space:normal}tr:target{outline:2px solid var(--c1)}details{font-size:.85rem;margin-top:6px}summary{cursor:pointer;color:var(--ink2)}details .scroll{max-height:240px;overflow:auto}
.plot{position:relative}svg{width:100%;height:auto;display:block}svg text{font-size:12px;fill:var(--ink2)}svg .name{fill:var(--ink)}
svg .grid{stroke:var(--grid)}svg .zero{stroke:var(--axis)}svg .cross{stroke:var(--axis);stroke-dasharray:3 3}polyline{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.s1{stroke:var(--c1)}.s2{stroke:var(--c2)}.s3{stroke:var(--c3)}.s4{stroke:var(--c4)}circle{stroke:var(--card);stroke-width:2}.f1{fill:var(--c1)}.f2{fill:var(--c2)}.f3{fill:var(--c3)}.f4{fill:var(--c4)}
.b1{background:var(--c1)}.b2{background:var(--c2)}.b3{background:var(--c3)}.b4{background:var(--c4)}.range{stroke:var(--c2);stroke-width:8;stroke-linecap:round;opacity:.35}
.tip{position:absolute;top:0;background:var(--card);border:1px solid var(--axis);border-radius:6px;padding:6px 9px;font-size:.82rem;pointer-events:none;white-space:nowrap;box-shadow:0 2px 8px #0002}
@page{size:A4;margin:12mm}
@media print{:root{--bg:#fff}main{padding:8px 0 0}table{break-inside:avoid}h2{margin-top:1.5em}*{print-color-adjust:exact;-webkit-print-color-adjust:exact}.card,tr,li,figure{break-inside:avoid}h2,h3{break-after:avoid}details{display:none}body{font-size:13px}.grid{grid-template-columns:1fr 1fr}.three{grid-template-columns:1fr 1fr 1fr}table.ledger{break-inside:auto;font-size:11px}.ledger td{padding:3px 8px}.ledger td:nth-child(3){min-width:210px}}"""

JS = """document.querySelectorAll('.plot').forEach(p=>{const d=JSON.parse(p.dataset.chart),s=p.querySelector('svg'),c=p.querySelector('.cross'),t=p.querySelector('.tip');
p.addEventListener('pointermove',e=>{const b=s.getBoundingClientRect(),k=s.viewBox.baseVal.width/b.width,x=(e.clientX-b.left)*k;
const r=d.rows.reduce((a,q)=>Math.abs(q.x-x)<Math.abs(a.x-x)?q:a);c.setAttribute('x1',r.x);c.setAttribute('x2',r.x);c.setAttribute('visibility','visible');
t.replaceChildren();const h=document.createElement('b');h.textContent=r.t;t.append(h);
r.v.forEach((v,i)=>{if(v){const l=document.createElement('div');l.textContent=(r.t.includes('D+')?'예측':d.names[i])+' '+v;t.append(l)}});
t.hidden=false;const px=r.x/k;t.style.left=(px>b.width/2?px-t.offsetWidth-10:px+10)+'px'});
p.addEventListener('pointerleave',()=>{t.hidden=true;c.setAttribute('visibility','hidden')})})"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("as_of", type=date.fromisoformat)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    body = load_report(args.as_of)
    if body is None:
        raise SystemExit(f"{args.as_of} 아침 리포트가 DB에 없습니다.")
    args.out.write_text(render(body, build_charts(args.as_of)), encoding="utf-8")
    print(f"저장: {args.out}")


if __name__ == "__main__":
    main()

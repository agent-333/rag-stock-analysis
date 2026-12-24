"""발표 스크립트(docs/발표_스크립트.md)를 읽기 좋은 HTML 페이지로 바꿉니다.

실행: python backend/script_page.py        -> docs/발표_스크립트.html
      python backend/script_page.py v2     -> docs/발표_스크립트_v2.html (Index_AnalysisForecast.html 용)
      python backend/script_page.py mid    -> docs/중간발표_스크립트_2026.12.22.html (중간발표_2026.12.22.html 용, 15분)
결과: DESIGN.md 양식, 인쇄용 스타일 포함
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "docs" / "발표_스크립트.md"
OUT = ROOT / "docs" / "발표_스크립트.html"
HOME = "KOSPI_Index_AnalysisForecast.html"
SUBTITLE = "KOSPI 데이터 분석과 예측"

CSS = """
:root{--ink:#1d1d1f;--muted:#6e6e73;--line:#d2d2d7;--parchment:#f5f5f7;--accent:#0066cc;--canvas:#fff}
*{box-sizing:border-box}
html{scroll-behavior:smooth;scroll-padding-top:110px}
body{margin:0;background:var(--canvas);color:var(--ink);font:400 17px/1.6 "Google Sans","Google Sans Flex","Noto Sans KR",system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;word-break:keep-all}
a{color:var(--accent);text-decoration:none}
a:hover{text-decoration:underline}
.gnav{background:#000;color:#f5f5f7;height:44px;display:flex;align-items:center;justify-content:center;font-size:12px}
.gnav .in{width:100%;max-width:1020px;padding:0 22px;display:flex;gap:28px;align-items:center}
.gnav a{color:#f5f5f7;opacity:.85}
.gnav .brand{font-weight:600;opacity:1;margin-right:auto}
.sub{position:sticky;top:0;z-index:5;background:rgba(255,255,255,.8);backdrop-filter:saturate(180%) blur(20px);
  -webkit-backdrop-filter:saturate(180%) blur(20px);border-bottom:1px solid var(--line)}
.sub .in{max-width:1020px;margin:0 auto;padding:10px 22px;display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;font-size:13px}
.sub .name{font-weight:600;font-size:17px;margin-right:auto}
.sub a{color:var(--ink)}
.pill{font:inherit;font-size:13px;border:1px solid var(--accent);color:var(--accent);background:transparent;border-radius:980px;
  padding:6px 16px;cursor:pointer}
.pill[aria-pressed=true]{background:var(--accent);color:#fff}
header.hero{background:var(--parchment);padding:64px 22px 56px;text-align:center}
header.hero h1{font-size:48px;line-height:1.1;font-weight:600;letter-spacing:-.02em;margin:0 0 12px}
header.hero p{font-size:21px;color:var(--muted);margin:0}
main{max-width:780px;margin:0 auto;padding:8px 22px 80px}
h1.part{font-size:34px;font-weight:600;letter-spacing:-.01em;margin:72px 0 8px;padding-top:8px}
h2{font-size:26px;font-weight:600;margin:56px 0 14px;padding-bottom:10px;border-bottom:1px solid var(--line)}
h3{font-size:20px;font-weight:600;margin:0 0 10px;display:flex;align-items:center;gap:10px;flex-wrap:wrap}
p{margin:0 0 12px}
ul,ol{margin:0 0 12px;padding-left:22px}
li{margin:4px 0}
code{font:14px/1.4 ui-monospace,Consolas,monospace;background:var(--parchment);border-radius:5px;padding:1px 6px}
hr{border:0;border-top:1px solid var(--line);margin:48px 0}
blockquote{margin:0 0 16px;padding:22px 26px;background:var(--parchment);border-radius:18px;font-size:19px;font-weight:500}
.notes{color:var(--muted);font-size:15px}
.item{margin:0 0 34px;break-inside:avoid}
.star{font-size:12px;font-weight:600;color:#fff;background:var(--accent);border-radius:980px;padding:3px 10px}
.screen{font-size:14px;color:var(--muted);margin:0 0 10px}
.screen b{color:var(--ink);font-weight:600;margin-right:6px}
.say{background:var(--parchment);border-radius:18px;padding:20px 24px}
.say .lab{font-size:12px;font-weight:600;color:var(--muted);letter-spacing:.04em;margin:0 0 8px}
.say p{font-size:18px;line-height:1.7}
.say p:last-child{margin:0}
.tip{font-size:14px;color:var(--muted);margin:10px 0 0;padding-left:2px}
.tip b{color:var(--accent);font-weight:600;margin-right:6px}
.point{margin:12px 0 0;padding:14px 18px;border:2px solid var(--accent);border-radius:14px;font-size:17px;font-weight:600;line-height:1.5}
.point b{display:inline-block;margin-right:10px;padding:2px 10px;border-radius:980px;background:var(--accent);color:#fff;font-size:12px;font-weight:600;vertical-align:2px}
.say strong{background:#dbeafb;border-radius:4px;padding:1px 3px;font-weight:600}
.say .act{display:block;margin:0 0 4px;font-size:13px;font-weight:600;color:var(--accent)}
.tablewrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{text-align:left;vertical-align:top;padding:12px 14px;border-bottom:1px solid var(--line)}
th{font-weight:600;color:var(--muted);font-size:13px}
td:first-child{font-weight:600;min-width:210px}
footer{background:var(--parchment);color:var(--muted);font-size:12px;padding:22px;text-align:center}
body.only .item:not(.key){display:none}
@media (max-width:640px){header.hero h1{font-size:34px}header.hero p{font-size:18px}.say p{font-size:17px}td:first-child{min-width:130px}}
@media print{.gnav,.sub,footer{display:none}header.hero{padding:0 0 16px;background:none;text-align:left}
  header.hero h1{font-size:26px}body{font-size:12pt}main{max-width:none;padding:0}
  .say,blockquote{background:none;border:1px solid var(--line)}h1.part{break-before:page;margin-top:0}}
"""

JS = """
const b=document.getElementById('only');
b.addEventListener('click',()=>{const on=document.body.classList.toggle('only');b.setAttribute('aria-pressed',on);});
"""


def inline(text: str) -> str:
    """굵은 글씨, 코드 표시를 HTML로 바꿉니다."""
    t = html.escape(text, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)


def say_line(text: str) -> str:
    """말하기 한 줄. 맨 앞의 (괄호)는 화면에서 누를 곳이라 따로 표시합니다."""
    m = re.match(r"\(([^)]+)\)\s*(.*)", text)
    if not m:
        return inline(text)
    return f'<span class="act">▶ {inline(m.group(1))}</span>{inline(m.group(2))}'


def render_list(lines: list[str]) -> str:
    """글머리표 목록(안쪽에 번호 목록 한 단계)을 HTML로 바꿉니다."""
    out, sub = ["<ul>"], []

    def flush() -> None:
        if sub:
            out.append("<ol>" + "".join(f"<li>{inline(s)}</li>" for s in sub) + "</ol></li>")
            sub.clear()
        elif len(out) > 1:
            out.append("</li>")

    for ln in lines:
        m = re.match(r"\s+\d+\.\s+(.*)", ln)
        if m:
            sub.append(m.group(1))
        else:
            flush()
            out.append(f"<li>{inline(ln.lstrip()[2:])}")
    flush()
    return "".join(out) + "</ul>"


def render_table(lines: list[str]) -> str:
    """표를 HTML로 바꿉니다."""
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")] for ln in lines]
    head, body = rows[0], rows[2:]
    return ('<div class="tablewrap"><table><thead><tr>' + "".join(f"<th>{inline(c)}</th>" for c in head) +
            "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body) +
            "</tbody></table></div>")


def build() -> str:
    """마크다운을 읽어 완성된 HTML 문서를 돌려줍니다."""
    blocks = [b.split("\n") for b in re.split(r"\n\s*\n", SRC.read_text(encoding="utf-8").strip())]
    body: list[str] = []
    nav: list[tuple[str, str]] = []
    title, lead, notes = "", "", ""
    open_item = False
    n_h2 = 0

    def close_item() -> None:
        nonlocal open_item
        if open_item:
            body.append("</section>")
            open_item = False

    for i, lines in enumerate(blocks):
        first = lines[0]
        if first.startswith("# ") and not title:
            title = first[2:]
        elif first.startswith("대상 페이지"):
            lead = "<br>".join(inline(x) for x in lines)
        elif first.startswith("# "):
            close_item()
            pid = f"part{len([x for x in nav if x[0].startswith('part')]) + 1}"
            nav.append((pid, first[2:].split(".")[0]))
            body.append(f'<h1 class="part" id="{pid}">{inline(first[2:])}</h1>')
        elif first.startswith("## "):
            close_item()
            n_h2 += 1
            hid = f"s{n_h2}"
            m = re.match(r"(메뉴 \d)", first[3:])
            if m:
                nav.append((hid, m.group(1)))
            elif first[3:].startswith("부록") or first.startswith("# 부록"):
                nav.append((hid, "부록"))
            body.append(f'<h2 id="{hid}">{inline(first[3:])}</h2>')
        elif first.startswith("### "):
            close_item()
            text = first[4:]
            key = "★" in text
            text = text.replace("★", "").strip()
            body.append(f'<section class="item{" key" if key else ""}"><h3>{inline(text)}'
                        + ('<span class="star">핵심</span>' if key else "") + "</h3>")
            open_item = True
        elif first.startswith("**화면**"):
            body.append(f'<p class="screen"><b>화면</b>{inline(first.split(":", 1)[1].strip())}</p>')
        elif first.strip() == "**말하기**":
            paras = "".join(f"<p>{say_line(x.strip().strip(chr(34)))}</p>" for x in lines[1:])
            body.append(f'<div class="say"><p class="lab">말하기</p>{paras}</div>')
        elif first.startswith("**강조**"):
            body.append(f'<p class="point"><b>강조</b>{inline(first.split(":", 1)[1].strip())}</p>')
        elif first.startswith("**팁**"):
            body.append(f'<p class="tip"><b>팁</b>{inline(first.split(":", 1)[1].strip())}</p>')
        elif first.startswith(">"):
            body.append("<blockquote>" + inline(" ".join(x.lstrip("> ") for x in lines)) + "</blockquote>")
        elif first.startswith("|"):
            body.append(render_table(lines))
        elif first.startswith("- "):
            if not body:
                notes = render_list(lines)
            else:
                body.append(render_list(lines))
        elif first.strip() == "---":
            continue
        else:
            body.append("<p>" + "<br>".join(inline(x) for x in lines) + "</p>")
    close_item()

    # 부록은 '# 부록' 제목이라 part 로 잡히므로 이름을 정리합니다.
    nav = [(a, "부록" if b.startswith("부록") else b) for a, b in nav]
    links = "".join(f'<a href="#{a}">{html.escape(b)}</a>' for a, b in nav)
    return f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Google+Sans:wght@400;500;600;700&family=Noto+Sans+KR:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<nav class="gnav"><div class="in"><a class="brand" href="{HOME}">RAG Stock Analysis</a><a href="{HOME}">홈페이지로</a></div></nav>
<div class="sub"><div class="in"><span class="name">발표 스크립트</span>{links}
<button class="pill" id="only" aria-pressed="false">★ 핵심만 보기</button>
<button class="pill" onclick="window.print()">인쇄 · PDF</button></div></div>
<header class="hero"><h1>발표 스크립트</h1><p>{SUBTITLE}</p></header>
<main><p class="notes">{lead}</p><div class="notes">{notes}</div>
{''.join(body)}</main>
<footer>이 자료는 분석 방법을 연습하기 위해 만든 것이며, 투자 권유가 아닙니다.</footer>
<script>{JS}</script></body></html>"""


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "v2":
        SRC = ROOT / "docs" / "발표_스크립트_v2.md"
        OUT = ROOT / "docs" / "발표_스크립트_v2.html"
        HOME = "Index_AnalysisForecast.html"
        SUBTITLE = "KOSPI·NASDAQ 지수 분석과 예측 (v2)"
    elif len(sys.argv) > 1 and sys.argv[1] == "mid":
        SRC = ROOT / "docs" / "중간발표_스크립트.md"
        OUT = ROOT / "docs" / "중간발표_스크립트_2026.12.22.html"
        HOME = "중간발표_2026.12.22.html"
        SUBTITLE = "4조 중간발표 · 15분"
    OUT.write_text(build(), encoding="utf-8")
    print(f"저장: {OUT} ({OUT.stat().st_size // 1024} KB)")

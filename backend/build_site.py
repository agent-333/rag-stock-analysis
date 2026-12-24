"""따로 만든 부분들을 홈페이지 파일로 합칩니다. 위쪽 메뉴로 화면이 바뀝니다.

실행: python backend/build_site.py            (전부 만듭니다)
      python backend/build_site.py kospi|nasdaq|workflow|service|index   (하나만)
결과 (docs 폴더):
  Index_AnalysisForecast.html           상위 페이지. 아래 네 파일을 탭으로 묶어 보여 줍니다 (같은 폴더에 함께 있어야 합니다).
  Workflow.html                         서비스 워크플로우
  KOSPI_Index_AnalysisForecast_v2.html  메뉴 4개 (데이터·EDA, 가공·관계 분석, 예측 모델, 실사례 검증)
  NASDAQ_Index_AnalysisForecast_v2.html 메뉴 4개 (같은 구성)
  Service.html                          서비스 화면

먼저 실행되어 있어야 하는 것:
  KOSPI : analysis/run_all.py, kospi_forecast_agent/main.py --mode full
  NASDAQ: us_market.py, kospi_forecast_agent/main.py --mode full --config configs/experiment_nasdaq.yaml
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from data_paths import BACKEND_DIR

sys.path.insert(0, str(BACKEND_DIR / "analysis"))
sys.path.insert(0, str(BACKEND_DIR / "kospi_forecast_agent"))

import eda_krx7  # noqa: E402
import make_page as model_page  # noqa: E402  (kospi_forecast_agent/make_page.py)

DOCS = BACKEND_DIR.parent / "docs"
INDEX_SITE = DOCS / "Index_AnalysisForecast.html"
WORKFLOW_SITE = DOCS / "Workflow.html"
KOSPI_SITE = DOCS / "KOSPI_Index_AnalysisForecast_v2.html"
NASDAQ_SITE = DOCS / "NASDAQ_Index_AnalysisForecast_v2.html"
SERVICE_SITE = DOCS / "Service.html"
NASDAQ_CONFIG = BACKEND_DIR / "kospi_forecast_agent" / "configs" / "experiment_nasdaq.yaml"
Part = tuple[dict, str, str, str]  # (차트 데이터, 본문, 보조 메뉴, 바닥글)
LEGAL = '<p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'

# 화면 글자에서 'KRX' 라는 말 대신 '국내 시장 자료' 를 씁니다. 위에서부터 차례로 적용합니다.
# (파일·폴더 이름처럼 소문자 krx 나 KRX_ 로 이어지는 이름은 건드리지 않습니다.)
KRX_RULES: list[tuple[str, str]] = [
    (r"한국거래소\(KRX\) Open API, KRX 정보데이터시스템", "한국거래소 공개 자료(Open API, 정보데이터시스템)"),
    (r"한국거래소\(KRX\) Open API", "한국거래소 공개 자료(Open API)"),
    (r"KRX Open API", "한국거래소 공개 자료(Open API)"),
    (r"KRX 정보데이터시스템", "한국거래소 정보데이터시스템"),
    (r"KRX·KOSPI·KOSDAQ 시리즈", "통합·KOSPI·KOSDAQ 시리즈"),
    (r"KRX 시리즈", "통합 지수 시리즈"),
    (r"KRX 채권", "종합 채권"),                       # 채권지수의 이름
    (r"KRX 원본 데이터 7종", "국내 시장 자료 7종"),
    (r"KRX 7종 데이터와 EDA", "국내 시장 자료 7종과 EDA"),
    (r"KRX 원본 7종", "국내 시장 자료 7종"),
    (r"KRX 7종", "국내 시장 자료 7종"),
    (r"KRX (데이터|자료)", "국내 시장 자료"),
    (r"KRX(?![_A-Za-z0-9])", "국내 시장 자료"),
]


def no_krx(text: str) -> str:
    """화면에 보이는 글자의 'KRX' 를 '국내 시장 자료' 로 바꿉니다."""
    for pattern, new in KRX_RULES:
        text = re.sub(pattern, new, text)
    return text


def scoped(html: str, name: str, links: dict[str, str]) -> str:
    """메뉴마다 구역 이름(id)이 겹치지 않게 앞에 메뉴 이름을 붙이고, 페이지 사이 링크를 메뉴 이동으로 바꿉니다."""
    html = re.sub(r'\bid="([\w-]+)"', rf'id="{name}-\1"', html)
    html = re.sub(r'href="#([\w-]+)"', rf'href="#{name}-\1"', html)
    for old, new in links.items():
        html = html.replace(old, new)
    return html


def view_html(name: str, part: Part, links: dict[str, str]) -> str:
    """메뉴 하나의 화면(목차 + 본문 + 바닥글) HTML."""
    _, body, subnav, footer = part
    return (f'<div class="view" id="{name}" data-view="{name}">'
            f'<nav class="sub-nav" aria-label="이 메뉴의 목차">\n{scoped(subnav, name, links)}\n</nav>'
            f'<main>{scoped(body, name, links)}</main>'
            f'<footer><div class="inner">\n{scoped(footer, name, links)}\n</div></footer></div>')


def patch_view(site: Path, name: str, part: Part, links: dict[str, str], rename_krx: bool = False) -> None:
    """이미 만들어 둔 페이지에서 메뉴 하나(name)의 화면과 차트 자료만 새것으로 바꿉니다. 다른 메뉴는 그대로 둡니다."""
    html = site.read_text(encoding="utf-8")
    head = f'<div class="view" id="{name}" data-view="{name}">'
    start = html.index(head)
    nxt = html.find('<div class="view" id="', start + len(head))
    end = nxt if nxt != -1 else html.index("\n\n<script>", start)
    new_view = view_html(name, part, links)
    data_json = json.dumps(part[0], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if rename_krx:
        new_view, data_json = no_krx(new_view), no_krx(data_json)
    html = html[:start] + new_view + ("\n" if nxt != -1 else "") + html[end:]
    key = "const D = "
    at = html.index(key) + len(key)
    data, used = json.JSONDecoder().raw_decode(html[at:])
    data["views"][name] = json.loads(data_json)
    html = html[:at] + json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + html[at + used:]
    site.write_text(html, encoding="utf-8")
    print(f"저장: {site} ({site.stat().st_size / 1024:.0f} KB, '{name}' 메뉴만 바꿈)")


KOSPI_LINKS = {"../eda/krx_eda.html": "#eda", "../analysis/krx_analysis.html": "#analysis", "../experiment/kospi_forecast.html": "#model",
               "../service/service_mock.html": SERVICE_SITE.name}


def patch_kospi_case() -> None:
    """이미 만들어 둔 KOSPI 페이지에서 '4 실사례 검증' 메뉴만 다시 만듭니다 (1~3번 메뉴는 다시 계산하지 않음)."""
    part: Part = (*model_page.build_case("full"), model_page.CASE_SUBNAV, model_page.CASE_FOOTER)
    patch_view(KOSPI_SITE, "case", part, KOSPI_LINKS, rename_krx=True)


def assemble(site: Path, title: str, menu: list[tuple[str, str]], parts: dict[str, Part], links: dict[str, str],
             other: tuple[str, str] | None = None, rename_krx: bool = False) -> None:
    """메뉴별 부분을 한 파일로 합쳐 저장합니다. other = (다른 홈페이지 파일 이름, 링크 글자)."""
    template = eda_krx7.TEMPLATE.read_text(encoding="utf-8")
    head = template[: template.index('<nav class="global-nav"')]
    script = template[template.index("<script>"):]
    views, data = [], {}
    for name, part in parts.items():
        data[name] = part[0]
        views.append(view_html(name, part, links))
    items = "".join(f'<a href="#{name}" data-view="{name}">{label}</a>' for name, label in menu) if len(menu) > 1 else ""
    if other:
        items += f'<a class="xsite" href="{other[0]}">{other[1]} →</a>'
    nav = (f'<nav class="global-nav{" solo" if len(menu) == 1 else ""}" aria-label="홈페이지 메뉴">\n'
           f'  <a class="brand" href="#{menu[0][0]}">RAG Stock Analysis<span> · AI 에이전트 333 부트캠프 1기 4조</span></a>\n'
           f'  <span class="links menu">{items}</span>\n</nav>\n')
    body_html = nav + "\n".join(views)
    data_json = json.dumps({"views": data}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if rename_krx:
        body_html, data_json = no_krx(body_html), no_krx(data_json)
    html = head.replace("<!--TITLE-->", title) + body_html + "\n\n" + script
    html = html.replace("/*DATA*/null", data_json)
    site.write_text(html, encoding="utf-8")
    print(f"저장: {site} ({site.stat().st_size / 1024:.0f} KB)")


def build_kospi() -> None:
    import eda_kospi_us
    import kospi_us_section
    import page as analysis_page  # analysis/page.py

    menu = [("eda", "1 데이터·EDA"), ("analysis", "2 가공·관계 분석"), ("model", "3 예측 모델"), ("case", "4 실사례 검증")]
    links = KOSPI_LINKS
    # 1 데이터·EDA: 국내 시장 자료 7종 + 미국 시장 칸
    eda_data, eda_body = eda_krx7.build()
    us_charts, us_tile, us_link = eda_kospi_us.build()
    eda_data["charts"].update(us_charts)
    eda_subnav = eda_krx7.SUBNAV.replace('<a class="plain" href="#sector">', us_link + '<a class="plain" href="#sector">')
    # 2 가공·관계 분석: 국내 분석 + KOSPI 와 미국 시장의 관계
    an_data, an_body = analysis_page.build()
    rel_charts, rel_html = kospi_us_section.build()
    an_data["charts"].update(rel_charts)
    an_subnav = analysis_page.SUBNAV.replace('<a class="btn-primary"', '<a class="plain" href="#us-link">미국 시장</a><a class="btn-primary"')
    model_footer = f'''  <h3>자료와 방법</h3>
  <ul>
    <li>입력: 국내 시장 자료 7종에서 하나씩 고른 변수 7개와, 미국 시장 자료에서 고른 변수 4개(NASDAQ, 필라델피아 반도체, VIX, 달러 인덱스). 하루 단위입니다.</li>
    <li>미국 변수는 국내 거래일보다 앞선 날짜의 값만 씁니다(미국 장은 한국 시각으로 다음 날 새벽에 끝나기 때문입니다).</li>
    <li>다시 실행: <code>python backend/kospi_forecast_agent/main.py --mode full</code></li>
    <li>자세한 표는 <code>backend/kospi_forecast_agent/outputs/full/final_report.md</code> 에 있습니다.</li>
  </ul>
  {LEGAL}'''
    # 3 예측 모델: 본 실험 + 비정형 피처 테스트 칸
    import unstruct_section

    model_data, model_body = model_page.build("full")
    un = unstruct_section.build()
    un_charts, un_html, un_link = un["model"]
    model_data["charts"].update(un_charts)
    model_subnav = model_page.SUBNAV.replace('<a class="btn-primary"', un_link + '<a class="btn-primary"')
    an_data["charts"].update(un["analysis"][0])
    rel_html += UNSTRUCT_MARK[0] + un["analysis"][1] + UNSTRUCT_MARK[1]
    an_subnav = an_subnav.replace('<a class="btn-primary"', un["analysis"][2] + '<a class="btn-primary"')
    parts: dict[str, Part] = {
        "eda": (eda_data, eda_body + us_tile, eda_subnav, eda_krx7.FOOTER),
        "analysis": (an_data, an_body + rel_html, an_subnav, analysis_page.FOOTER),
        "model": (model_data, model_body + UNSTRUCT_MARK[0] + un_html + UNSTRUCT_MARK[1], model_subnav, model_footer),
        "case": (*model_page.build_case("full"), model_page.CASE_SUBNAV, model_page.CASE_FOOTER),
    }
    assemble(KOSPI_SITE, "RAG Stock Analysis · KOSPI 데이터 분석과 예측", menu, parts, links, (NASDAQ_SITE.name, "NASDAQ 분석"), rename_krx=True)


UNSTRUCT_MARK = ("<!--unstruct-->", "<!--/unstruct-->")
# (예전 문구, 새 문구): 색 지도에서 음(-)의 값을 빨간색으로 그리는 옵션(negRed). eda_krx7_template.html 과 같은 내용입니다.
NEG_RED_PATCH = [
    (".pos { fill: var(--c-accent); } .neg { fill: var(--c-muted); }",
     ".pos { fill: var(--c-accent); } .neg { fill: var(--c-muted); }\n.negr { fill: #d9352b; }"),
    ("""g += `<rect class="${v < 0 ? 'neg' : 'pos'}" x="${(x + 1).toFixed(1)}\"""",
     """g += `<rect class="${v < 0 ? (s.negRed ? 'negr' : 'neg') : 'pos'}" x="${(x + 1).toFixed(1)}\""""),
]


def patch_kospi_unstruct() -> None:
    """이미 만들어 둔 KOSPI 페이지에 비정형 피처 칸(2번 메뉴의 EDA, 3번 메뉴의 테스트)만 끼워 넣습니다.

    다른 내용은 다시 계산하지 않습니다. 여러 번 실행해도 칸은 메뉴마다 하나만 남습니다.
    """
    import unstruct_section

    links = {"../analysis/krx_analysis.html": "#analysis", "../experiment/kospi_forecast.html": "#model"}
    parts = unstruct_section.build()
    html = KOSPI_SITE.read_text(encoding="utf-8")
    for a, b in NEG_RED_PATCH:  # 예전 틀로 만든 페이지에는 '음(-)을 빨간색으로' 옵션이 없으므로 넣어 줍니다
        if b not in html and a in html:
            html = html.replace(a, b, 1)
    html = re.sub(re.escape(UNSTRUCT_MARK[0]) + ".*?" + re.escape(UNSTRUCT_MARK[1]), "", html, flags=re.S)
    for view in ("analysis", "model"):  # 예전에 넣은 목차 링크를 지웁니다 (칸을 다른 메뉴로 옮긴 경우 포함)
        for _, _, link in parts.values():
            html = html.replace(scoped(link, view, {}), "")
    key = "const D = "
    at = html.index(key) + len(key)
    data, used = json.JSONDecoder().raw_decode(html[at:])
    for view, (charts, body, link) in parts.items():
        start = html.index(f'<div class="view" id="{view}"')
        end_main = html.index("</main>", start)
        html = html[:end_main] + UNSTRUCT_MARK[0] + no_krx(scoped(body, view, links)) + UNSTRUCT_MARK[1] + html[end_main:]
        button = html.index('<a class="btn-primary"', start)
        if button > html.index("</nav>", start):
            raise ValueError(f"{view} 메뉴의 목차를 찾지 못했습니다.")
        html = html[:button] + scoped(link, view, {}) + html[button:]
        data["views"][view]["charts"].update(charts)
    at = html.index(key) + len(key)
    _, used = json.JSONDecoder().raw_decode(html[at:])
    html = html[:at] + json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + html[at + used:]
    KOSPI_SITE.write_text(html, encoding="utf-8")
    print(f"저장: {KOSPI_SITE} ({KOSPI_SITE.stat().st_size / 1024:.0f} KB, 비정형 피처 칸만 넣음)")


UNSTRUCT_SITE = DOCS / "KOSPI_비정형피처_테스트.html"
UNSTRUCT_CONFIG = BACKEND_DIR / "kospi_forecast_agent" / "configs" / "experiment_u26_head.yaml"


def build_unstruct() -> None:
    """비정형 피처 테스트만 담은 독립(임시) 페이지. KOSPI 페이지와 따로 열 수 있습니다.

    먼저 실행해 둘 것 (backend/kospi_forecast_agent 에서):
      python unstruct_test.py, python main.py --mode full --config configs/experiment_u26_{base,head,fake}.yaml, python unstruct_compare.py
    """
    import unstruct_section

    menu = [("eda", "1 비정형 피처 분석"), ("compare", "2 넣기 전·후 비교"), ("model", "3 예측 모델 결과"), ("case", "4 실사례 검증")]
    links = {"../analysis/krx_analysis.html": "#eda", "../eda/krx_eda.html": "#eda", "../experiment/kospi_forecast.html": "#compare",
             "../service/service_mock.html": SERVICE_SITE.name}
    un = unstruct_section.build(analysis_menu=menu[0][1], model_menu=menu[1][1])
    tl_charts, tl_html = unstruct_section.timeline_section()
    ll_charts, ll_html = unstruct_section.leadlag_section()
    lv_charts, lv_html = unstruct_section.leadlag_vol_section()
    hz_charts, hz_html = unstruct_section.horizon_section()
    dr_charts, dr_html = unstruct_section.direction_section()
    eda_subnav = '''  <span class="name">1 · 비정형 피처 분석</span>
  <span class="links"><a class="plain" href="#top">피처 소개</a><a class="plain" href="#timeline">기간별 변화</a><a class="plain" href="#leadlag">선행·후행</a><a class="plain" href="#leadlag-vol">변동성</a><a class="plain" href="#horizon">1~10일 뒤</a><a class="plain" href="#direction">방향 일치</a><a class="btn-primary" href="#unstruct-eda">지수와의 관계</a></span>'''
    cmp_subnav = '''  <span class="name">2 · 넣기 전·후 비교</span>
  <span class="links"><a class="btn-primary" href="#unstruct">비교 결과</a></span>'''
    eda_footer = f'''  <h3>자료와 방법</h3>
  <ul>
    <li>비정형 피처: <code>(자료 폴더)/processed/KOSPI_비정형피처_v1.1_용주님용/daily_kospi_head.parquet</code> (17개 열, 2026-01-02 ~ 12-09)</li>
    <li>KOSPI 자료와 겹치는 2026-01-02 ~ 11-30의 223거래일로 계산했습니다. 순위 상관은 Spearman 방식입니다.</li>
    <li>다시 계산: <code>python backend/kospi_forecast_agent/unstruct_test.py</code></li>
  </ul>
  {LEGAL}'''
    cmp_footer = f'''  <h3>자료와 방법</h3>
  <ul>
    <li>세 설정(넣기 전, 넣은 뒤, 가짜 피처) 모두 2026년 자료만으로 학습했습니다. 설정 파일은 <code>backend/kospi_forecast_agent/configs/experiment_u26_*.yaml</code> 입니다.</li>
    <li>다시 비교: <code>python backend/kospi_forecast_agent/unstruct_compare.py</code></li>
  </ul>
  {LEGAL}'''
    model_footer = f'''  <h3>자료와 방법</h3>
  <ul>
    <li>이 메뉴와 4번 메뉴는 <b>비정형 피처를 넣은 설정</b>의 실행 결과입니다. 입력은 기존 변수 11개와 비정형 피처 16개이고, 2026년 자료만 썼습니다.</li>
    <li>자료가 짧아 본 실험(2017년부터 학습, 입력 기간 30·60·90일)과 숫자를 직접 비교할 수 없습니다.</li>
    <li>앙상블은 뺐습니다. 준비 20일과 평가 72일로는 앙상블 가중치가 자리 잡기에 짧기 때문입니다.</li>
    <li>다시 실행: <code>python backend/kospi_forecast_agent/main.py --mode full --config configs/experiment_u26_head.yaml</code></li>
  </ul>
  {LEGAL}'''
    # 이 시험에서는 앙상블을 만들지 않으므로(설정의 ensemble: false) 목차와 설명에서도 뺍니다
    m_data, m_body = model_page.build("full", UNSTRUCT_CONFIG)
    m_body = m_body.replace("저장. 끝에 앙상블을 만듦", "저장")
    m_subnav = model_page.SUBNAV.replace('<a class="plain" href="#ensemble">앙상블</a>', "")
    parts: dict[str, Part] = {
        "eda": ({"dates": [], "charts": {**un["analysis"][0], **tl_charts, **ll_charts, **lv_charts, **hz_charts, **dr_charts}},
                unstruct_section.intro_section() + tl_html + ll_html + lv_html + hz_html + dr_html + un["analysis"][1], eda_subnav, eda_footer),
        "compare": ({"dates": [], "charts": un["model"][0]}, un["model"][1], cmp_subnav, cmp_footer),
        "model": (m_data, m_body, m_subnav, model_footer),
        "case": (*model_page.build_case("full", UNSTRUCT_CONFIG), model_page.CASE_SUBNAV, model_page.CASE_FOOTER),
    }
    assemble(UNSTRUCT_SITE, "RAG Stock Analysis · 비정형 피처 테스트 (임시)", menu, parts, links, (KOSPI_SITE.name, "KOSPI 분석"), rename_krx=True)


H25_SITE = DOCS / "KOSPI_Forecast25.html"
UNC_SITE = DOCS / "KOSPI_PredictionInterval.html"


def build_h25() -> None:
    """25거래일 예측 실험 결과 페이지 (입력 변수 선별, 모델 시험, 실사례).

    먼저 실행해 둘 것 (backend/kospi_forecast_agent 에서): python h25_config.py, python h25_run.py valid, select, test
    """
    import h25_page

    d = h25_page.load()
    has_cv = d["cv"] is not None   # 여러 검증 구간 실험(h25_cv.py)을 실행했으면 메뉴를 하나 더 둡니다
    menu = [("select", "1 입력 변수 선별"), ("model", "2 모델 시험")] + ([("cv", "3 여러 구간으로 다시 고르기")] if has_cv else []) + [
        ("case", "4 실사례" if has_cv else "3 실사례")]
    has_mape = d["mape"] is not None   # MAPE 재채점(h25_mape.py)을 실행했으면 메뉴를 하나 더 둡니다
    if has_mape:
        menu.append(("mape", "5 MAPE 평가" if has_cv else "4 MAPE 평가"))
    links = {"../experiment/kospi_forecast.html": "#model", "../eda/krx_eda.html": "#select", "../uncertainty.html": UNC_SITE.name,
             "../service/service_mock.html": SERVICE_SITE.name}
    parts: dict[str, Part] = {
        "select": (*h25_page.build_select(d), h25_page.SUBNAV_SELECT,
                   h25_page.footer("<li>변수 안정성 통계: <code>backend/kospi_forecast_agent/outputs_h25/feature_selection.csv</code></li>")),
        "model": (*h25_page.build_model(d), h25_page.SUBNAV_MODEL,
                  h25_page.footer("<li>검증 순위표: <code>outputs_h25_valid/full/leaderboard.csv</code>, 평가 순위표: <code>outputs_h25_test/full/leaderboard.csv</code></li>")),
    }
    if has_cv:
        parts["cv"] = (*h25_page.build_cv(d), h25_page.SUBNAV_CV,
                       h25_page.footer("<li>구간별 성적표: <code>outputs_h25_cv/full/cv_board.csv</code>, 평가 순위표: <code>outputs_h25_testcv/full/leaderboard.csv</code></li>"))
    parts["case"] = (*h25_page.build_cases(d), model_page.CASE_SUBNAV if has_cv else model_page.CASE_SUBNAV.replace("4 · ", "3 · "), h25_page.CASE_FOOTER)
    if has_mape:
        parts["mape"] = (*h25_page.build_mape(d), h25_page.SUBNAV_MAPE if has_cv else h25_page.SUBNAV_MAPE.replace("5 · ", "4 · "),
                         h25_page.footer("<li>MAPE 순위표: <code>outputs_h25_mape/board.csv</code>, 구간별: <code>outputs_h25_mape/folds.csv</code>. 다시 실행: <code>python h25_mape.py</code></li>"))
    assemble(H25_SITE, "RAG Stock Analysis · KOSPI 25거래일 예측", menu, parts, links, (UNC_SITE.name, "예측 구간 기법"), rename_krx=True)


def build_uncertainty() -> None:
    """예측 구간(불확실성) 기법 비교 페이지. 먼저 python uncertainty_lab.py 를 실행해 둡니다."""
    import uncertainty_page

    links = {"../forecast25.html": H25_SITE.name}
    parts: dict[str, Part] = {"interval": (*uncertainty_page.build(), uncertainty_page.SUBNAV, uncertainty_page.FOOTER)}
    assemble(UNC_SITE, "RAG Stock Analysis · KOSPI 예측 구간 기법", [("interval", "예측 구간 기법")], parts, links, (H25_SITE.name, "25일 예측"),
             rename_krx=True)


def build_nasdaq() -> None:
    import eda_nasdaq
    import us_page  # analysis/us_page.py

    menu = [("eda", "1 데이터·EDA"), ("analysis", "2 가공·관계 분석"), ("model", "3 예측 모델"), ("case", "4 실사례 검증")]
    links = {"../eda/nasdaq_eda.html": "#eda", "../analysis/nasdaq_analysis.html": "#analysis"}
    model_footer = f'''  <h3>자료와 방법</h3>
  <ul>
    <li>입력: 미국 시장 자료 7종에서 고른 변수 7개 (하루 단위). KOSPI 실험과 같은 코드, 같은 모델, 같은 평가 방법을 썼습니다.</li>
    <li>다시 실행: <code>python backend/kospi_forecast_agent/main.py --mode full --config configs/experiment_nasdaq.yaml</code></li>
    <li>자세한 표는 <code>backend/kospi_forecast_agent/outputs_nasdaq/full/final_report.md</code> 에 있습니다.</li>
  </ul>
  {LEGAL}'''
    parts: dict[str, Part] = {
        "eda": (*eda_nasdaq.build(), eda_nasdaq.SUBNAV, eda_nasdaq.FOOTER),
        "analysis": (*us_page.build(), us_page.SUBNAV, us_page.FOOTER),
        "model": (*model_page.build("full", NASDAQ_CONFIG, eda_link="../eda/nasdaq_eda.html"), model_page.SUBNAV, model_footer),
        "case": (*model_page.build_case("full", NASDAQ_CONFIG), model_page.CASE_SUBNAV, model_page.CASE_FOOTER),
    }
    assemble(NASDAQ_SITE, "RAG Stock Analysis · NASDAQ 데이터 분석과 예측", menu, parts, links, (KOSPI_SITE.name, "KOSPI 분석"), rename_krx=True)


def build_workflow() -> None:
    import workflow_page

    footer = workflow_page.FOOTER_V2
    assemble(WORKFLOW_SITE, "RAG Stock Analysis · 서비스 워크플로우", [("workflow", "워크플로우")],
             {"workflow": (*workflow_page.build_v2(), workflow_page.SUBNAV.replace("0 · 워크플로우", "워크플로우"), footer)}, {})


def build_service() -> None:
    import service_page

    subnav = service_page.SUBNAV.replace("4 · 서비스 화면", "서비스 화면")
    footer = service_page.FOOTER.replace("2번·3번 메뉴", "KOSPI 분석의 2번·3번 메뉴")
    assemble(SERVICE_SITE, "RAG Stock Analysis · 서비스 화면", [("service", "서비스 화면")],
             {"service": (*service_page.build(), subnav, footer)}, {}, rename_krx=True)


INDEX_HTML = '''<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Index_AnalysisForecast</title>
<style>
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body { display: flex; flex-direction: column; background: #000000; color: #ffffff; word-break: keep-all;
    font-family: "Google Sans", "Noto Sans KR", system-ui, sans-serif; -webkit-font-smoothing: antialiased; }
  header { flex: none; display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    padding: 10px 24px; background: #1d1d1f; border-bottom: 1px solid #333333; }
  h1 { margin: 0; font-size: 17px; font-weight: 600; letter-spacing: -0.2px; white-space: nowrap; }
  h1 span { margin-left: 10px; font-size: 12px; font-weight: 400; color: #a1a1a6; }
  nav { display: flex; gap: 6px; flex-wrap: wrap; }
  nav button { font: inherit; font-size: 14px; letter-spacing: -0.2px; padding: 8px 16px; border-radius: 9999px; border: 1px solid #424245;
    background: transparent; color: #f5f5f7; cursor: pointer; white-space: nowrap; }
  nav button:hover { border-color: #2997ff; }
  nav button[aria-selected="true"] { background: #0071e3; border-color: #0071e3; color: #ffffff; font-weight: 600; }
  nav button:focus-visible, a:focus-visible { outline: 2px solid #2997ff; outline-offset: 2px; }
  .open { font-size: 12px; color: #a1a1a6; text-decoration: none; white-space: nowrap; }
  .open:hover { color: #ffffff; }
  main { flex: 1; min-height: 0; position: relative; background: #ffffff; }
  iframe { position: absolute; inset: 0; width: 100%; height: 100%; border: 0; background: #ffffff; }
  iframe[hidden] { display: none; }
  @media (max-width: 720px) { header { padding: 8px 12px; } h1 span { display: none; } nav button { padding: 7px 12px; font-size: 13px; } }
</style>
</head>
<body>
<header>
  <h1>Index_AnalysisForecast<span>RAG Stock Analysis · AI 에이전트 333 부트캠프 1기 4조</span></h1>
  <nav role="tablist" aria-label="페이지 고르기">__TABS__</nav>
  <a class="open" id="open" href="#" target="_blank" rel="noopener">이 페이지만 새 창으로 열기 ↗</a>
</header>
<main>__FRAMES__</main>
<script>
// 탭을 누르면 그 페이지를 보여 줍니다. 페이지는 처음 볼 때 한 번만 불러옵니다.
const tabs = [...document.querySelectorAll('nav button')], frames = [...document.querySelectorAll('iframe')], open = document.getElementById('open');
function show(key) {
  if (!tabs.some(t => t.dataset.key === key)) key = tabs[0].dataset.key;
  tabs.forEach(t => t.setAttribute('aria-selected', t.dataset.key === key));
  frames.forEach(f => {
    const on = f.dataset.key === key;
    if (on && !f.src) f.src = f.dataset.src;
    f.hidden = !on;
    if (on) { open.href = f.dataset.src; try { f.contentWindow.dispatchEvent(new Event('resize')); } catch (e) { /* 아직 불러오는 중 */ } }
  });
  if (location.hash.slice(1) !== key) history.replaceState(null, '', '#' + key);
}
tabs.forEach(t => t.addEventListener('click', () => show(t.dataset.key)));
window.addEventListener('hashchange', () => show(location.hash.slice(1)));
show(location.hash.slice(1));
</script>
</body>
</html>
'''


def build_index() -> None:
    """상위 페이지: 네 파일을 탭으로 묶습니다. 내용은 각 파일을 그대로 불러와 보여 줍니다."""
    pages = [("workflow", "워크플로우", WORKFLOW_SITE), ("kospi", "KOSPI 분석", KOSPI_SITE), ("nasdaq", "NASDAQ 분석", NASDAQ_SITE),
             ("service", "서비스 화면", SERVICE_SITE)]
    tabs = "".join(f'<button type="button" role="tab" data-key="{k}" aria-selected="false">{label}</button>' for k, label, _ in pages)
    frames = "".join(f'<iframe data-key="{k}" data-src="{p.name}" title="{label}" hidden></iframe>' for k, label, p in pages)
    INDEX_SITE.write_text(INDEX_HTML.replace("__TABS__", tabs).replace("__FRAMES__", frames), encoding="utf-8")
    print(f"저장: {INDEX_SITE} ({INDEX_SITE.stat().st_size / 1024:.0f} KB)")


BUNDLE_SITE = DOCS / "Index_AnalysisForecast_배포용.html"
# 통합 파일에서 바뀌는 부분: 페이지를 다른 파일에서 불러오지 않고, 이 파일 안에 넣어 둔 글자에서 꺼내 씁니다.
BUNDLE_LOAD = """    if (on && !f.src) {
      const text = JSON.parse(document.getElementById('page-' + f.dataset.key).textContent);
      f.src = URL.createObjectURL(new Blob([text], { type: 'text/html;charset=utf-8' }));
    }"""
BUNDLE_EXTRA = """// 안쪽 페이지에서 다른 탭으로 가는 링크를 누르면 여기서 탭을 바꿉니다. 이 파일의 틀이 보낸 알림만 받습니다.
window.addEventListener('message', e => {
  if (frames.some(f => f.contentWindow === e.source) && e.data && e.data.type === 'go-tab') show(String(e.data.key));
});
"""


def build_bundle() -> None:
    """배포용 통합 파일: 상위 페이지와 네 페이지를 파일 하나에 담습니다. 이 파일 하나만 보내면 됩니다."""
    pages = [("workflow", "워크플로우", WORKFLOW_SITE), ("kospi", "KOSPI 분석", KOSPI_SITE), ("nasdaq", "NASDAQ 분석", NASDAQ_SITE),
             ("service", "서비스 화면", SERVICE_SITE)]
    key_of = {p.name: k for k, _, p in pages}
    tabs = "".join(f'<button type="button" role="tab" data-key="{k}" aria-selected="false">{label}</button>' for k, label, _ in pages)
    frames = "".join(f'<iframe data-key="{k}" title="{label}" hidden></iframe>' for k, label, _ in pages)
    stores = []
    for key, _, path in pages:
        text = path.read_text(encoding="utf-8")
        for name, target in key_of.items():   # 다른 페이지 파일로 가는 링크는 탭 바꾸기로 고칩니다
            link = "href=\"#\" onclick=\"parent.postMessage({type:'go-tab',key:'" + target + "'},'*');return false\""
            text = text.replace(f'href="{name}"', link)
        packed = json.dumps(text, ensure_ascii=False).replace("<", "\\u003c")   # 글자 안의 태그가 이 파일의 구조를 깨지 않게 합니다
        stores.append(f'<script type="application/json" id="page-{key}">{packed}</script>')
    html = INDEX_HTML.replace("__TABS__", tabs).replace("__FRAMES__", frames + "\n" + "\n".join(stores))
    for old, new in (("    if (on && !f.src) f.src = f.dataset.src;", BUNDLE_LOAD),
                     ("open.href = f.dataset.src;", "open.href = f.src;"),
                     ("tabs.forEach(t => t.addEventListener('click'", BUNDLE_EXTRA + "tabs.forEach(t => t.addEventListener('click'")):
        if html.count(old) != 1:
            raise ValueError(f"상위 페이지 틀에서 바꿀 부분을 찾지 못했습니다: {old}")
        html = html.replace(old, new)
    BUNDLE_SITE.write_text(html, encoding="utf-8")
    print(f"저장: {BUNDLE_SITE} ({BUNDLE_SITE.stat().st_size / 1024:.0f} KB)")


BUILDERS = {"workflow": build_workflow, "kospi": build_kospi, "kospi-unstruct": patch_kospi_unstruct, "kospi-case": patch_kospi_case, "h25": build_h25, "uncertainty": build_uncertainty, "unstruct": build_unstruct, "nasdaq": build_nasdaq, "service": build_service, "index": build_index,
            "bundle": build_bundle}


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which != "all" and which not in BUILDERS:
        raise SystemExit(f"모르는 이름입니다: {which}. 쓸 수 있는 이름: all, {', '.join(BUILDERS)}")
    for name, fn in BUILDERS.items():
        if which in ("all", name):
            fn()


if __name__ == "__main__":
    main()

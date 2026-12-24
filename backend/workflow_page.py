"""'0 워크플로우' 메뉴를 만듭니다. 팀에서 그린 서비스 구조 도식(workflow_widget.html)을 그대로 넣습니다.

실행: python backend/workflow_page.py
결과: docs/workflow/workflow.html
도식 파일은 다른 도구에서 만든 대화형 화면이라, 이 페이지의 모양·스크립트와 섞이지 않게 별도 틀(iframe) 안에 넣습니다.
"""
from __future__ import annotations

import html as html_lib
import json
import re
from pathlib import Path

from data_paths import BACKEND_DIR
from eda_krx7 import TEMPLATE

WIDGET = BACKEND_DIR / "workflow_widget.html"
WIDGET_V2 = BACKEND_DIR / "workflow_widget_v3.html"   # 팀이 고쳐 그린 최신 도식 (분기 상자 3개, 정리된 공유 상태 표). 이전 판: workflow_widget_v2.html
# 도식 안의 글자 가운데 이 사이트의 다른 페이지와 맞추는 것만 바꿉니다 (원본 파일은 그대로 둡니다).
V2_WORDS = {"D+1~D+7": "D+1~D+10", "D+1~7": "D+1~10", "KRX": "국내 시장 자료"}
FOOTER_V2 = '''  <h3>자료와 방법</h3>
  <ul>
    <li>이 도식은 팀이 목표로 하는 서비스 구조입니다. 지금까지 만든 부분은 KOSPI 분석, NASDAQ 분석, 서비스 화면 페이지에 있습니다.</li>
    <li>아직 만들지 않은 부분: 매일 자동 실행, 리포트·공시 문서 검색(RAG), 글을 숫자 점수로 바꾸는 단계, 언어 모델이 쓰는 리포트, 데이터베이스(로컬 PostgreSQL), 웹 서버.</li>
    <li>도식 원본의 예측 기간 표기(D+1~D+7, D+1~7)는 지금 실험에 맞춰 D+1~D+10으로, 자료 이름 표기 한 가지는 '국내 시장 자료'로 바꿔 넣었습니다. 그 밖의 내용은 원본 그대로입니다.</li>
    <li>만든 방법: <code>python backend/build_site.py workflow</code> (도식 원본: <code>backend/workflow_widget_v3.html</code>)</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''
PAGE = BACKEND_DIR.parent / "docs" / "workflow" / "workflow.html"
SUBNAV = '''  <span class="name">0 · 워크플로우</span>
  <span class="links"><span class="plain">도식 안의 탭과 상자를 눌러 보세요</span></span>'''
FOOTER = '''  <h3>자료와 방법</h3>
  <ul>
    <li>이 도식은 팀이 목표로 하는 서비스 구조입니다. 지금까지 만든 부분은 1 ~ 4번 메뉴에 있습니다.</li>
    <li>아직 만들지 않은 부분: 매일 자동 실행, 리포트·공시 문서 검색(RAG), 언어 모델이 쓰는 리포트, 데이터베이스(Supabase), 웹 서버.</li>
    <li>만든 방법: <code>python backend/workflow_page.py</code> (도식 원본: <code>backend/workflow_widget.html</code>)</li>
  </ul>
  <p class="legal">이 페이지는 분석 방법을 연습하기 위해 만든 자료이며, 투자 권유가 아닙니다.</p>'''
# 도식이 알려 주는 높이에 맞춰 틀의 높이를 바꿉니다.
JS = """
(function () {
  var frame = document.querySelector('iframe[data-workflow]');
  if (!frame) return;
  window.addEventListener('message', function (e) {
    if (e.source !== frame.contentWindow || !e.data || e.data.type !== 'widget-resize') return;  // 이 틀이 보낸 높이 알림만 받습니다
    var h = Number(e.data.height);
    if (h > 200 && h < 20000) frame.style.height = Math.ceil(h + 24) + 'px';
  });
})();
"""


def widget_source(path: Path = WIDGET, words: dict[str, str] | None = None) -> str:
    """도식 원본을 읽어 앞뒤의 코드 표시(```)를 떼고, 밝은 화면으로 고정합니다. words 가 있으면 그 글자만 바꿉니다."""
    text = path.read_text(encoding="utf-8").strip()
    for old, new in (words or {}).items():
        text = text.replace(old, new)
    if text.startswith("```"):
        text = text.split("\n", 1)[1]
    if text.endswith("```"):
        text = text[: -3].rstrip()
    # 도식을 만든 도구(Gemini)의 보조 스크립트는 그 도구 안에서만 쓰이므로 뺍니다. 도식 자체의 동작 스크립트는 남깁니다.
    for marker in ('<script id="artifact-state-bridge">', '<script id="lumi-chart-guard">', '<script id="lumi-a11y-normalizer">',
                   '<script>/*luminous-slider-normalizer*/'):
        text, n = re.subn(re.escape(marker) + r".*?</script>", "", text, count=1, flags=re.S)
        if n != 1:
            raise ValueError(f"도식 파일에서 {marker} 를 찾지 못했습니다.")
    return text.replace('<html lang="ko">', '<html lang="ko" data-theme="light">', 1)


def build_v2() -> tuple[dict, str]:
    """고쳐 그린 최신 도식(workflow_widget_v3.html)으로 만든 워크플로우 페이지."""
    hero = ('<section class="tile light hero"><div class="inner"><h1>서비스 전체 워크플로우</h1>'
            '<p class="lead">매일 장이 열리기 전에 자료를 모으고, 글로 된 자료를 숫자로 바꿔 예측에 넣고, 리포트를 써서 검증한 뒤 발행하는 흐름입니다.</p>'
            '<ul class="findings"><li><b>① 워크플로우 &amp; 인과 흐름</b>: 단계 상자를 누르면 그 단계가 하는 일과 읽고 쓰는 항목이 아래에 나옵니다. '
            '위쪽 버튼으로 경로(장전 일일 흐름, 비정형→정형 수치화 융합, 이원화 검증·피드백 루프)를 골라 볼 수 있습니다.</li>'
            '<li><b>② 데이터·로컬 DB &amp; 공유 상태</b>: 정형·비정형 자료가 어디서 와서 어디에 저장되는지, 단계들이 주고받는 항목이 무엇인지 봅니다.</li>'
            '<li><b>이전 도식과 달라진 점</b>: 리포트·정책·재무 글을 −1~+1 점수로 바꾸는 단계(STEP 2A+)가 생겼고, 저장소가 로컬 PostgreSQL로 바뀌었으며, '
            '검증이 예측 오차 점검과 실제 증권사 리포트 대조의 두 갈래가 됐습니다. 예측 대상에 NASDAQ이 들어갔습니다.</li>'
            '<li><b>검증 뒤의 세 갈래</b>: STEP 4 아래 상자 세 개가 다음 길을 보여 줍니다. 출처가 빠지거나 수치가 틀리면 STEP 3으로 돌아가 다시 쓰고, '
            '오차가 크거나 외부 변수와의 관련이 약하면 STEP 2B로 돌아가 다시 맞추고, 기준을 채우면 STEP 5로 갑니다. 다시 하는 횟수는 최대 2~3회입니다.</li>'
            '<li>이 도식은 목표 구조입니다. 지금까지 만든 부분은 KOSPI 분석, NASDAQ 분석, 서비스 화면 페이지에서 볼 수 있습니다.</li></ul></div></section>')
    frame = (f'<iframe data-workflow title="서비스 워크플로우와 데이터·공유 상태 도식" loading="eager" '
             f'srcdoc="{html_lib.escape(widget_source(WIDGET_V2, V2_WORDS), quote=True)}" '
             'style="display: block; width: 100%; height: 1500px; border: 0; background: #FFFFFF; border-radius: 18px"></iframe>')
    body = (f'{hero}<section class="tile parchment"><div class="inner" style="max-width: 1100px">{frame}</div></section><script>{JS}</script>')
    return {"dates": [], "charts": {}}, body


def build() -> tuple[dict, str]:
    hero = ('<section class="tile light hero"><div class="inner"><h1>서비스 전체 워크플로우</h1>'
            '<p class="lead">매일 장이 열리기 전에 자료를 모으고, 예측하고, 리포트를 써서 검증한 뒤 발행하는 다섯 단계입니다.</p>'
            '<ul class="findings"><li><b>① 워크플로우 &amp; 인과 흐름</b>: 단계 상자를 누르면 그 단계가 하는 일과 읽고 쓰는 항목이 아래에 나옵니다. '
            '위쪽 버튼으로 경로(장전 일일 흐름, RAG→예측 융합, OOS 피드백 루프)를 골라 볼 수 있습니다.</li>'
            '<li><b>② 데이터·DB &amp; 공유 상태</b>: 정형·비정형 데이터가 어디서 와서 어디에 저장되는지, 단계들이 주고받는 항목이 무엇인지 봅니다.</li>'
            '<li>이 도식은 목표 구조입니다. 지금까지 만든 부분은 1 ~ 4번 메뉴에서 볼 수 있습니다.</li></ul></div></section>')
    frame = (f'<iframe data-workflow title="서비스 워크플로우와 데이터·공유 상태 도식" loading="eager" '
             f'srcdoc="{html_lib.escape(widget_source(), quote=True)}" '
             'style="display: block; width: 100%; height: 1500px; border: 0; background: #FFFFFF; border-radius: 18px"></iframe>')
    body = (f'{hero}<section class="tile parchment"><div class="inner" style="max-width: 1100px">{frame}</div></section><script>{JS}</script>')
    return {"dates": [], "charts": {}}, body


def main() -> None:
    data, body = build()
    html = TEMPLATE.read_text(encoding="utf-8")
    html = html.replace("<!--TITLE-->", "서비스 워크플로우").replace("<!--SUBNAV-->", SUBNAV).replace("<!--FOOTER-->", FOOTER)
    html = html.replace("<!--BODY-->", body).replace("/*DATA*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(html, encoding="utf-8")
    print(f"저장: {PAGE} ({PAGE.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()

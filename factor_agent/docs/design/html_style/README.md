# 4팀 HTML 보고서 디자인 (용주 님 index.html에서 추출)

전체 CSS: `team4_style.css` (원본 `<style>` 두 블록 그대로). 새 보고서는 이 파일을 `<style>`에 넣고 아래 구조로 쓴다.

## 시각 언어
- Apple 제품 페이지 문법. 흰 배경(`--canvas`) · 연회색(`--canvas-parchment #f5f5f7`) · 어두운 타일(`#272729`)을 번갈아 쌓는다.
- 강조색 하나: `--primary #0066cc` (어두운 타일에서는 `#2997ff`). 차트 2계열은 accent / muted 회색.
- 글꼴: Google Sans + Noto Sans KR. 본문 17px, 줄간 1.47, 자간 −0.374px, `word-break: keep-all`.
- 제목 가운데 정렬: h1 56px, h2 40px, 굵기 600. 숫자는 `tabular-nums`.
- 둥근 모서리 18px 카드, 테두리는 `--hairline #e0e0e0` 1px, 그림자 없음.
- 간격 토큰: 8·12·17·24·32·48, 섹션 위아래 80px. 본문 폭 980px.

## 페이지 골격
```
nav.global-nav (검정 44px, 고정, 메뉴 = data-view 탭)
div.view#id[data-view]           ← 메뉴마다 한 덩어리, .active만 보임
  nav.sub-nav (반투명 blur 52px, 메뉴 제목 + 목차)
  main
    section.tile.light.hero > .inner > h1 + p.lead + ul.findings   ← 결론 먼저
    section.tile.parchment > .inner > .eyebrow + h2 + .lead
        .stats (4칸) > .stat > .stat-num + .stat-label           ← 핵심 숫자 카드
        .figs (2열) > figure.fig[.wide] > figcaption(.fig-title, .fig-note) + .legend + .chart(svg) + .tip
        .table-card > table (th 회색 600, td 구분선 #f0f0f0, .r 오른쪽 숫자)
    section.tile.dark ...                                          ← 강조 구간
footer (출처, 만든 방법, 면책 한 줄)
```

## 움직이는 워크플로우 도식 (0번 메뉴, 가장 고급인 부분)

원본: `workflow_widget_source.html` (iframe `srcdoc`에서 꺼낸 단독 페이지, 약 115KB). `<meta data-bard-widget-csp>`와 `luminous.css`(Google "Luminous" 위젯 런타임) 흔적으로 보아 **Gemini가 생성한 인터랙티브 위젯을 iframe으로 넣은 것**으로 추정. 손으로 짠 코드가 아님.

작동 원리:
- **데이터와 그림 분리**: 노드 설명은 JS 객체 `NODE_DETAILS = {node_id: {step, title, subtitle, pattern, stack, tasks[], reads[], writes[]}}` 하나에 모음. 상태는 `state = {activeTab, activeScenario, selectedNode}`. 화면은 `updateViz()`가 상태를 보고 다시 칠함.
- **화살표 흐름 애니메이션**: 선마다 `<g class="wf-edge-group" data-source data-target data-scenarios="all,daily">`. 활성 선은 `stroke-dasharray: 3 5` + `@keyframes edgePulse { from {stroke-dashoffset:16} to {0} }` 1.4s 무한 → 점선이 흐르는 효과. 비활성은 `opacity .2`.
- **경로 필터(칩)**: "전체 / 장전 일일 흐름 / RAG→예측 융합 / OOS 피드백 루프" 버튼이 `activeScenario`를 바꾸고, `data-scenarios`에 포함 안 된 노드·선·라벨은 `.is-dimmed`(투명도 0.2~0.28).
- **노드 클릭 → 인스펙터 패널**: 선택 노드는 `.is-selected`(파란 테두리), 아래 패널에 단계·패턴·스택·할 일·읽는/쓰는 상태 칸을 칩(`io-chip`)으로 표시.
- **탭 2개**: ① 워크플로우 ② 데이터·DB & 공유 상태(정형/비정형 파이프라인 카드 + `ResearchState` 칸 표).
- **선 그리기 규칙**: 직선 + 16px 둥근 꺾임(`Q` 곡선), 교차 0, 8px 여백, 화살촉은 `<marker>` 두 개(기본/활성 색).
- 접근성: `role="radiogroup"`, `aria-checked`, `tabindex` 관리.

우리가 재현할 때: 같은 구조(데이터 객체 + state + updateViz + `data-scenarios` 필터 + dashoffset 애니메이션)를 순수 SVG/JS로 쓰면 라이브러리 없이 된다.

## 쓰는 습관
- 섹션마다 "eyebrow(작은 분류) → 한 문장 결론 h2 → lead 설명 → 숫자 카드 → 그림 → 표 → 해석 bullet → 자료와 방법" 순서.
- 그림 제목 아래 `fig-note`에 단위·기준(예: "세로축 로그 눈금", "점선은 랜덤워크 1.0")을 적는다.
- 차트는 라이브러리 없이 손으로 만든 SVG + 마우스 툴팁(`.tip`), 데이터는 `<script type="application/json">` 또는 `const D = {...}`로 페이지에 내장(서버 없이 열림).
- 한계·주의는 별도 절("해석할 때")에 모은다. 매 섹션 끝에 "자료와 방법: 출처 / 만든 스크립트" 표기.
- 서비스 화면 시안은 `.mock`(가짜 브라우저 창 + 검정 탭바) 안에 같은 카드·그림을 다시 써서 보여 준다.
- 반응형: 1068 / 833 / 640 / 419px에서 제목 크기·열 수를 줄인다.

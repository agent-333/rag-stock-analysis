"""비정형 피처 칸 두 개를 만듭니다: '2 가공·관계 분석' 의 EDA 칸과 '3 예측 모델' 의 테스트 칸.

읽는 자료 (먼저 만들어 두어야 합니다)
- outputs_unstruct/eda_head_features.csv      : python unstruct_test.py
- outputs_unstruct/u26_paired.csv, u26_showcase_november.csv : python unstruct_compare.py

build() 는 메뉴별로 (차트 자료, 본문 HTML, 목차에 넣을 링크) 를 돌려줍니다. 페이지에 넣는 일은 backend/build_site.py 가 합니다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from eda_krx7 import fig, stat, vals  # noqa: E402
from make_page import table  # noqa: E402
from unstruct_configs import HEAD_LABELS  # noqa: E402

OUT = ROOT / "outputs_unstruct"
SUBNAV_LINK = '<a class="plain" href="#unstruct">비정형 피처</a>'
EDA_SUBNAV_LINK = '<a class="plain" href="#unstruct-eda">비정형 피처</a>'
# 다른 메뉴로 가는 링크. build_site.py 가 이 주소를 메뉴 이동(#analysis, #model)으로 바꿉니다.
ANALYSIS_PAGE, MODEL_PAGE = "../analysis/krx_analysis.html", "../experiment/kospi_forecast.html"
FAMILY = {"chronos3": "Chronos-3", "timesfm": "TimesFM", "deep": "iTransformer", "gnn": "그래프 신경망", "var": "VAR",
          "lgbm": "LightGBM", "ridge": "Ridge", "ensemble": "앙상블"}
BASE_LABELS = {"per_dev": "PER (20일 평균 대비)", "foreign_net_r": "외국인 순매수 비율", "us_nasdaq_ret": "NASDAQ 수익률",
               "short_r": "공매도 비중", "kospi_ret": "KOSPI 수익률", "kosdaq_ret": "KOSDAQ 수익률", "adv_ratio": "오른 종목 비율",
               "foreign_hold_chg": "외국인 보유 비중 변화", "us_sox_ret": "필라델피아 반도체 수익률", "us_vix_chg": "VIX 변화율",
               "us_dxy_ret": "달러 인덱스 수익률"}
EXTRA_LABELS = {"head_fomc_d0_post": "미국 연준 회의 직후 여부"}


def model_name(family: str, lookback: int) -> str:
    return FAMILY[family] if family == "ensemble" else f"{FAMILY[family]} · {int(lookback)}일"


def sign(v: float, dec: int = 1) -> str:
    """부호를 붙인 퍼센트 글자."""
    return f"{v:+.{dec}f}%".replace("-", "−")


def corr(v: float) -> str:
    return f"{v:+.2f}".replace("-", "−")


def build(analysis_menu: str = "2 가공·관계 분석", model_menu: str = "3 예측 모델") -> dict[str, tuple[dict, str, str]]:
    """메뉴 이름 -> (차트 자료, 본문 HTML, 목차 링크). model = 테스트 칸, analysis = EDA 칸.

    analysis_menu, model_menu 는 두 칸이 서로를 가리킬 때 쓰는 메뉴 이름입니다(페이지마다 다름).
    """
    paired = pd.read_csv(OUT / "u26_paired.csv").sort_values("MASE 넣기 전").reset_index(drop=True)
    show = pd.read_csv(OUT / "u26_showcase_november.csv")
    eda = pd.read_csv(OUT / "eda_head_features.csv")
    names = [model_name(f, lb) for f, lb in zip(paired["모델군"], paired["입력 기간"])]
    med_real, med_fake = float(paired["MAE 변화% 넣은 뒤"].median()), float(paired["MAE 변화% 가짜 피처"].median())
    single = paired[paired["모델군"] != "ensemble"]
    n = len(paired)
    better = int((paired["MAE 변화% 넣은 뒤"] < 0).sum())
    fake_better = int((paired["MAE 변화% 가짜 피처"] < 0).sum())
    beats_fake = int((paired["MAE 변화% 넣은 뒤"] < paired["MAE 변화% 가짜 피처"]).sum())
    sure = paired[paired["95% 상한 넣은 뒤"] < 0]
    sure_but_fake = sure[sure["MAE 변화% 가짜 피처"] < -10]
    top = single.sort_values("MASE 넣은 뒤").iloc[0]

    # ---------- 차트: 모델별 MASE (넣기 전 / 넣은 뒤 / 가짜 피처) ----------
    cols = ["MASE 넣기 전", "MASE 넣은 뒤", "MASE 가짜 피처"]
    charts = {"us_mase": {"type": "heat", "labels": names, "xlabels": ["넣기 전", "넣은 뒤", "가짜 피처"],
                          "z": [vals(r, 3) for _, r in paired[cols].iterrows()], "lo": float(paired[cols].min().min()) - 0.02,
                          "hi": 1.45, "dec": 3, "row": "모델: ", "col": "", "lw": 150}}

    # ---------- 표: 짝지은 비교 ----------
    rows = [[names[i], f"{r['MASE 넣기 전']:.3f}", f"{r['MASE 넣은 뒤']:.3f}", f"{r['MASE 가짜 피처']:.3f}",
             f"{sign(r['MAE 변화% 넣은 뒤'])} ({sign(r['95% 하한 넣은 뒤'])} ~ {sign(r['95% 상한 넣은 뒤'])})",
             sign(r["MAE 변화% 가짜 피처"])] for i, r in paired.iterrows()]
    t_pair = table(["모델 · 입력 기간", "MASE 넣기 전", "MASE 넣은 뒤", "MASE 가짜 피처", "넣은 뒤 오차 변화 (95% 구간)", "가짜 피처 오차 변화"],
                   rows, right={1, 2, 3, 4, 5})

    # ---------- 표: 실사례 (평가가 끝난 뒤의 월요일) ----------
    show["kind"] = show["모델"].str.split(" (", regex=False).str[0]
    piv = show.pivot_table(index=["kind", "기준일"], columns="설정", values="MAE")
    order = [k for k in ("앙상블", "평가 1위 실험", "기준선") if k in piv.index.get_level_values(0)]
    case_rows = []
    for kind in order:
        part = piv.loc[kind]
        for day, r in part.iterrows():
            case_rows.append([f"{kind} · {int(day[:2])}월 {int(day[3:])}일", f"{r['넣기 전']:.0f}", f"{r['넣은 뒤']:.0f}", f"{r['가짜 피처']:.0f}"])
        m = part.mean()
        case_rows.append([f"<strong>{kind} · 평균</strong>", f"<strong>{m['넣기 전']:.0f}</strong>", f"<strong>{m['넣은 뒤']:.0f}</strong>",
                          f"<strong>{m['가짜 피처']:.0f}</strong>"])
    t_case = table(["모델 · 기준일", "넣기 전", "넣은 뒤", "가짜 피처"], case_rows, right={1, 2, 3})
    best_case = piv.loc["평가 1위 실험"].mean()
    days = list(piv.loc["평가 1위 실험"].index)               # 기준일 ("11-02" 형식)
    n_case = len(days)
    case_months = sorted({int(d[:2]) for d in days})
    case_span = f"{case_months[0]}월" if len(case_months) == 1 else f"{case_months[0]}~{case_months[-1]}월"
    case_days = "·".join(f"{int(d[:2])}월 {int(d[3:])}일" for d in days)

    # ---------- 표: EDA ----------
    labels = {**HEAD_LABELS, **EXTRA_LABELS}
    e = eda.assign(key=eda["앞으로 5일 변동성"].abs()).sort_values("key", ascending=False)
    eda_rows = [[labels.get(r["피처"], r["피처"]), f"{r['채워진 비율(%)']:.0f}%", corr(r["당일 수익률"]), corr(r["다음 날 수익률"]),
                 corr(r["10일 뒤까지 수익률"]), corr(r["앞으로 5일 변동성"]),
                 f"{BASE_LABELS.get(r['가장 닮은 기존 변수'], r['가장 닮은 기존 변수'])} ({r['닮은 정도']:.2f})"] for _, r in e.iterrows()]
    t_eda = table(["비정형 피처", "채워진 비율", "당일 수익률", "다음 날 수익률", "10일 뒤까지 수익률", "앞으로 5일 변동성", "가장 닮은 기존 변수"],
                  eda_rows, right={1, 2, 3, 4, 5})
    targets = ["당일 수익률", "다음 날 수익률", "5일 뒤까지 수익률", "10일 뒤까지 수익률", "앞으로 5일 변동성"]
    eda_charts = {"us_corr": {"type": "heat", "negRed": True, "labels": [labels.get(f, f) for f in e["피처"]], "xlabels": targets,
                              "z": [vals(r, 2) for _, r in e[targets].iterrows()], "lo": 0.0, "hi": 0.5, "dec": 2,
                              "row": "피처: ", "col": "", "lw": 190}}
    min_adj = float(min(eda["당일 수익률 보정p"].min(), eda["다음 날 수익률 보정p"].min()))
    max_ret = float(max(eda["당일 수익률"].abs().max(), eda["다음 날 수익률"].abs().max()))
    vol_top = e.head(4)

    findings = [
        f"<strong>좋아진 폭이 가짜 피처와 구별되지 않습니다.</strong> 비정형 피처를 넣으면 {n}개 비교 가운데 {better}개에서 오차가 줄었지만, "
        f"날짜를 뒤섞은 가짜 피처를 넣어도 {fake_better}개에서 줄었습니다. 진짜가 가짜보다 더 좋았던 것은 {beats_fake}개입니다.",
        f"오차 변화의 중간값은 진짜 {sign(med_real)}, 가짜 {sign(med_fake)}입니다. "
        "피처에 담긴 정보 때문이 아니라 입력 변수의 수가 늘어난 효과로 보입니다.",
        (f"95% 구간이 0보다 아래인 비교는 {len(sure)}개({', '.join(model_name(f, lb) for f, lb in zip(sure['모델군'], sure['입력 기간']))})인데, "
         f"그중 {len(sure_but_fake)}개는 가짜 피처로도 10% 넘게 좋아졌습니다. 넣기 전 성적이 워낙 나빴던 모델이라 변수만 늘어도 나아진 경우입니다."
         if len(sure) else "95% 구간이 0보다 아래인 비교는 없습니다."),
        "변수 고르기 단계(Granger 검정)는 비정형 피처를 하나도 뽑지 않았습니다. 뽑힌 변수는 넣기 전과 같이 외국인 보유 비중 변화, 외국인 순매수 비율, KOSDAQ 수익률입니다.",
        f"실사례({case_span})에서도 같습니다. 각 설정에서 평가 1위였던 실험의 평균 오차는 넣기 전 {best_case['넣기 전']:.0f}, 넣은 뒤 {best_case['넣은 뒤']:.0f}, 가짜 피처 {best_case['가짜 피처']:.0f}포인트입니다. "
        f"예측이 {n_case}번뿐이라 참고용입니다.",
    ]
    eda_findings = [
        f"<strong>수익률과의 관계는 약합니다.</strong> 당일·다음 날 수익률과의 순위 상관은 모두 ±{max_ret:.2f} 안쪽이고, "
        f"여러 번 검정한 것을 보정하면 의미 있는 것이 없습니다(보정한 p값 최소 {min_adj:.2f}).",
        "<strong>변동성 쪽에는 약한 신호가 있습니다.</strong> 앞으로 5일 변동성과의 상관이 "
        + ", ".join(f"{labels.get(r['피처'], r['피처'])} {corr(r['앞으로 5일 변동성'])}" for _, r in vol_top.iterrows())
        + "입니다. 5일씩 겹치는 구간이라 통계적으로 확인된 것은 아닙니다.",
        "신용융자 ÷ 예탁금은 10일 뒤 수익률과의 상관이 크게 나오지만, 천천히 한 방향으로 움직이는 값이고 기존 변수(PER)와도 닮아서 "
        "1년 안에서 추세끼리 우연히 맞았을 가능성이 큽니다.",
        "나머지 피처는 기존 변수 11개와 닮은 정도가 낮습니다. 겹치지 않는 정보이지만, 그것이 수익률 예측에 쓸모 있다는 뜻은 아닙니다.",
        "이 표는 2026년 1~11월 전체로 계산했습니다. 모델 테스트의 변수 고르기에는 쓰지 않았습니다(평가 구간 정보가 새는 것을 막기 위해).",
    ]
    setup_rows = [
        ["자료", "2026-01-06 ~ 11-30 (221거래일). 비정형 피처가 있는 기간만 썼고, 세 설정 모두 같은 기간으로 학습"],
        ["평가", "예측 시점 7월 1일 ~ 10월 16일 (72일), 정답은 10월 말까지. 하루씩 밀며 그날까지의 자료로만 학습"],
        ["실사례", f"{case_days} 기준 예측. 모델을 고르는 데 쓰지 않은 구간"],
        ["세 가지 설정", "넣기 전: 기존 변수 11개 / 넣은 뒤: 11개 + 비정형 16개 / 가짜 피처: 비정형 16개의 날짜를 뒤섞어 넣음"],
        ["모델", "8종 × 입력 기간 2개(20일·30일) × 변수 조합 3개 = 실험 43개. 표는 변수를 전부 넣은 조합끼리 짝지은 것"],
        ["앙상블", "뺐습니다. 앙상블은 정답이 나온 예측의 성적으로 가중치를 날마다 배우는데, 준비 20일과 평가 72일로는 가중치가 자리 잡기에 짧습니다"],
        ["날짜 맞추기", "비정형 피처의 t일 값은 t일 09:00 이전 정보. 예측은 t일 장 마감 뒤에 하므로 같은 날짜 값을 써도 미래 정보가 아님"],
        ["빈칸", "직전 값으로 채움(최대 5거래일). 그래도 비면 그날 이전 값들의 중간값"],
        ["뺀 피처", "미국 연준 회의 직후 여부: 1년에 며칠만 1인 값이라 짧은 학습 구간에서 변화가 없음"],
        ["95% 구간", "예측 시점별 오차 차이를 10일 단위로 묶어 다시 뽑는 방법(이동 블록 부트스트랩)"],
    ]
    limits = [
        "가짜 피처는 한 가지 뒤섞기로만 돌렸습니다. 여러 번 반복하면 우연의 범위를 더 정확히 알 수 있습니다.",
        "평가가 72일, 한 구간입니다. 오차가 2~3% 달라지는 정도는 우연과 구별하기 어렵습니다.",
        "비정형 피처는 장 시작 전 정보인데 이 모델은 장 마감 뒤에 예측합니다. 아침 리포트의 내용은 그날 종가에 이미 반영된 뒤입니다.",
        "자료가 짧아 입력 기간을 20일·30일로 줄였습니다. 위쪽 본 실험(30·60·90일, 2017년부터 학습)의 숫자와 직접 비교할 수 없습니다.",
        "입력 기간을 줄이면서 VAR 추정을 보완했습니다(관측일이 모자라면 계수를 0 쪽으로 누르고, 폭발하는 식은 안정 범위로 줄임). "
        "10일 누적 수익률 예측이 ±100%(로그 기준)를 넘으면 그 값에서 자릅니다.",
    ]
    li = lambda items: "".join(f"<li>{x}</li>" for x in items)  # noqa: E731
    model_html = (
        '<section class="tile parchment" id="unstruct"><div class="inner"><p class="eyebrow">추가 테스트</p>'
        '<h2>비정형 피처 테스트</h2><p class="lead">증권사 리포트와 공시에서 뽑은 하루 단위 피처 16개를 입력에 더하면 예측이 좋아지는지, 넣기 전·넣은 뒤·가짜 피처 세 가지로 비교했습니다.</p>'
        '<div class="stats">'
        + stat(f"{better}/{n}", "넣은 뒤 오차가 줄어든 비교")
        + stat(f"{fake_better}/{n}", "가짜 피처로도 오차가 줄어든 비교")
        + stat(f"{beats_fake}/{n}", "진짜가 가짜보다 좋았던 비교")
        + stat(f"{top['MASE 넣은 뒤']:.3f}", f"넣은 뒤 가장 좋은 모델 ({model_name(top['모델군'], top['입력 기간'])})")
        + f'</div><ul class="findings">{li(findings)}'
        f'<li>이 피처가 지수와 어떤 관계인지는 <a href="{ANALYSIS_PAGE}">{analysis_menu}</a> 메뉴에 있습니다.</li></ul>'
        '<div class="figs">'
        + fig("us_mase", "모델별 MASE: 넣기 전 · 넣은 뒤 · 가짜 피처", "낮을수록 좋음. 1보다 작으면 '어제 값 그대로'보다 정확", wide=True)
        + t_pair + t_case + table(["항목", "테스트 구성"], setup_rows)
        + f'</div><h3 style="max-width:760px;margin:48px auto 0">이 테스트의 한계</h3><ul class="findings" style="margin-top:12px">{li(limits)}</ul>'
        "</div></section>")
    covered = eda[eda["피처"] != "head_fomc_d0_post"]["채워진 비율(%)"]
    eda_html = (
        '<section class="tile light" id="unstruct-eda"><div class="inner"><p class="eyebrow">비정형 피처</p>'
        '<h2>비정형 피처는 지수와 어떤 관계인가</h2><p class="lead">증권사 리포트와 공시에서 뽑은 하루 단위 피처와 KOSPI 수익률·변동성의 순위 상관을 2026년 223거래일로 봤습니다.</p>'
        '<div class="stats">'
        + stat(f"{len(eda)}개", "비정형 피처 (리포트 표, 건수, 일정, AI 점수)")
        + stat("223거래일", "겹치는 기간 (2026-01-02 ~ 11-30)")
        + stat(f"{covered.min():.0f}~{covered.max():.0f}%", "피처별 채워진 비율")
        + stat(f"±{max_ret:.2f} 안쪽", "당일·다음 날 수익률과의 상관")
        + f'</div><ul class="findings">{li(eda_findings)}'
        f'<li>이 피처를 예측 모델에 넣어 본 결과는 <a href="{MODEL_PAGE}">{model_menu}</a> 메뉴에 있습니다.</li></ul>'
        '<div class="figs">'
        + fig("us_corr", "비정형 피처와 KOSPI의 순위 상관", "파란색은 양(+), 빨간색은 음(−)의 관계. 진할수록 관계가 큼", wide=True)
        + f'{t_eda}</div></div></section>')
    return {"model": (charts, model_html, SUBNAV_LINK), "analysis": (eda_charts, eda_html, EDA_SUBNAV_LINK)}


FEATURE_INFO = [  # (열 이름, 묶음, 뜻)
    ("head_deposit_chg_pct", "리포트 표", "고객예탁금(증권 계좌에 넣어 둔 돈)이 전날보다 몇 % 변했는지"),
    ("head_credit_to_deposit", "리포트 표", "신용융자(빌려서 산 주식 금액)를 예탁금으로 나눈 값. 빚내서 투자하는 정도"),
    ("head_misu_to_deposit", "리포트 표", "미수금(결제일까지 갚지 못한 외상 금액)을 예탁금으로 나눈 값"),
    ("head_prog_net_total", "리포트 표", "프로그램 매매(차익 + 비차익) 순매수 합계"),
    ("head_fut_foreign", "리포트 표", "외국인의 지수 선물 순매수"),
    ("head_basis_pct", "리포트 표", "선물 가격과 현물 지수의 차이(베이시스)를 %로 나타낸 값"),
    ("head_kospi_per26", "리포트 표", "증권사가 본 2026년 예상 이익 기준 KOSPI PER"),
    ("head_fx_width_pct", "리포트 표", "증권사가 내놓은 당일 원/달러 예상 범위의 폭(%)"),
    ("head_rpt_total_t1", "건수", "전 거래일에 나온 증권사 리포트 수"),
    ("head_dart_y_total_t1", "건수", "전 거래일에 나온 주요 공시(잠정실적, 자사주, 유상증자, 배당 등) 수"),
    ("head_bok_proximity", "일정", "한국은행 금리 결정 회의가 가까울수록 커지는 값"),
    ("head_fomc_d0_post", "일정", "미국 연준 회의 직후 날이면 1 (모델 테스트에서는 뺌)"),
    ("head_llm_risk_outlook", "AI 점수", "AI가 전망 리포트를 읽고 매긴 하방 위험 강도 (0~3)"),
    ("head_llm_uncert_outlook", "AI 점수", "AI가 전망 리포트를 읽고 매긴 불확실성 강도 (0~3)"),
    ("head_llm_risk_recap", "AI 점수", "AI가 전일 장 요약 리포트를 읽고 매긴 위험 강도 (0~3)"),
    ("head_llm_dir_composite", "AI 점수", "AI가 매긴 방향 점수(시장 전망, 금리, 실적, 외국인 수급, 환율, 경기)를 합친 값 (−1~+1)"),
    ("head_llm_n_outlook", "AI 점수", "그날 점수를 매긴 전망 리포트 수"),
]


def intro_section() -> str:
    """독립 페이지의 첫 화면: 비정형 피처가 무엇인지와 17개 목록."""
    labels = {**HEAD_LABELS, **EXTRA_LABELS}
    rows = [[labels[c], group, meaning] for c, group, meaning in FEATURE_INFO]
    notes = [
        "비정형 피처는 글로 된 자료(증권사 아침 리포트 PDF, 공시)에서 뽑아낸 숫자입니다. 하루에 한 줄, 2026년 1월 2일부터 12월 9일까지 230거래일이 있습니다.",
        "각 날짜의 값은 그날 09:00(장 시작 전)까지 알 수 있는 정보입니다. 건수는 모두 전 거래일 값입니다.",
        "값이 없는 날은 0으로 채우지 않고 비워 둔 자료입니다. 0은 '중립'이라는 뜻이 따로 있기 때문입니다.",
        "원본은 79개 열이고, 여기서 쓴 것은 모델 입력용으로 비율·변화율로 다듬은 17개 열(daily_kospi_head)입니다.",
    ]
    return ('<section class="tile light hero" id="top"><div class="inner"><h1>비정형 피처 테스트</h1>'
            '<p class="lead">증권사 리포트와 공시에서 뽑은 하루 단위 피처가 KOSPI 예측에 도움이 되는지 따로 떼어 본 임시 페이지입니다.</p>'
            f'<ul class="findings">{"".join(f"<li>{x}</li>" for x in notes)}</ul>'
            f'<div class="figs">{table(["피처", "묶음", "뜻"], rows)}</div></div></section>')



def _dec(series: pd.Series) -> int:
    """값의 크기에 맞는 소수 자릿수."""
    top = float(series.abs().max())
    return 0 if top >= 100 else 1 if top >= 10 else 2 if top >= 1 else 3 if top >= 0.1 else 4


def timeline_section() -> tuple[dict, str]:
    """피처별 전체 기간(2026-01-02 ~ 12-09) 변화 그래프. (차트 자료, 본문 HTML).

    피처마다 그래프 하나이고, 맨 위에 같은 기간의 KOSPI 종가를 둡니다.
    각 그래프에는 피처(파란 선)와 KOSPI 하루 수익률(회색 선)을 함께 그립니다. 둘은 단위가 달라서
    각각 표준화(기간 평균을 빼고 표준편차로 나눔)한 값으로 한 세로축에 겹칩니다. 실제 단위의 값은 아래 요약 표에 있습니다.
    """
    import numpy as np
    from src.data.loader import load_config, processed_file, source_csv
    from unstruct_test import HEAD_FILE

    head = pd.read_parquet(processed_file(HEAD_FILE))
    head["date"] = pd.to_datetime(head["date"])
    head = head.drop(columns=["cutoff_ts"]).set_index("date").astype(float)
    close = pd.read_csv(source_csv(load_config()), parse_dates=["date"]).set_index("date")["close"]
    kospi = close.reindex(head.index)
    ret = (np.log(close).diff() * 100).reindex(head.index)   # KOSPI 하루 수익률(%)
    z = lambda v: (v - v.mean()) / v.std()  # noqa: E731  표준화: 기간 평균 0, 표준편차 1
    z_ret = vals(z(ret), 2)
    dates = [f"{d:%Y-%m-%d}" for d in head.index]
    labels = {**HEAD_LABELS, **EXTRA_LABELS}
    charts = {"ut_kospi": {"type": "line", "dates": dates, "dec": 0, "h": 260,
                           "series": [{"name": "KOSPI 종가", "role": "ink", "v": vals(kospi, 1)}]}}
    groups: dict[str, list[str]] = {}
    rows = []
    for col, group, meaning in FEATURE_INFO:
        x = head[col]
        dec = _dec(x)
        # 회색(지수 변동)을 먼저 그려 뒤에 두고, 파란색(피처)을 그 위에 그립니다. 세로축은 표준화한 값 하나입니다.
        series = [{"name": "KOSPI 하루 수익률", "role": "muted", "v": z_ret},
                  {"name": labels[col], "role": "accent", "v": vals(z(x), 2)}]
        charts[f"ut_{col}"] = {"type": "line", "dates": dates, "dec": 1, "h": 260, "ref": 0, "series": series}
        ac = float(x.corr(x.shift(1)))
        seen = x.dropna()
        both = x.notna() & ret.notna()
        same = float(x[both].corr(ret[both], method="spearman"))
        groups.setdefault(group, []).append(
            fig(f"ut_{col}", labels[col], f"{meaning} · 같은 날 수익률과의 순위 상관 {corr(same)}", wide=True))
        rows.append([labels[col], group, f"{seen.index.min():%m-%d}", f"{x.notna().mean() * 100:.0f}%", f"{seen.mean():,.{dec}f}",
                     f"{seen.min():,.{dec}f} ~ {seen.max():,.{dec}f}", f"{ac:.2f}", ac])
    slow = [r[0] for r in rows if r[-1] >= 0.8]
    jumpy = [r[0] for r in rows if r[-1] < 0.3]
    t_sum = table(["피처", "묶음", "첫 값이 있는 날", "채워진 비율", "평균", "최소 ~ 최대", "하루 전 값과의 상관"], [r[:-1] for r in rows],
                  right={2, 3, 4, 5, 6})
    notes = [
        f"가로축은 {head.index.min():%Y년 %m월 %d일} ~ {head.index.max():%m월 %d일}({len(head)}거래일)입니다. "
        + ("KOSPI 종가도 같은 기간 전체를 그렸습니다." if kospi.notna().all() else f"KOSPI 종가는 자료가 있는 {kospi.dropna().index.max():%m월 %d일}까지만 그렸습니다."),
        "<strong>파란 선은 피처의 그날 값, 회색 선은 KOSPI의 하루 수익률(그날 지수가 몇 % 움직였는지)</strong>입니다. 값이 없는 날은 선이 끊어집니다.",
        "두 선은 단위가 달라서 각각 표준화한 값으로 그렸습니다. 세로축의 0은 그 값의 기간 평균이고, +1은 평소보다 표준편차 한 개만큼 높다는 뜻입니다. "
        "실제 단위의 평균과 범위는 맨 아래 표에 있습니다.",
        "두 선이 같은 날 같은 쪽으로 튀면 같이 움직이는 것이고, 반대쪽으로 튀면 거꾸로 움직이는 것입니다. 한쪽이 며칠 늦게 따라 튀는지도 보세요. "
        "각 그래프 제목 아래에 같은 날 수익률과의 순위 상관을 적었습니다.",
        f"<strong>천천히 움직이는 값</strong>(하루 전 값과의 상관 0.8 이상): {', '.join(slow) or '없음'}. 수준 자체가 한 방향으로 흘러서, "
        "수익률과 견주면 우연히 닮아 보이기 쉽습니다.",
        f"<strong>날마다 튀는 값</strong>(하루 전 값과의 상관 0.3 미만): {', '.join(jumpy) or '없음'}. 전날 값이 다음 날 값을 거의 알려 주지 않습니다.",
    ]
    body = "".join(f'<h3 style="max-width:760px;margin:48px auto 0">{g}</h3><div class="figs" style="margin-top:16px">{"".join(figs)}</div>'
                   for g, figs in groups.items())
    html = ('<section class="tile parchment" id="timeline"><div class="inner wide"><p class="eyebrow">기간별 변화</p>'
            '<h2>피처는 어떻게 움직였나</h2><p class="lead">피처 17개의 그날 값을 KOSPI의 하루 변동과 겹쳐 하나씩 그렸습니다. 맨 위는 같은 기간의 KOSPI 종가입니다.</p>'
            f'<ul class="findings">{"".join(f"<li>{x}</li>" for x in notes)}</ul>'
            '<div class="figs">' + fig("ut_kospi", "KOSPI 종가 (같은 기간)", "아래 그래프들과 날짜 눈금이 같습니다", wide=True) + "</div>"
            + body + f'<div class="figs">{t_sum}</div></div></section>')
    return charts, html



MAX_LAG = 10
SLOW_AC = 0.8  # 하루 전 값과의 상관이 이보다 크면 '천천히 움직이는 값'으로 보고 하루 변화량을 씁니다


def leadlag_table(target: str = "ret", control_past_vol: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, float, int]:
    """피처(t일)와 KOSPI 로그수익률(t+k일)의 Spearman 순위 상관, k = -MAX_LAG..+MAX_LAG.

    target="vol" 이면 수익률 대신 변동성(하루 수익률의 절댓값)과 견줍니다.
    control_past_vol=True 이면 최근 5거래일(t-5..t-1) 평균 변동성의 영향을 뺀 부분 순위 상관을 구합니다.
    변동성은 며칠씩 이어지는 성질이 있어서, 피처가 지난 변동성을 따라간 것뿐이어도 앞날의 변동성과 닮아 보이기 때문입니다.

    k > 0: 피처가 먼저 (피처 값이 나온 뒤 k일째 수익률), k < 0: 지수가 먼저 (|k|일 전 수익률), k = 0: 같은 날.
    피처의 t일 값은 t일 09:00 이전 정보이므로 k = 0 도 '피처가 장 시작 전에 나온 뒤의 그날 수익률'입니다.
    돌려주는 값: (상관 표: 행 = 피처, 열 = k), (피처별 정보: 쓴 값 종류), 우연 기준선, 표본 수(중앙값).
    """
    import numpy as np
    from scipy.stats import spearmanr

    from src.data.loader import load_config, processed_file, source_csv
    from unstruct_test import HEAD_FILE

    head = pd.read_parquet(processed_file(HEAD_FILE))
    head["date"] = pd.to_datetime(head["date"])
    head = head.drop(columns=["cutoff_ts"]).set_index("date").astype(float)
    close = pd.read_csv(source_csv(load_config()), parse_dates=["date"]).set_index("date")["close"]
    ret = np.log(close).diff()
    ret = ret[(ret.index >= head.index.min()) & (ret.index <= head.index.max())]
    head = head.reindex(ret.index)
    tgt = ret.abs() if target == "vol" else ret
    past_vol = ret.abs().rolling(5).mean().shift(1)  # t-5..t-1 의 평균 변동성 (t일 09:00 에 이미 아는 값)
    rows, info, sizes = {}, [], []
    for col, _, _ in FEATURE_INFO:
        x = head[col]
        slow = float(x.corr(x.shift(1))) >= SLOW_AC
        if slow:
            x = x.diff()
        vals_k = {}
        for k in range(-MAX_LAG, MAX_LAG + 1):
            y = tgt.shift(-k)
            ok = x.notna() & y.notna() & (past_vol.notna() if control_past_vol else True)
            if ok.sum() <= 30 or x[ok].nunique() <= 1:
                vals_k[k] = float("nan")
            elif control_past_vol:  # 부분 순위 상관: 순위로 바꾼 뒤 과거 변동성으로 설명되는 부분을 빼고 남은 것끼리의 상관
                rx, ry, rz = x[ok].rank(), y[ok].rank(), past_vol[ok].rank()
                ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
                ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
                vals_k[k] = float(np.corrcoef(ex, ey)[0, 1])
            else:
                vals_k[k] = float(spearmanr(x[ok], y[ok])[0])
            sizes.append(int(ok.sum()))
        rows[col] = vals_k
        info.append({"피처": col, "쓴 값": "하루 변화량" if slow else "그날 값"})
    n = int(np.median(sizes))
    # 우연 기준선: 한쪽에 시차 10개를 보므로 10번 견준 것을 감안한 5% 기준 (정규 근사, 2.81 / sqrt(n))
    threshold = 2.81 / np.sqrt(n)
    return pd.DataFrame(rows).T, pd.DataFrame(info).set_index("피처"), float(threshold), n


def leadlag_section() -> tuple[dict, str]:
    """선행·후행 관계 칸. (차트 자료, 본문 HTML)."""
    cc, info, thr, n = leadlag_table()
    labels = {**HEAD_LABELS, **EXTRA_LABELS}
    lead_cols, lag_cols = [k for k in cc.columns if k > 0], [k for k in cc.columns if k < 0]
    rows, verdicts = [], {}
    for col in cc.index:
        r = cc.loc[col]
        lead_k, lag_k = r[lead_cols].abs().idxmax(), r[lag_cols].abs().idxmax()
        lead_v, lag_v, same = r[lead_k], r[lag_k], r[0]
        lead_ok, lag_ok = abs(lead_v) >= thr, abs(lag_v) >= thr
        verdict = ("양쪽 모두" if lead_ok and lag_ok else "피처가 먼저" if lead_ok else "지수가 먼저 (뒤따라감)" if lag_ok else "뚜렷하지 않음")
        verdicts[col] = verdict
        rows.append([labels[col], info.loc[col, "쓴 값"], corr(same), f"{corr(lag_v)} ({abs(lag_k)}일 전 수익률)",
                     f"{corr(lead_v)} ({lead_k}일 뒤 수익률)", verdict])
    t_ll = table(["피처", "쓴 값", "같은 날", "지수가 먼저일 때 가장 큰 상관", "피처가 먼저일 때 가장 큰 상관", "판정"], rows, right={2, 3, 4})
    count = lambda v: [labels[c] for c, x in verdicts.items() if x == v]  # noqa: E731
    over_lead = int((cc[lead_cols].abs() >= thr).sum().sum())
    over_lag = int((cc[lag_cols].abs() >= thr).sum().sum())
    cells = len(cc) * MAX_LAG
    expect = cells * 0.05 / MAX_LAG  # 시차 10개를 감안한 기준이므로 피처 하나당 한쪽에서 5% 꼴
    xl = [("−" + str(-k)) if k < 0 else ("+" + str(k) if k > 0 else "0") for k in cc.columns]
    charts = {"ut_leadlag": {"type": "heat", "negRed": True, "labels": [labels[c] for c in cc.index], "xlabels": xl,
                             "z": [vals(r, 2) for _, r in cc.iterrows()], "lo": 0.0, "hi": 0.35, "dec": 2,
                             "row": "피처: ", "col": "시차(일): ", "lw": 190}}
    name = lambda items: ", ".join(items) if items else "없음"  # noqa: E731
    notes = [
        f"피처의 그날 값과 KOSPI 하루 수익률의 순위 상관을 시차 −{MAX_LAG}일부터 +{MAX_LAG}일까지 구했습니다. "
        "<strong>양수 시차</strong>는 피처가 먼저 나오고 며칠 뒤 수익률과 견준 것(피처가 앞섬)이고, <strong>음수 시차</strong>는 며칠 전 수익률과 견준 것(지수가 앞섬)입니다.",
        f"우연으로도 나올 수 있는 크기의 기준은 ±{thr:.2f}입니다(표본 약 {n}일, 한쪽에 시차 {MAX_LAG}개를 본 것을 감안한 5% 기준). 이보다 작으면 의미를 두기 어렵습니다.",
        f"<strong>지수가 먼저 움직이고 피처가 뒤따라간 경우</strong>: {name(count('지수가 먼저 (뒤따라감)'))}.",
        f"<strong>피처가 먼저 움직인 경우</strong>: {name(count('피처가 먼저'))}. <strong>양쪽 모두</strong>: {name(count('양쪽 모두'))}.",
        f"<strong>어느 쪽도 뚜렷하지 않은 경우</strong>: {name(count('뚜렷하지 않음'))}.",
        f"기준을 넘은 칸은 지수가 먼저인 쪽이 {over_lag}개, 피처가 먼저인 쪽이 {over_lead}개입니다(각각 {cells}칸 중). "
        f"관계가 전혀 없어도 한쪽에서 {expect:.1f}개쯤은 우연히 넘습니다.",
        "천천히 움직이는 피처(하루 전 값과의 상관 0.8 이상)는 수준 대신 하루 변화량을 썼습니다. 수준끼리 견주면 추세 때문에 우연히 닮아 보이기 쉽기 때문입니다.",
    ]
    html = ('<section class="tile light" id="leadlag"><div class="inner wide"><p class="eyebrow">선행·후행</p>'
            '<h2>피처가 먼저인가, 지수가 먼저인가</h2><p class="lead">피처가 지수보다 앞서 움직여야 예측에 쓸 수 있습니다. 시차를 두고 상관을 재서 어느 쪽이 먼저인지 봤습니다.</p>'
            '<div class="stats">'
            + stat(f"{len(count('피처가 먼저')) + len(count('양쪽 모두'))}/{len(cc)}", "며칠 뒤 수익률과 기준 이상으로 관계가 있는 피처")
            + stat(f"{len(count('지수가 먼저 (뒤따라감)')) + len(count('양쪽 모두'))}/{len(cc)}", "며칠 전 수익률과 기준 이상으로 관계가 있는 피처")
            + stat(f"{len(count('뚜렷하지 않음'))}/{len(cc)}", "어느 쪽도 뚜렷하지 않은 피처")
            + stat(f"±{thr:.2f}", "우연으로 볼 수 있는 상관의 기준")
            + f'</div><ul class="findings">{"".join(f"<li>{x}</li>" for x in notes)}</ul><div class="figs">'
            + fig("ut_leadlag", "시차별 순위 상관 (피처 × 시차)", "왼쪽(음수) = 지수가 먼저, 오른쪽(양수) = 피처가 먼저. 파란색 양(+), 빨간색 음(−)", wide=True)
            + t_ll + "</div></div></section>")
    return charts, html



def leadlag_vol_section() -> tuple[dict, str]:
    """변동성에 대한 선행·후행 칸. (차트 자료, 본문 HTML)."""
    raw, info, thr, n = leadlag_table("vol")
    part, _, _, _ = leadlag_table("vol", control_past_vol=True)
    labels = {**HEAD_LABELS, **EXTRA_LABELS}
    ahead = [k for k in raw.columns if k >= 0]   # 그날과 그 뒤 (09:00 에는 아직 모르는 변동성)
    behind = [k for k in raw.columns if k < 0]
    part = part[ahead]
    rows, verdicts = [], {}
    for col in raw.index:
        r, q = raw.loc[col], part.loc[col]
        lag_k, lead_k, part_k = r[behind].abs().idxmax(), r[ahead].abs().idxmax(), q.abs().idxmax()
        lag_ok, lead_ok, part_ok = abs(r[lag_k]) >= thr, abs(r[lead_k]) >= thr, abs(q[part_k]) >= thr
        verdict = ("앞날의 변동성과 관계 있음 (지난 변동성을 빼고도 남음)" if part_ok else
                   "지난 변동성을 따라감 (새 정보 없음)" if lead_ok or lag_ok else "뚜렷하지 않음")
        verdicts[col] = verdict
        rows.append([labels[col], info.loc[col, "쓴 값"], f"{corr(r[lag_k])} ({abs(lag_k)}일 전)",
                     f"{corr(r[lead_k])} ({'그날' if lead_k == 0 else str(lead_k) + '일 뒤'})",
                     f"{corr(q[part_k])} ({'그날' if part_k == 0 else str(part_k) + '일 뒤'})", verdict])
    t_v = table(["피처", "쓴 값", "지난 변동성과 가장 큰 상관", "앞날 변동성과 가장 큰 상관", "지난 변동성을 빼고 남은 상관", "판정"],
                rows, right={2, 3, 4})
    pick = lambda v: [labels[c] for c, x in verdicts.items() if x.startswith(v)]  # noqa: E731
    name = lambda items: ", ".join(items) if items else "없음"  # noqa: E731
    over_part = int((part.abs() >= thr).sum().sum())
    cells = part.size
    expect = len(part) * 0.05
    xl = lambda cols: [("−" + str(-k)) if k < 0 else ("+" + str(k) if k > 0 else "0") for k in cols]  # noqa: E731
    charts = {
        "ut_vol_raw": {"type": "heat", "negRed": True, "labels": [labels[c] for c in raw.index], "xlabels": xl(raw.columns),
                       "z": [vals(r, 2) for _, r in raw.iterrows()], "lo": 0.0, "hi": 0.35, "dec": 2, "row": "피처: ", "col": "시차(일): ", "lw": 190},
        "ut_vol_part": {"type": "heat", "negRed": True, "labels": [labels[c] for c in part.index], "xlabels": xl(part.columns),
                        "z": [vals(r, 2) for _, r in part.iterrows()], "lo": 0.0, "hi": 0.35, "dec": 2, "row": "피처: ", "col": "시차(일): ", "lw": 190},
    }
    notes = [
        "변동성은 하루 수익률의 절댓값(오르든 내리든 얼마나 크게 움직였는지)으로 쟀습니다. 시차의 뜻은 위 칸과 같습니다.",
        "변동성은 출렁이는 날이 며칠씩 이어집니다. 그래서 피처가 지난 며칠의 출렁임을 따라간 것뿐이어도 앞날의 변동성과 상관이 있어 보입니다. "
        "두 번째 그림은 <strong>최근 5거래일 평균 변동성의 영향을 뺀 뒤</strong>에도 남는 관계입니다. 이것이 피처가 새로 알려 주는 부분입니다.",
        f"<strong>지난 변동성을 빼고도 앞날의 변동성과 관계가 남은 피처</strong>: {name(pick('앞날의 변동성과'))}.",
        f"<strong>지난 변동성을 따라간 것으로 설명되는 피처</strong>: {name(pick('지난 변동성을'))}.",
        f"<strong>뚜렷하지 않은 피처</strong>: {name(pick('뚜렷하지'))}.",
        f"두 번째 그림에서 기준(±{thr:.2f})을 넘은 칸은 {cells}칸 중 {over_part}개입니다. 관계가 전혀 없어도 {expect:.1f}개쯤은 우연히 넘습니다.",
    ]
    html = ('<section class="tile parchment" id="leadlag-vol"><div class="inner wide"><p class="eyebrow">선행·후행 · 변동성</p>'
            '<h2>피처는 앞으로의 출렁임을 먼저 알려 주는가</h2><p class="lead">수익률의 방향 대신 움직임의 크기(변동성)와 견주었습니다. 지난 변동성으로 설명되는 부분을 뺀 관계도 따로 봤습니다.</p>'
            '<div class="stats">'
            + stat(f"{len(pick('앞날의 변동성과'))}/{len(raw)}", "지난 변동성을 빼고도 관계가 남은 피처")
            + stat(f"{len(pick('지난 변동성을'))}/{len(raw)}", "지난 변동성을 따라간 피처")
            + stat(f"{len(pick('뚜렷하지'))}/{len(raw)}", "뚜렷하지 않은 피처")
            + stat(f"{over_part}/{cells}", f"기준을 넘은 칸 (우연이면 {expect:.1f}개쯤)")
            + f'</div><ul class="findings">{"".join(f"<li>{x}</li>" for x in notes)}</ul><div class="figs">'
            + fig("ut_vol_raw", "시차별 순위 상관: 피처 × 변동성", "왼쪽(음수) = 지난 변동성, 0과 오른쪽 = 그날과 앞날의 변동성. 파란색 양(+), 빨간색 음(−)", wide=True)
            + fig("ut_vol_part", "지난 변동성의 영향을 뺀 뒤 남은 관계", "최근 5거래일 평균 변동성을 감안한 부분 순위 상관. 그날(0)과 앞날만. 파란색 양(+), 빨간색 음(−)", wide=True)
            + t_v + "</div></div></section>")
    return charts, html



def horizon_table() -> tuple[pd.DataFrame, pd.Series, int]:
    """피처(t일)와 '그날 종가에서 h일 뒤 종가까지의 KOSPI 누적 로그수익률'(h = 1..MAX_LAG)의 Spearman 순위 상관.

    - 행: 피처 17개(그날 값) + 천천히 움직이는 피처의 하루 변화량. 열: h.
    - 우연 기준(Series, 색인 = h): h일 수익률은 이웃한 날끼리 h-1일이 겹치므로 서로 독립인 표본이 대략 n/h 개뿐입니다.
      그래서 기준을 1.96 / sqrt(n / h) 로, h 가 클수록 높게 잡습니다 (5% 수준의 어림값).
    돌려주는 값: (상관 표, h별 우연 기준, 표본 수).
    """
    import numpy as np
    from scipy.stats import spearmanr

    from src.data.loader import load_config, processed_file, source_csv
    from unstruct_test import HEAD_FILE

    head = pd.read_parquet(processed_file(HEAD_FILE))
    head["date"] = pd.to_datetime(head["date"])
    head = head.drop(columns=["cutoff_ts"]).set_index("date").astype(float)
    close = pd.read_csv(source_csv(load_config()), parse_dates=["date"]).set_index("date")["close"]
    logc = np.log(close)
    fwd = pd.DataFrame({h: logc.shift(-h) - logc for h in range(1, MAX_LAG + 1)})  # t 종가 -> t+h 종가
    fwd = fwd[(fwd.index >= head.index.min()) & (fwd.index <= head.index.max())]
    head = head.reindex(fwd.index)
    labels = {**HEAD_LABELS, **EXTRA_LABELS}
    rows, sizes = {}, []
    series: dict[str, pd.Series] = {}
    for col, _, _ in FEATURE_INFO:
        series[labels[col]] = head[col]
    for col, _, _ in FEATURE_INFO:
        if float(head[col].corr(head[col].shift(1))) >= SLOW_AC:
            series[labels[col] + " (하루 변화량)"] = head[col].diff()
    for name, x in series.items():
        vals_h = {}
        for h in fwd.columns:
            ok = x.notna() & fwd[h].notna()
            vals_h[h] = float(spearmanr(x[ok], fwd.loc[ok, h])[0]) if ok.sum() > 30 and x[ok].nunique() > 1 else float("nan")
            sizes.append(int(ok.sum()))
        rows[name] = vals_h
    n = int(np.median(sizes))
    threshold = pd.Series({h: 1.96 / np.sqrt(n / h) for h in fwd.columns})
    return pd.DataFrame(rows).T, threshold, n


def horizon_section() -> tuple[dict, str]:
    """'1~10일 뒤 지수와의 상관' 칸. (차트 자료, 본문 HTML)."""
    cc, thr, n = horizon_table()
    over = cc.abs().ge(thr, axis=1)
    rows, strong = [], []
    for name in cc.index:
        r = cc.loc[name]
        h_best = int(r.abs().idxmax())
        hs = [int(h) for h in cc.columns if over.loc[name, h]]
        if hs:
            strong.append(name)
        rows.append([name, corr(r[1]), corr(r[5]), corr(r[10]), f"{corr(r[h_best])} ({h_best}일 뒤)", f"±{thr[h_best]:.2f}",
                     ("기준 넘음: " + ", ".join(f"{h}일" for h in hs)) if hs else "기준 안쪽"])
    t_h = table(["피처", "1일 뒤", "5일 뒤", "10일 뒤", "가장 큰 상관", "그 기간의 우연 기준", "판정"], rows, right={1, 2, 3, 4, 5})
    n_over, cells = int(over.sum().sum()), int(cc.notna().sum().sum())
    slow_names = [x for x in cc.index if x.endswith("(하루 변화량)")]
    slow_level = [x.replace(" (하루 변화량)", "") for x in slow_names]
    level_over = [x for x in slow_level if x in strong]
    diff_over = [x for x in slow_names if x in strong]
    fast_over = [x for x in strong if x not in slow_level and x not in slow_names]
    name = lambda items: ", ".join(items) if items else "없음"  # noqa: E731
    charts = {"ut_horizon": {"type": "heat", "negRed": True, "labels": list(cc.index), "xlabels": [f"{h}일 뒤" for h in cc.columns],
                             "z": [vals(r, 2) for _, r in cc.iterrows()], "lo": 0.0, "hi": 0.5, "dec": 2,
                             "row": "피처: ", "col": "", "lw": 230}}
    notes = [
        f"피처의 그날 값과, <strong>그날 종가에서 h일 뒤 종가까지 KOSPI가 움직인 폭(누적 수익률)</strong>의 순위 상관입니다(h = 1 ~ {MAX_LAG}). "
        "예측 모델이 맞히려는 값과 같은 것입니다. 지수의 수준 자체와 견주면 추세 때문에 우연히 닮아 보여서 쓰지 않았습니다.",
        f"<strong>우연 기준은 기간마다 다릅니다.</strong> 1일 뒤는 ±{thr[1]:.2f}, 5일 뒤는 ±{thr[5]:.2f}, 10일 뒤는 ±{thr[10]:.2f}입니다(표본 약 {n}일). "
        "기간이 길수록 이웃한 날의 수익률 구간이 겹쳐서, 서로 다른 정보를 가진 표본이 줄어들기 때문입니다. 색이 진해도 이 기준 안쪽이면 의미를 두기 어렵습니다.",
        f"<strong>기준을 넘은 칸은 {cells}칸 중 {n_over}개</strong>입니다. 관계가 전혀 없어도 5%쯤({cells * 0.05:.0f}개)은 우연히 넘습니다.",
        "날마다 움직이는 피처 가운데 " + (f"기준을 넘은 것: {name(fast_over)}." if fast_over else "기준을 넘은 것은 없습니다."),
        "천천히 움직이는 피처를 그날 값으로 보면 "
        + (f"기준을 넘는 것이 있습니다: {name(level_over)}. " if level_over else "기준을 넘는 것이 없습니다. ")
        + "같은 피처를 하루 변화량으로 바꿔 보면 "
        + (f"기준을 넘는 것이 있습니다: {name(diff_over)}. " if diff_over else "기준을 넘는 것이 없습니다. ")
        + "그날 값으로만 크게 나오고 변화량으로는 사라지는 관계는, 값의 수준이 한 해 동안 한 방향으로 흘러간 데서 나온 것일 가능성이 큽니다.",
        "양(+)의 상관은 피처가 높은 날 뒤에 지수가 오르는 경향, 음(−)의 상관은 내리는 경향을 뜻합니다.",
    ]
    html = ('<section class="tile light" id="horizon"><div class="inner wide"><p class="eyebrow">1 ~ 10일 뒤</p>'
            '<h2>피처는 며칠 뒤의 지수와 관계가 있는가</h2><p class="lead">피처의 그날 값과 1일 뒤부터 10일 뒤까지의 KOSPI 누적 수익률을 하나씩 견주었습니다.</p>'
            '<div class="stats">'
            + stat(f"{n_over}/{cells}", f"우연 기준을 넘은 칸 (우연이면 {cells * 0.05:.0f}개쯤)")
            + stat(f"{len(fast_over)}/{len(cc) - len(slow_names) - len(slow_level)}", "기준을 넘은 칸이 있는 피처 (날마다 움직이는 값)")
            + stat(f"±{thr[1]:.2f} → ±{thr[10]:.2f}", "우연 기준 (1일 뒤 → 10일 뒤)")
            + stat(f"{n}일", "표본 (2026년)")
            + f'</div><ul class="findings">{"".join(f"<li>{x}</li>" for x in notes)}</ul><div class="figs">'
            + fig("ut_horizon", "피처 × 며칠 뒤까지의 지수 수익률: 순위 상관", "파란색 양(+), 빨간색 음(−). 진할수록 큼. 우연 기준은 오른쪽으로 갈수록 높아집니다", wide=True)
            + t_h + "</div></div></section>")
    return charts, html



SIGNED = {"head_deposit_chg_pct", "head_prog_net_total", "head_fut_foreign", "head_basis_pct", "head_llm_dir_composite"}  # 0 을 기준으로 +/- 가 뜻을 갖는 피처
DIR_COLS = ["전날", "당일"] + [f"{h}일 뒤" for h in range(1, MAX_LAG + 1)]


def direction_table(kind: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """피처의 방향과 KOSPI 의 방향이 일치한 날의 비율. 크기는 쓰지 않고 방향(+/-)만 견줍니다.

    kind="change": 피처의 방향 = 전날보다 올랐는가(+) 내렸는가(-). 값이 같거나 비어 있는 날은 뺍니다.
    kind="level" : 피처의 방향 = 부호가 뜻을 갖는 피처(SIGNED)는 0 보다 큰가, 나머지는 기간 중간값보다 높은가.
    지수의 방향: '전날' = 전 거래일 등락, '당일' = 그날 등락(전일 종가 -> 그날 종가), 'h일 뒤' = 그날 종가 -> h일 뒤 종가.
    돌려주는 값: (일치율 - 우연 기대 일치율, %p), (일치율 %), (견준 날 수), (열별 우연 기준 %p).
      우연 기대 일치율 = 두 방향이 서로 무관할 때의 일치율 = p*q + (1-p)*(1-q)  (p, q = 각각 + 인 날의 비율).
      우연 기준 = 1.96 * 0.5 / sqrt(n / h). h일 수익률은 구간이 겹치므로 h 가 클수록 기준이 높습니다 ('전날'·'당일'은 h = 1).
    """
    import numpy as np

    from src.data.loader import load_config, processed_file, source_csv
    from unstruct_test import HEAD_FILE

    head = pd.read_parquet(processed_file(HEAD_FILE))
    head["date"] = pd.to_datetime(head["date"])
    head = head.drop(columns=["cutoff_ts"]).set_index("date").astype(float)
    close = pd.read_csv(source_csv(load_config()), parse_dates=["date"]).set_index("date")["close"]
    ret = close.diff()
    idx = pd.DataFrame({"전날": np.sign(ret.shift(1)), "당일": np.sign(ret)})
    for h in range(1, MAX_LAG + 1):
        idx[f"{h}일 뒤"] = np.sign(close.shift(-h) - close)
    idx = idx[(idx.index >= head.index.min()) & (idx.index <= head.index.max())].replace(0, np.nan)
    head = head.reindex(idx.index)
    labels = {**HEAD_LABELS, **EXTRA_LABELS}
    excess, rate, count = {}, {}, {}
    for col, _, _ in FEATURE_INFO:
        x = head[col]
        d = np.sign(x.diff()) if kind == "change" else np.sign(x - (0.0 if col in SIGNED else x.median()))
        d = d.replace(0, np.nan)
        e_row, r_row, n_row = {}, {}, {}
        for c in DIR_COLS:
            ok = d.notna() & idx[c].notna()
            n = int(ok.sum())
            n_row[c] = n
            if n < 40:
                e_row[c], r_row[c] = float("nan"), float("nan")
                continue
            p, q = float((d[ok] > 0).mean()), float((idx.loc[ok, c] > 0).mean())
            hit = float((d[ok] == idx.loc[ok, c]).mean())
            r_row[c], e_row[c] = hit * 100, (hit - (p * q + (1 - p) * (1 - q))) * 100
        excess[labels[col]], rate[labels[col]], count[labels[col]] = e_row, r_row, n_row
    n_med = float(np.nanmedian([v for row in count.values() for v in row.values() if v >= 40]))
    overlap = {"전날": 1, "당일": 1, **{f"{h}일 뒤": h for h in range(1, MAX_LAG + 1)}}
    thr = pd.Series({c: 1.96 * 0.5 / np.sqrt(n_med / h) * 100 for c, h in overlap.items()})
    return pd.DataFrame(excess).T[DIR_COLS], pd.DataFrame(rate).T[DIR_COLS], pd.DataFrame(count).T[DIR_COLS], thr


def direction_section() -> tuple[dict, str]:
    """'방향 일치' 칸. (차트 자료, 본문 HTML)."""
    out = {k: direction_table(k) for k in ("change", "level")}
    charts, tables, summary = {}, {}, {}
    pct_s = lambda v: "–" if pd.isna(v) else f"{v:.0f}%"  # noqa: E731
    for kind, (ex, rate, cnt, thr) in out.items():
        over = ex.abs().ge(thr, axis=1)
        charts[f"ut_dir_{kind}"] = {"type": "heat", "negRed": True, "labels": list(ex.index), "xlabels": DIR_COLS,
                                    "z": [vals(r, 0) for _, r in ex.iterrows()], "lo": 0.0, "hi": 25.0, "dec": 0, "unit": "%p",
                                    "row": "피처: ", "col": "", "lw": 190}
        rows = []
        for name in ex.index:
            hits = [c for c in DIR_COLS if over.loc[name, c]]
            rows.append([name, pct_s(rate.loc[name, "전날"]), pct_s(rate.loc[name, "당일"]), pct_s(rate.loc[name, "1일 뒤"]),
                         pct_s(rate.loc[name, "5일 뒤"]), pct_s(rate.loc[name, "10일 뒤"]), f"{int(cnt.loc[name, '당일'])}일",
                         ("기준 넘음: " + ", ".join(f"{c} ({'같은' if ex.loc[name, c] > 0 else '반대'} 방향)" for c in hits)) if hits else "기준 안쪽"])
        tables[kind] = table(["피처", "전날", "당일", "1일 뒤", "5일 뒤", "10일 뒤", "견준 날 수", "판정"], rows, right={1, 2, 3, 4, 5, 6})
        ahead = [c for c in DIR_COLS if c not in ("전날", "당일")]
        summary[kind] = {"past": [f"{n} (전날 {rate.loc[n, '전날']:.0f}%)" for n in ex.index if over.loc[n, "전날"]],
                         "same": [f"{n} ({rate.loc[n, '당일']:.0f}%)" for n in ex.index if over.loc[n, "당일"]],
                         "ahead_cells": int(over[ahead].sum().sum()), "ahead_total": int(ex[ahead].notna().sum().sum()),
                         "ahead": [f"{n} ({c} {rate.loc[n, c]:.0f}%)" for n in ex.index for c in ahead if over.loc[n, c]],
                         "thr": thr}
    name = lambda items: ", ".join(items) if items else "없음"  # noqa: E731
    ch, lv = summary["change"], summary["level"]
    thr = ch["thr"]
    notes = [
        "크기는 보지 않고 <strong>방향이 같았던 날의 비율(일치율)</strong>만 셌습니다. 지수의 방향은 올랐는가 내렸는가이고, "
        "'전날'은 전 거래일, '당일'은 그날, 'h일 뒤'는 그날 종가에서 h일 뒤 종가까지입니다.",
        "피처의 방향은 두 가지로 봤습니다. <strong>변화 방향</strong>은 전날보다 올랐는가 내렸는가이고, <strong>값의 방향</strong>은 "
        "부호가 뜻을 갖는 피처(예탁금 변화율, 프로그램 순매수, 외국인 선물 순매수, 선물 베이시스, AI 방향 점수)는 0보다 큰가, 나머지는 기간 중간값보다 높은가입니다.",
        "<strong>일치율 50%가 '무관'입니다.</strong> 50%보다 높으면 같은 방향으로, 낮으면 반대 방향으로 움직이는 경향입니다(30%는 '70%는 반대로 움직인다'는 뜻). "
        "그림의 숫자는 일치율에서 우연 기대 일치율을 뺀 값(%p)이라, 0에 가까울수록 무관합니다.",
        f"우연 기준은 전날·당일·1일 뒤가 ±{thr['당일']:.0f}%p, 5일 뒤 ±{thr['5일 뒤']:.0f}%p, 10일 뒤 ±{thr['10일 뒤']:.0f}%p입니다. "
        "기간이 길수록 구간이 겹쳐 기준이 높아집니다.",
        f"<strong>전날 지수 방향과 일치율이 기준을 넘은 피처</strong> — 변화 방향: {name(ch['past'])}. 값의 방향: {name(lv['past'])}.",
        f"<strong>당일 지수 방향과 기준을 넘은 피처</strong> — 변화 방향: {name(ch['same'])}. 값의 방향: {name(lv['same'])}.",
        f"<strong>1 ~ {MAX_LAG}일 뒤 지수 방향과 기준을 넘은 칸</strong>은 변화 방향 {ch['ahead_total']}칸 중 {ch['ahead_cells']}개, 값의 방향 {lv['ahead_total']}칸 중 {lv['ahead_cells']}개입니다"
        f"(우연이면 각각 {ch['ahead_total'] * 0.05:.0f}개쯤). 해당 칸: {name(ch['ahead'] + lv['ahead'])}.",
    ]
    html = ('<section class="tile parchment" id="direction"><div class="inner wide"><p class="eyebrow">방향 일치</p>'
            '<h2>피처의 방향은 지수의 방향과 얼마나 일치하는가</h2><p class="lead">움직임의 크기는 빼고, 오르내린 방향이 같았던 날의 비율만 셌습니다.</p>'
            '<div class="stats">'
            + stat(f"{len(ch['past'])} · {len(lv['past'])}", "전날 지수 방향과 기준을 넘은 피처 수 (변화 방향 · 값의 방향)")
            + stat(f"{len(ch['same'])} · {len(lv['same'])}", "당일 지수 방향과 기준을 넘은 피처 수")
            + stat(f"{ch['ahead_cells']} · {lv['ahead_cells']}", f"1~{MAX_LAG}일 뒤에서 기준을 넘은 칸 (각 {ch['ahead_total']}칸, 우연이면 {ch['ahead_total'] * 0.05:.0f}개쯤)")
            + stat(f"±{thr['당일']:.0f}%p", "우연 기준 (전날·당일·1일 뒤)")
            + f'</div><ul class="findings">{"".join(f"<li>{x}</li>" for x in notes)}</ul><div class="figs">'
            + fig("ut_dir_change", "변화 방향(전날보다 올랐나)과 지수 방향의 일치", "일치율 − 우연 기대 일치율(%p). 파란색 = 같은 방향으로, 빨간색 = 반대 방향으로 움직이는 경향", wide=True)
            + tables["change"]
            + fig("ut_dir_level", "값의 방향(0 또는 중간값보다 높은가)과 지수 방향의 일치", "일치율 − 우연 기대 일치율(%p). 파란색 = 같은 방향, 빨간색 = 반대 방향. 표의 숫자는 일치율(%)", wide=True)
            + tables["level"] + "</div></div></section>")
    return charts, html


if __name__ == "__main__":
    for view, (c, h, _) in build().items():
        print(view, len(h), list(c))

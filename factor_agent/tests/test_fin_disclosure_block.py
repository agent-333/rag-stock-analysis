"""공시 블록(fin/disclosure_block.py) 시험.

앞쪽은 작은 가짜 자료로 규칙을 확인하고, 뒤쪽은 캐시(fin.extract disclosure)가 있어야 돈다.
실행: 작업 폴더 factor_agent에서  python -m pytest tests/test_fin_disclosure_block.py -q
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from fin import disclosure_block as dis
from fin import extract

CACHE = extract.CACHE
STK = CACHE / "kospi_stk_daily.parquet"


def _rp(p: Path) -> pd.DataFrame:
    return duckdb.sql(f"select * from read_parquet('{Path(p).as_posix()}')").df()


# ------------------------------------------------------------------ 종목 캐시
def test_stock_cache_agrees_with_theme_caps():
    """종목 캐시의 시총은 테마 캐시(같은 KRX 원천, 다른 추출 경로)와 종목·날짜마다 같다."""
    a, b = _rp(STK), _rp(CACHE / "theme_caps.parquet")
    m = b.merge(a, on=["d", "code"], how="left", suffixes=("_theme", "_stk"))
    assert m.cap_stk.notna().all()
    assert (m.cap_theme == m.cap_stk).all()


def test_stock_cache_sums_to_kospi_total():
    """날짜별 종목 시총 합은 kospi_total.parquet과 같다."""
    a = _rp(STK).groupby("d").cap.sum()
    t = _rp(CACHE / "kospi_total.parquet").set_index("d").kospi_cap
    common = a.index.intersection(t.index)
    assert len(common) == len(t)
    assert ((a[common] - t[common]).abs() < 1).all()


def test_stock_cache_return_is_close_to_close():
    """ret은 그날 등락률이다: 삼성전자 2026-04-07(1분기 잠정실적 날) 종가 변화와 맞는다."""
    a = _rp(STK)
    s = a[a.code == "005930"].set_index("d").sort_index()
    i = list(s.index).index("20260407")
    want = s.close.iloc[i] / s.close.iloc[i - 1] - 1
    assert abs(s.ret.iloc[i] - want) < 6e-5      # KRX 등락률은 소수 둘째 자리(%)까지


# ------------------------------------------------------------------ 규칙 (작은 가짜 자료)
DAYS = ["20260330", "20260331", "20260401", "20260402", "20260403", "20260406", "20260407"]


def _market(rets: dict | None = None):
    """회사 A·B·C 시총 60·30·10(매일 같음), 수익률은 지정한 날만 0이 아님."""
    caps = pd.DataFrame({"A": 60.0, "B": 30.0, "C": 10.0}, index=DAYS)
    r = pd.DataFrame(0.0, index=DAYS, columns=["A", "B", "C"])
    idx = pd.Series(0.0, index=DAYS)
    for (d, c), v in (rets or {}).items():
        if c == "IDX":
            idx[d] = v
        else:
            r.loc[d, c] = v
    return caps, r, idx


def _events(rows):
    return pd.DataFrame(rows, columns=["code", "quarter", "ann_dt", "source"])


def test_season_quarter_is_latest_quarter_end_before_session():
    assert dis.season_quarter("20260102") == "2025Q4"
    assert dis.season_quarter("20260331") == "2025Q4"     # 분기 말일 세션은 아직 앞 분기 시즌
    assert dis.season_quarter("20260401") == "2026Q1"
    assert dis.season_quarter("20261201") == "2026Q3"


def test_first_disclosure_is_earlier_of_prelim_and_regular():
    prelim = pd.DataFrame([("A", "2026Q1", "20260407"), ("A", "2026Q1", "20260430"), ("B", "2026Q1", "20260520")],
                          columns=["code", "quarter", "rcept_dt"])
    regular = pd.DataFrame([("A", "2026Q1", "20260515"), ("B", "2026Q1", "20260515"), ("C", "2026Q1", "20260514")],
                           columns=["code", "quarter", "first_dt"])
    ev = dis.first_disclosures(prelim, regular).set_index("code")
    assert ev.loc["A", "ann_dt"] == "20260407" and ev.loc["A", "source"] == "prelim"
    assert ev.loc["B", "ann_dt"] == "20260515" and ev.loc["B", "source"] == "regular"   # 잠정이 정기보다 늦음
    assert ev.loc["C", "ann_dt"] == "20260514" and ev.loc["C", "source"] == "regular"   # 잠정 없음


def test_progress_counts_only_filings_before_session_date():
    caps, r, idx = _market()
    ev = _events([("A", "2026Q1", "20260402", "prelim")])
    f = dis.features(DAYS, ev, caps, r, idx)
    assert f.loc["20260402", "progress"] == 0.0          # 당일 공시는 그날 장 전에 알 수 없다
    assert f.loc["20260403", "progress"] == pytest.approx(0.6)
    assert f.loc["20260406", "progress"] == pytest.approx(0.6)


def test_new_announcers_cover_filings_since_previous_session_including_weekend():
    caps, r, idx = _market()
    ev = _events([("A", "2026Q1", "20260402", "prelim"), ("B", "2026Q1", "20260404", "prelim")])   # 4/4는 토요일
    f = dis.features(DAYS, ev, caps, r, idx)
    assert f.loc["20260403", "ann_cap_d1"] == pytest.approx(0.6) and f.loc["20260403", "ann_top_d1"] == pytest.approx(0.6)
    assert f.loc["20260406", "ann_cap_d1"] == pytest.approx(0.3) and f.loc["20260406", "ann_top_d1"] == pytest.approx(0.3)
    assert f.loc["20260406", "progress"] == pytest.approx(0.9)
    assert f.loc["20260407", "ann_cap_d1"] == 0.0 and f.loc["20260407", "ann_top_d1"] == 0.0


def test_progress_resets_when_new_season_starts():
    caps, r, idx = _market()
    ev = _events([("A", "2025Q4", "20260210", "prelim"), ("B", "2025Q4", "20260318", "regular")])
    f = dis.features(DAYS, ev, caps, r, idx)
    assert f.loc["20260331", "progress"] == pytest.approx(0.9)    # 2025Q4 시즌 마지막 세션
    assert f.loc["20260401", "progress"] == 0.0                   # 2026Q1 시즌 첫 세션
    assert f.loc["20260331", "season_q4"] == 1 and f.loc["20260401", "season_q4"] == 0
    assert f.loc["20260401", "season_day"] == 1 and f.loc["20260403", "season_day"] == 3


def test_reaction_uses_announcement_day_and_next_day_known_so_far():
    caps, r, idx = _market({("20260401", "A"): 0.05, ("20260402", "A"): -0.02, ("20260401", "IDX"): 0.01})
    ev = _events([("A", "2026Q1", "20260401", "prelim")])
    f = dis.features(DAYS, ev, caps, r, idx)
    d1 = math.log(1.05) - math.log(1.01)
    d2 = d1 + math.log(0.98)
    assert pd.isna(f.loc["20260401", "react_net"])                      # 아직 발표 전
    assert f.loc["20260402", "react_net"] == pytest.approx(d1)          # 발표일 하루치
    assert f.loc["20260403", "react_net"] == pytest.approx(d2)          # 발표일 + 다음 날
    assert f.loc["20260406", "react_net"] == pytest.approx(d2)          # 그 뒤로는 고정
    assert f.loc["20260403", "react_abs"] == pytest.approx(abs(d2))


def test_reaction_of_weekend_filing_starts_on_next_trading_day():
    caps, r, idx = _market({("20260406", "B"): 0.10})
    ev = _events([("B", "2026Q1", "20260404", "prelim")])
    f = dis.features(DAYS, ev, caps, r, idx)
    assert f.loc["20260406", "progress"] == pytest.approx(0.3)          # 공시는 알지만
    assert pd.isna(f.loc["20260406", "react_net"])                      # 반응 첫날(4/6) 종가는 아직 모름
    assert f.loc["20260407", "react_net"] == pytest.approx(math.log(1.10))


def test_reaction_is_cap_weighted_with_pre_announcement_weights():
    caps, r, idx = _market({("20260401", "A"): 0.02, ("20260401", "B"): -0.04})
    ev = _events([("A", "2026Q1", "20260401", "prelim"), ("B", "2026Q1", "20260401", "prelim")])
    f = dis.features(DAYS, ev, caps, r, idx)
    a, b = math.log(1.02), math.log(0.96)
    assert f.loc["20260402", "react_net"] == pytest.approx((0.6 * a + 0.3 * b) / 0.9)
    assert f.loc["20260402", "react_abs"] == pytest.approx((0.6 * abs(a) + 0.3 * abs(b)) / 0.9)


def test_filing_kind_separates_own_results_from_subsidiary_and_forecast():
    k = dis.filing_kind
    assert k("연결재무제표기준영업(잠정)실적(공정공시)") == "prelim"
    assert k("[기재정정]영업(잠정)실적(공정공시)") == "prelim"
    assert k("연결재무제표기준영업(잠정)실적(공정공시)(자회사의 주요경영사항)") is None      # 자회사 실적
    assert k("매출액또는손익구조30%(대규모법인은15%)이상변경") == "chg30"
    assert k("매출액또는손익구조30%(대규모법인15%)미만변경(자율공시)") == "chg30"
    assert k("매출액또는손익구조30%(대규모법인은15%)이상변경(자회사의 주요경영사항)") is None
    assert k("결산실적공시예고(안내공시)") == "notice"
    assert k("연결재무제표기준영업실적등에대한전망(공정공시)") is None                        # 전망은 실적 발표가 아니다
    assert k("기업설명회(IR)개최(안내공시)") is None


def test_prelim_quarter_needs_quarter_end_and_three_months_or_longer():
    q = dis.prelim_quarter
    assert q("2026-01-01", "2026-03-31") == "2026Q1"
    assert q("2026-04-01", "2026-06-30") == "2026Q2"
    assert q("2025-01-01", "2025-12-31") == "2025Q4"      # 연간 실적만 낸 잠정도 4분기 실적의 첫 공개
    assert q("2026-04-01", "2026-04-30") is None           # 월간 실적(판매 대수 등)
    assert q("2026-02-01", "2026-04-30") is None           # 분기 말이 아닌 결산
    assert q(None, None) is None
    assert q(float("nan"), float("nan")) is None           # 표에서 온 빈칸


def test_prelim_quarter_accepts_short_first_period_of_new_company():
    assert dis.prelim_quarter("2025-11-03", "2025-12-31") == "2025Q4"    # 신설 법인의 59일짜리 첫 분기


def test_refiling_counts_only_later_prelim_dates_of_already_announced_company():
    caps, r, idx = _market()
    ev = _events([("A", "2026Q1", "20260401", "prelim")])
    prelim = pd.DataFrame([("A", "2026Q1", "20260401"), ("A", "2026Q1", "20260403")], columns=["code", "quarter", "rcept_dt"])
    f = dis.features(DAYS, ev, caps, r, idx, prelim=prelim)
    assert f.loc["20260402", "ann_cap_d1"] == pytest.approx(0.6) and f.loc["20260402", "reann_cap_d1"] == 0.0
    assert f.loc["20260406", "reann_cap_d1"] == pytest.approx(0.6) and f.loc["20260406", "ann_cap_d1"] == 0.0
    assert f.loc["20260407", "reann_cap_d1"] == 0.0


PREV = [("A", "2025Q4", "20260105", "prelim"),     # 분기 말 뒤 5일 → 이번 분기 예상 4/5
        ("B", "2025Q4", "20260120", "prelim"),     # 20일 → 4/20
        ("C", "2025Q4", "20260311", "regular")]    # 70일 → 6/9


def test_expected_uses_previous_quarter_lag_within_two_weeks():
    caps, r, idx = _market()
    f = dis.features(DAYS, _events(PREV), caps, r, idx)
    assert f.loc["20260401", "exp_cap_2w"] == pytest.approx(0.6)       # 4/14까지: A만
    assert f.loc["20260401", "exp_top_2w"] == pytest.approx(0.6)
    assert f.loc["20260407", "exp_cap_2w"] == pytest.approx(0.9)       # 4/20까지: A(예상일 지남, 아직 미발표)와 B
    assert f.loc["20260407", "exp_top_2w"] == pytest.approx(0.6)


def test_expected_drops_company_once_it_has_announced():
    caps, r, idx = _market()
    f = dis.features(DAYS, _events(PREV + [("A", "2026Q1", "20260402", "prelim")]), caps, r, idx)
    assert f.loc["20260402", "exp_cap_2w"] == pytest.approx(0.6)       # 4/2 공시는 4/2 세션에는 아직 모름
    assert f.loc["20260403", "exp_cap_2w"] == 0.0                      # A 발표 뒤, B는 아직 창 밖(4/16까지)
    assert f.loc["20260407", "exp_cap_2w"] == pytest.approx(0.3)       # B만


def test_expected_is_missing_when_previous_quarter_dates_are_unknown():
    caps, r, idx = _market()
    f = dis.features(DAYS, _events([("A", "2026Q1", "20260402", "prelim")]), caps, r, idx)
    assert f.loc["20260401":, "exp_cap_2w"].isna().all() and f.loc["20260401":, "exp_top_2w"].isna().all()


# ------------------------------------------------------------------ 공시 캐시 (fin.extract disclosure)
needs_cache = pytest.mark.skipif(not (CACHE / "dis_filings.json").exists(), reason="공시 캐시 없음: python -m fin.extract disclosure")


@pytest.fixture(scope="module")
def filings():
    return pd.DataFrame(json.loads((CACHE / "dis_filings.json").read_text(encoding="utf-8")))


@needs_cache
def test_quarterly_prelim_count_matches_v11_independent_count(filings):
    """자회사 공시를 뺀 3개월 잠정실적 문서 1,345건·350사 (설계 v1.1 3절의 독립 집계)."""
    p = filings[(filings.kind == "prelim") & filings.period_start.notna()]
    n = (pd.to_datetime(p.period_end) - pd.to_datetime(p.period_start)).dt.days + 1
    q = p[n.between(80, 100)]
    assert len(q) == 1345 and q.code.nunique() == 350


@needs_cache
def test_samsung_files_prelim_twice_each_quarter(filings):
    s = filings[(filings.kind == "prelim") & (filings.code == "005930")]
    got = sorted(set(s[s.period_end == "2026-03-31"].rcept_dt))
    assert got == ["20260407", "20260430"]


@needs_cache
def test_regular_cache_covers_each_quarter_of_2026_list():
    r = pd.DataFrame(json.loads((CACHE / "dis_regular.json").read_text(encoding="utf-8")))
    n = r.groupby("quarter").code.nunique()
    for q in ("2025Q4", "2026Q1", "2026Q2", "2026Q3"):
        assert n[q] >= 780
    assert not r.duplicated(["code", "quarter"]).any()


@needs_cache
def test_company_daily_adds_preferred_shares_to_company_cap():
    c = _rp(CACHE / "dis_company_daily.parquet")
    s = _rp(STK)
    want = s[(s.d == "20260630") & s.code.isin(["005930", "005935"])].cap.sum()
    got = c[(c.d == "20260630") & (c.code == "005930")].cap.iloc[0]
    assert got == want


def test_first_disclosure_source_names_the_earliest_filing_kind():
    early = pd.DataFrame([("A", "2025Q4", "20260210", "chg30"), ("A", "2025Q4", "20260129", "prelim"),
                          ("B", "2025Q4", "20260212", "chg30")], columns=["code", "quarter", "rcept_dt", "kind"])
    regular = pd.DataFrame([("A", "2025Q4", "20260318"), ("B", "2025Q4", "20260318")], columns=["code", "quarter", "first_dt"])
    ev = dis.first_disclosures(early, regular).set_index("code")
    assert ev.loc["A", "ann_dt"] == "20260129" and ev.loc["A", "source"] == "prelim"
    assert ev.loc["B", "ann_dt"] == "20260212" and ev.loc["B", "source"] == "chg30"


def test_chg30_filing_in_first_quarter_belongs_to_previous_fiscal_year():
    assert dis.chg30_quarter("20260212") == "2025Q4"
    assert dis.chg30_quarter("20260331") == "2025Q4"
    assert dis.chg30_quarter("20260815") is None        # 1~3월 밖은 12월 결산 연간 실적이 아니다


# ------------------------------------------------------------------ 공시 블록 (캐시 필요)
@pytest.fixture(scope="module")
def built():
    return dis.build()


@needs_cache
def test_sessions_start_with_first_covered_season_and_follow_asof(built):
    tab, _ = built
    assert tab.index[0] == "20260102" and tab.index[-1] == "20261201"
    assert (tab.index > tab["asof"]).all()
    assert list(tab.index[:-1]) == list(tab["asof"].iloc[1:])


@needs_cache
def test_known_first_disclosure_dates(built):
    _, ev = built
    e = ev.set_index(["code", "quarter"])
    assert e.loc[("005930", "2026Q1"), "ann_dt"] == "20260407" and e.loc[("005930", "2026Q1"), "source"] == "prelim"
    assert e.loc[("000660", "2026Q1"), "ann_dt"] == "20260423"
    assert e.loc[("005930", "2025Q4"), "ann_dt"] == "20260108"


@needs_cache
def test_samsung_prelim_is_visible_from_next_session_only(built):
    tab, _ = built
    assert tab.loc["20260407", "ann_top_d1"] < 0.05                     # 4/7 장 전에는 아직 모른다
    assert 0.22 < tab.loc["20260408", "ann_top_d1"] < 0.32              # 삼성전자 시총 비율
    assert tab.loc["20260408", "ann_cap_d1"] >= tab.loc["20260408", "ann_top_d1"]
    jump = tab.loc["20260408", "progress"] - tab.loc["20260407", "progress"]
    assert abs(jump - tab.loc["20260408", "ann_cap_d1"]) < 0.01


@needs_cache
def test_samsung_confirmed_results_count_as_refiling(built):
    tab, _ = built
    s = tab.index[tab.index > "20260430"][0]                             # 4/30 재공시 뒤 첫 세션
    assert tab.loc[s, "reann_cap_d1"] > 0.22


@needs_cache
def test_progress_is_complete_at_the_end_of_each_season(built):
    tab, _ = built
    for s in ("20260331", "20260630", "20260930"):
        assert tab.loc[s, "progress"] > 0.99
    assert ((tab.progress >= 0) & (tab.progress <= 1 + 1e-9)).all()


@needs_cache
def test_expected_columns_start_with_second_season(built):
    tab, _ = built
    assert tab.loc[:"20260331", "exp_cap_2w"].isna().all()               # 2025년 3분기 발표일을 모른다
    assert tab.loc["20260401":, "exp_cap_2w"].notna().all()
    assert tab.loc["20260401", "exp_top_2w"] > 0.22                      # 삼성전자 잠정실적이 2주 안에 예상됨


@needs_cache
def test_truncation_invariance_random_20(built):
    """그날까지의 자료만으로 다시 계산해도 같은 값이다(미래 정보를 쓰지 않는다)."""
    tab, _ = built
    random.seed(7)
    for s in random.sample(list(tab.index[5:]), 20):
        asof = tab.loc[s, "asof"]
        cut, _ = dis.build(until=asof, last_session=s)
        a, b = cut.loc[s, list(dis.COLUMNS)], tab.loc[s, list(dis.COLUMNS)]
        assert ((a - b).abs().fillna(0) < 1e-12).all() and (a.isna() == b.isna()).all(), s

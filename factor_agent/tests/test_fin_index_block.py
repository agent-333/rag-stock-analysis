"""지수 블록(fin/index_block.py) 시험. 캐시(fin.extract index)가 있어야 돈다.

실행: 작업 폴더 factor_agent에서  python -m pytest tests/test_fin_index_block.py -q
"""
from __future__ import annotations

import random

import pandas as pd
import pytest

from fin import index_block as ib

pytestmark = pytest.mark.skipif(not (ib.CACHE / "kospi_valuation.parquet").exists(), reason="fin_cache 없음")


@pytest.fixture(scope="module")
def built():
    tab, ev = ib.build()
    return tab, ev, tab.set_index("asof")


def test_event_counts_match_v11(built):
    """v1.1 4.6절의 독립 계산과 같은 분류: 0.3% 초과 77일 = 갱신 49 + 구성 12 + 미분류 16."""
    _, ev, _ = built
    until = ev[ev.index <= "20261130"]
    assert until.kind.value_counts().to_dict() == {"basis_update": 49, "unknown": 16, "composition": 12}


def test_known_composition_days(built):
    """대형 신규 상장 다음 날은 구성 변경으로 분류(이익 하락으로 세지 않음)."""
    _, ev, _ = built
    for d in ("20210809", "20211104", "20220128"):   # 카카오뱅크, 카카오페이, LG에너지솔루션
        assert ev.loc[d, "kind"] == "composition"


@pytest.mark.parametrize("asof,want", [("20220128", 1.490), ("20251230", 0.266), ("20260918", 1.771), ("20261130", 1.790)])
def test_eps_yoy_matches_v11_check_values(built, asof, want):
    """갱신 기준 정렬 전년 대비가 v1.1 4.6절 표의 값과 같다(±0.001)."""
    assert abs(built[2].loc[asof, "eps_yoy"] - want) < 1e-3


def test_update_on_20260918(built):
    """2026-09-18: 지수 +2.7%인데 PER 18.35 → 11.49. 이익 기준 +64%, PER 변수는 주가 부분과 크게 벌어진다."""
    t = built[2].loc["20260918"]
    assert t["eps_basis_d0"] == 1 and t["eps_basis_age"] == 0
    assert abs(t["eps_basis_chg"] - 0.6396) < 1e-3
    assert t["per_rel20"] < -0.3 and abs(t["per_rel20_price"]) < 0.05
    assert abs(t["per_rel20"] - t["per_rel20_price"] - t["per_rel20_eps"]) < 1e-12


def test_session_is_next_trading_day(built):
    """세션 날짜는 자료 기준일의 다음 거래일이고 값은 asof까지의 자료만 쓴다."""
    tab = built[0]
    assert (tab.index > tab["asof"]).all()
    assert list(tab.index[:-1]) == list(tab["asof"].iloc[1:])
    assert tab.index[-1] == "20261201"


def test_truncation_invariance_random_30(built):
    """무작위 30일: 그날까지의 자료만으로 다시 계산한 마지막 행 = 전체 계산의 그날 행."""
    tab, _, by = built
    random.seed(7)
    for a in random.sample(list(tab["asof"])[300:], 30):
        cut, _ = ib.build(until=a)
        x, y = cut.iloc[-1], by.loc[a]
        assert x["asof"] == a
        for c in ib.COLUMNS:
            assert (pd.isna(x[c]) and pd.isna(y[c])) or abs(x[c] - y[c]) < 1e-12, (a, c)


def test_no_basis_update_outside_windows(built):
    """갱신으로 분류된 날은 모두 갱신 창(5·6·9·12월) 안이다."""
    _, ev, _ = built
    months = {int(d[4:6]) for d in ev[ev.kind == "basis_update"].index}
    assert months <= set(ib.PARAMS["update_months"])


def test_ranges(built):
    tab = built[0]
    for c in ("pbr_pctl_250d", "pbr_pctl_all"):
        s = tab[c].dropna()
        assert s.between(0, 1).all()
    assert tab["eps_basis_age"].dropna().ge(0).all()
    assert set(tab["eps_basis_d0"].unique()) <= {0.0, 1.0}

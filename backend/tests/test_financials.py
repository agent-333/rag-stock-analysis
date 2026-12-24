from datetime import date

from app.ingest.financials import add_depreciation, pick


def row(**kw):
    return {"common_cd": "005930", "name": "삼성전자", "bsns_year": "2025", "period": "3Q", "fs_div": "CFS", "sj_div": "IS",
            "account_id": "ifrs-full_Revenue", "currency": "KRW", "thstrm_amount": 30.0, "thstrm_add_amount": 90.0,
            "rcept_no": "1", "first_rcept_dt": "20251114", "is_later_version": False, "corp_code": "00126380"} | kw


def test_pick_separates_quarter_and_total():
    out = pick([row(), row(sj_div="BS", account_id="ifrs-full_Assets", thstrm_amount=500.0, thstrm_add_amount=None),
                row(period="1Q", thstrm_add_amount=None), row(period="FY", thstrm_amount=120.0, thstrm_add_amount=None),
                row(account_id="dart_OtherGains")])
    rev = out[("005930", "2025", "3Q", "revenue")]
    assert (rev["amount"], rev["amount_3m"], rev["available_at"]) == (90.0, 30.0, date(2025, 11, 15))
    assert (out[("005930", "2025", "3Q", "assets")]["amount"], out[("005930", "2025", "3Q", "assets")]["amount_3m"]) == (500.0, None)
    assert out[("005930", "2025", "1Q", "revenue")]["amount"] == 30.0
    assert (out[("005930", "2025", "FY", "revenue")]["amount"], out[("005930", "2025", "FY", "revenue")]["amount_3m"]) == (120.0, None)
    assert len(out) == 4


def test_income_statement_wins_over_comprehensive():
    profit = "ifrs-full_ProfitLoss"
    out = pick([row(sj_div="CIS", account_id=profit, thstrm_amount=1.0), row(account_id=profit, thstrm_amount=2.0)])
    assert out[("005930", "2025", "3Q", "net_income")]["amount_3m"] == 2.0


def test_add_depreciation():
    out = pick([row(sj_div="BS", account_id="ifrs-full_Assets", is_later_version=True)])
    add_depreciation(out, [{"corp_code": "00126380", "bsns_year": "2025", "reprt_code": "11014", "fs_div": "CFS", "rcept_no": "1",
                            "first_rcept_dt": "20251114", "da_final_cum": 7.0},
                           {"corp_code": "없음", "da_final_cum": 7.0}], {"00126380": ("005930", "삼성전자", "KRW")})
    d = out[("005930", "2025", "3Q", "depreciation")]
    assert (d["amount"], d["revised"]) == (7.0, True)

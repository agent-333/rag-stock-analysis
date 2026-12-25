from datetime import date, timedelta

from app.report.check import check_report
from app.report.evidence import add_evidence, code_draft
from app.report.sectors import MARKET, SECTORS, _key, count_mentions, fact_sentence, rank
from tests.test_evidence import RECORD, TABLE, _body

BASE = date(2026, 9, 4)
ROWS = [{"name": "보험", "index": "보험", "date": "2026-11-27", "change_pct": -3.46, "excess_pct": -5.1, "mentions": 4, "score": 35},
        {"name": "증권", "index": "증권", "date": "2026-11-27", "change_pct": 1.2, "excess_pct": 0.3, "mentions": 1, "score": 20}]


def _prices(last_move: float, end: date = BASE) -> list[tuple[date, float]]:
    """날마다 ±1% 움직이다가 마지막 날 last_move% 움직인 지수 (최신순)."""
    out, v = [], 100.0
    for i in range(40, 0, -1):
        out.append((end - timedelta(days=i), v := v * (1.01 if i % 2 else 0.99)))
    return [(end, v * (1 + last_move / 100)), *reversed(out)]


def test_많이_움직이고_많이_말한_업종_3개():
    market = [(d, 100.0) for d, _ in _prices(0)]
    vals = {MARKET: market, **{_key(i): _prices(0.1) for i, _ in SECTORS.values()}}
    vals[_key("보험")] = _prices(-5)                                   # 크게 움직임
    vals[_key("건설")] = _prices(2)                                    # 조금 움직임
    vals[_key("증권")] = _prices(9, BASE - timedelta(days=1))          # 어제 지수가 없음
    talk = {name: 0 for name in SECTORS} | {"제약·바이오": 10, "증권": 10}
    got = rank(vals, talk, BASE)
    assert [r["name"] for r in got] == ["제약·바이오", "보험", "건설"] and got[1]["change_pct"] == -5.0
    assert rank({}, talk, BASE) == []  # 업종 지수가 없는 날은 빈 목록


def test_언급_한_건으로는_만점이_아님():
    vals = {MARKET: [(d, 100.0) for d, _ in _prices(0)], _key("보험"): _prices(0)}
    one, five = ({n: 0 for n in SECTORS} | {"보험": k} for k in (1, 5))
    assert (rank(vals, one, BASE)[0]["score"], rank(vals, five, BASE)[0]["score"]) == (10, 50)


def test_글_하나는_한_번만_셈():
    n = count_mentions(["반도체 HBM 삼성전자 강세", "보험주 급락, 반도체는 상승"])
    assert (n["전기전자(반도체·2차전지)"], n["보험"], n["건설"]) == (2, 1, 0)


def test_업종_첫_문장():
    assert fact_sentence(ROWS[0]) == "어제 보험 업종 지수는 3.46% 내렸고, 등락률이 코스피보다 5.10%p 낮았다."
    assert fact_sentence({"name": "건설", "change_pct": 0, "excess_pct": 0}) == "어제 건설 업종 지수는 그대로였고, 등락률이 코스피와 같았다."
    assert fact_sentence(ROWS[0], "지난 거래일").startswith("지난 거래일 보험 업종 지수는")


def test_고른_순서대로_쓰고_출처_없는_AI_글은_버림():
    ai = [{"name": "증권", "view": "증권은 좋아 보인다.", "sources": []},
          {"name": "보험", "view": "가나증권은 HBM 매출이 35% 늘었다고 봤다.", "sources": ["a"]}]
    out = add_evidence(_body(sector_rank=ROWS, sectors=ai), {"a": "HBM 매출 35% 증가"}, RECORD)
    first, second = out["evidence"]["sections"]["sectors"]
    assert (first["name"], len(first["sentences"]), second["name"], len(second["sentences"])) == ("보험", 2, "증권", 1)
    assert all(s["evidence"] for s in first["sentences"] + second["sentences"]) and out["check"]["passed"]
    assert [r["where"] for r in out["evidence"]["replaced"]] == ["섹터 '증권'"]


def test_고른_업종이_없는_예전_리포트는_그대로():
    ai = [{"name": "반도체", "view": "가나증권은 HBM 매출이 35% 늘었다고 봤다.", "sources": ["a"]}]
    out = add_evidence(_body(sectors=ai), {"a": "HBM 매출 35% 증가"}, RECORD)
    assert [(s["name"], len(s["sentences"])) for s in out["evidence"]["sections"]["sectors"]] == [("반도체", 1)]


def test_목록에_없는_업종은_검사에서_걸림():
    def errors(name: str, snap: dict) -> list[str]:
        draft = {**code_draft(TABLE), "sectors": [{"name": name, "view": "좋다.", "sources": ["a"]}]}
        return [e for e in check_report(draft, snap, {"a": "x"}) if "오늘 볼 업종" in e]
    assert errors("반도체", {**TABLE, "sector_rank": ROWS}) and not errors("보험", {**TABLE, "sector_rank": ROWS})
    assert not errors("반도체", TABLE)

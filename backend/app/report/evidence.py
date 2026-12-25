"""리포트 글에 근거 번호를 붙이고, 근거 없는 문장은 코드 문장으로 바꿉니다 (AI 안 씀).

STEP 3 설계 제안(12/18)의 코드 부분: 근거 원장(E01, E02…) → 그날 틀 고르기 → 문장마다 근거 → 점검 6개 → 대체 문장.
AI가 쓴 글이든 코드가 쓴 글이든 같은 길을 지나므로, AI가 막힌 날에도 리포트는 나옵니다.
"""
import re
from datetime import date

from app.rag.text import nouns
from app.report.check import (JO_EOK_RE, NUM_RE, PLAIN_RE, _jo_eok, _matches, _near, allowed_numbers, banned_phrases,
                              doc_numbers, missing_dates, range_label_re, sentences, unknown_numbers)
from app.report.sectors import fact_sentence

HIGH_VOL_PCT = 70      # 고변동성 국면 확률이 이 이상이면 '흔들림 먼저' 틀
DIRECTION_EDGE = 3     # 방향 적중률이 '항상 상승'보다 이만큼(%p) 넘게 높아야 방향을 말할 만함
ALIASES = {  # 표 이름 → 글에서 부르는 말
    "KOSPI": ("KOSPI", "코스피"), "KOSDAQ": ("KOSDAQ", "코스닥"), "원/달러": ("원/달러", "환율", "원화"),
    "국고채 3년": ("국고채",), "S&P500": ("S&P",), "NASDAQ": ("NASDAQ", "나스닥"),
    "필라델피아 반도체": ("필라델피아", "반도체"), "MSCI 한국 ETF(EWY)": ("EWY", "한국 ETF"), "VIX": ("VIX",),
    "미 국채 10년": ("국채 10년", "국채금리", "미국 금리", "미 국채"), "달러 인덱스": ("달러 인덱스", "달러인덱스"),
    "WTI": ("WTI", "유가"), "기준금리": ("기준금리",),
}


# ---------- 1) 근거 원장 ----------
def build_ledger(body: dict, record: dict | None = None) -> list[dict]:
    """리포트에 쓸 수 있는 사실에 번호를 붙입니다. nums = 그 사실에 들어 있는 숫자 (문장과 맞춰 보는 용도)."""
    rows: list[dict] = []

    def add(name: str, text: str, day: str, src: str, nums: list[float], words: tuple[str, ...], **more) -> None:
        rows.append({"id": f"E{len(rows) + 1:02d}", "name": name, "text": text, "date": str(day), "src": src,
                     "nums": nums, "words": list(words), **more})

    for key, src in (("korea", "한국 시장 값"), ("overnight", "미국·글로벌 시장 값")):
        for r in body[key]:
            rate = r["name"].startswith(("국고채", "미 국채"))
            change = f"{r['change']:+.2f}%p" if rate else f"{r['change']:+,.2f}, {r['change_pct']:+.2f}%"
            add(r["name"], f"{r['close']:,.2f} ({change})", r["date"], src,
                allowed_numbers({key: [r]}), ALIASES.get(r["name"], (r["name"],)))
    for r in body.get("sector_rank", []):  # 낱말로는 붙이지 않음 ('증권'이 증권사 이름에 걸리므로)
        add(f"업종 {r['name']}", f"{r['change_pct']:+.2f}% (코스피 대비 {r['excess_pct']:+.2f}%p)", r["date"], "업종 지수",
            allowed_numbers({"sector_rank": [r]}), ())
    for f in body["flows"]:
        add(f"{f['market']} {f['who']} 순매수", f"하루 {f['net_eok']:+,}억 원, 5일 합 {f['net_5d_eok']:+,}억 원", f["date"],
            "투자자별 순매수", allowed_numbers({"flows": [f]}), (f["who"],), market=f["market"])
    for m in body["macro"]:
        add(m["name"], f"{m['value']}{m['unit']}", m["date"], "한국 경제지표", allowed_numbers({"macro": [m]}),
            ALIASES.get(m["name"], ("물가",)))
    for kind, n in ((body.get("filings") or {}).get("counts") or {}).items():
        add(f"{kind} 공시", f"{n}건", body["base_date"], "공시(DART)", [n], (kind,))
    p = body["prediction"]
    for h in p.get("horizons", []):
        ranges = "".join(f", {label} 구간 {h[k][0]:,.0f}~{h[k][1]:,.0f}" for k, label in (("range80", "80%"), ("range90", "90%")) if h[k])
        add(f"{p['index']} 예측 D+{h['h']}", f"가운데 값 {h['q50']:,.0f}{ranges}", p["base_date"], "예측 모델",
            allowed_numbers({"prediction": {"horizons": [h]}}), ("모델", "예측", "중앙값") if h["h"] == 1 else ())
    for key, name, text, words in (("daily_move_pct", "하루 예상 움직임", "±{}%", ("하루 예상", "변동성", "등락")),
                                   ("p_high_pct", "고변동성 국면 확률", "{}%", ("고변동성", "변동성"))):
        if p.get(key) is not None:
            add(name, text.format(p[key]), p["base_date"], "예측 모델", [p[key]], words)
    if record:
        add("하루 예측의 지난 성적", f"{record['n']}번 중 90% 구간 안 {record['in90_pct']}%, 방향 {record['hit_pct']}%", p["base_date"],
            "예측 모델", [], ("지난 성적",))
    for s in body["sources"]:
        add(f"{s['broker']} 「{s['title']}」", "", s["published_at"], "뉴스" if s["doc_id"].startswith("news") else "증권사 리포트",
            [], (), doc_id=s["doc_id"])
    return rows


# ---------- 2) 그날 틀 고르기 ----------
def choose_frame(prediction: dict, record: dict | None) -> dict:
    """리포트 순서를 규칙으로 고릅니다. 같은 입력이면 항상 같은 틀이 나옵니다."""
    p_high = prediction.get("p_high_pct")
    weak = not record or record["hit_pct"] <= record["up_pct"] + DIRECTION_EDGE
    if p_high is not None and p_high >= HIGH_VOL_PCT:
        return {"id": "volatility_first", "name": "흔들림 먼저", "weak_direction": weak,
                "why": f"크게 흔들리는 시기일 확률이 {p_high}%로 {HIGH_VOL_PCT}% 이상이라 예측 범위를 맨 앞에 둡니다.",
                "order": ["forecast", "overnight", "yesterday", "factors", "sectors", "risks"]}
    why = "예측 모델의 변동성 값이 없어" if p_high is None else f"크게 흔들리는 시기일 확률이 {p_high}%로 {HIGH_VOL_PCT}%보다 낮아"
    return {"id": "flow_first", "name": "자금 흐름 먼저", "weak_direction": weak, "why": f"{why} 어제 자금 흐름과 요인을 앞에 둡니다.",
            "order": ["yesterday", "factors", "overnight", "forecast", "sectors", "risks"]}


# ---------- 3) 문장마다 근거 ----------
LINK_RE = re.compile(r"이 때문에|이에 따라|이에 |이는 |따라서|그래서|그 결과")


def _mentions(row: dict, text: str) -> bool:
    """문장이 이 사실을 말하고 있는지 (이름으로)."""
    if row["src"] == "투자자별 순매수":
        others = [w for w in ("외국인", "기관", "개인") if w in text]
        market_ok = ALIASES[row["market"]][0] in text or ALIASES[row["market"]][1] in text or row["market"] == "KOSPI" and \
            not any(w in text for w in ALIASES["KOSDAQ"])
        return market_ok and bool(re.search("순매|매도|매수|수급", text)) and (not others or row["words"][0] in others)
    if row["name"] == "필라델피아 반도체" and "필라델피아" not in text:  # 한국 반도체 업종 이야기와 구별
        return "반도체" in text and bool(re.search("간밤|미국", text))
    if row["src"] == "한국 경제지표" and "미국" in text:  # 미국 물가·금리 이야기에 한국 지표를 붙이지 않음
        return False
    return any(w in text for w in row["words"])


def cite(text: str, ledger: list[dict], sources: list[str], docs: dict[str, str], skip: re.Pattern) -> list[str]:
    """문장의 근거 번호: 숫자가 같은 사실 → 이름이 나온 증권사 → 어제·간밤 표 → 그 항목의 출처 문서 순서로 찾습니다."""
    plain = skip.sub(" ", text)
    facts = [r for r in ledger if "doc_id" not in r]
    doc_rows = [r for r in ledger if r.get("doc_id") in sources]
    doc_rows = [r for r in doc_rows if r["name"].split(" 「")[0] in text] or doc_rows  # 증권사 이름을 댔으면 그곳 문서만
    found: list[str] = []
    rest = JO_EOK_RE.sub(" ", plain)
    checks = [(lambda a, v=_jo_eok(j, e): _near(a, v, 0), True) for j, e in JO_EOK_RE.findall(plain)]
    checks += [(lambda a, r=raw, x=approx: _matches(a, r, x), not approx and len(re.sub(r"\D", "", raw)) >= 3)
               for raw, approx in [(r, x) for r, _, x in NUM_RE.findall(rest)] + PLAIN_RE.findall(rest)]
    for same, exact in checks:
        hits = [r for r in facts if any(same(n) for n in r["nums"])]
        named = [r for r in hits if _mentions(r, text)]
        in_docs = [] if named else [r for r in doc_rows if any(same(n) for n in doc_numbers(docs.get(r["doc_id"], "")))]
        # 이름도 문서도 없으면 세 자리 이상 정확한 값이 한 곳에만 있을 때만 ('8%대'에 우연히 맞는 번호를 붙이지 않게)
        found += [r["id"] for r in named or in_docs or (hits if exact and len(hits) == 1 else [])]
    said = {round(n, 2) for n in doc_numbers(plain)}  # 단위 없는 값('VIX 14.53')은 이름과 값이 함께 맞을 때만
    found += [r["id"] for r in facts if _mentions(r, text) and said & {round(n, 2) for n in r["nums"]}]
    found += [r["id"] for r in doc_rows if r["name"].split(" 「")[0] in text]
    if re.search("간밤|지난 미국", text):
        found += [r["id"] for r in facts if r["src"] == "미국·글로벌 시장 값" and _mentions(r, text)]
    if not found and (not doc_rows or re.search("어제|간밤|지난 거래일|지난 미국|5일", text)):
        hits = [r for r in facts if _mentions(r, text)]
        flows = any(r["src"] == "투자자별 순매수" for r in hits)  # 수급 이야기면 지수 종가는 뺌
        found = [r["id"] for r in hits if not (flows and r["name"] in ("KOSPI", "KOSDAQ"))]
    return sorted(set(found or [r["id"] for r in doc_rows]))


# ---------- 4) 코드가 쓰는 대체 문장 ----------
def code_draft(body: dict) -> dict:
    """표와 예측 값만으로 쓴 초안. AI 문장이 점검에 걸렸거나 AI를 못 쓰는 날에 씁니다."""
    val = {r["name"]: r for r in body["korea"] + body["overnight"]}
    flow = {f["who"]: f for f in body["flows"] if f["market"] == "KOSPI"}
    p = body["prediction"]
    h1 = next((h for h in p.get("horizons", []) if h["h"] == 1), None)
    move = lambda n, verb=("올랐다", "내렸다", "그대로였다"): (  # '1.64% 올랐다'
        verb[2] if val[n]["change_pct"] == 0 else f"{abs(val[n]['change_pct']):.2f}% {verb[0] if val[n]['change_pct'] > 0 else verb[1]}")
    net = lambda v: f"{abs(v):,}억원 {'순매수' if v >= 0 else '순매도'}"
    yesterday = [f"어제 {n} 종가는 {val[n]['close']:,.2f}로 {move(n)}." for n in ("KOSPI", "KOSDAQ") if n in val]
    if flow:
        yesterday.append("KOSPI 하루 수급은 " + ", ".join(f"{w} {net(f['net_eok'])}" for w, f in flow.items()) + "였다.")
    if "원/달러" in val:
        yesterday.append(f"원/달러 환율은 {val['원/달러']['close']:,.1f}원으로 {move('원/달러')}.")
    us = [f"간밤 {n} 값은 {val[n]['close']:,.2f}로 {move(n)}." for n in ("S&P500", "NASDAQ", "필라델피아 반도체", "VIX") if n in val]
    factors = []
    if f := flow.get("외국인"):
        same = (f["net_eok"] >= 0) == (f["net_5d_eok"] >= 0)
        factors.append({"title": "외국인 자금 흐름", "sources": [], "explanation":
                        f"외국인은 KOSPI에서 하루 {net(f['net_eok'])}, 5일 합계 {net(f['net_5d_eok'])}를 기록했다. "
                        f"KOSPI 외국인 수급의 하루 방향과 5일 방향이 {'같아 흐름이 이어지는지' if same else '달라 흐름이 바뀌는지'} 볼 만하다."})
    if (n := "필라델피아 반도체") in val:
        factors.append({"title": "간밤 미국 반도체", "sources": [], "explanation":
                        f"간밤 필라델피아 반도체 지수가 {move(n)}는 점은 한국 반도체 대형주에 영향을 줄 수 있다."})
    if p.get("daily_move_pct"):
        factors.append({"title": "하루 흔들림의 크기", "sources": [], "explanation":
                        f"모델이 본 하루 예상 움직임은 ±{p['daily_move_pct']}%다."})
    line = (f"모델은 오늘 {p['index']}가 {h1['range90'][0]:,.0f}~{h1['range90'][1]:,.0f} 범위(중앙값 {h1['q50']:,.0f})에서 움직일 수 있다고 본다."
            if h1 and h1["range90"] else yesterday[0] if yesterday else "오늘 쓸 시장 자료가 부족하다.")
    return {"one_line": line, "yesterday": {"text": " ".join(yesterday), "sources": []},
            "us_impact": {"text": " ".join(us) or "반영할 간밤 미국 장 자료가 없다.", "sources": []},
            "factors": factors, "sectors": [],
            "risks": ["예측 모델은 어제 장 마감 기준이라 간밤 미국 장 변화가 빠져 있다."]}


def forecast_sentences(p: dict, record: dict | None, frame: dict) -> list[str]:
    """예측 칸 문장: 모델 값 + 구간 폭(%) + 지난 성적 (숫자는 모두 코드가 넣음)."""
    out = sentences(p["summary"])
    h1 = next((h for h in p.get("horizons", []) if h["h"] == 1 and h["range90"]), None)
    if h1 and p.get("base_close"):
        width = h1["range90"][1] - h1["range90"][0]
        out.insert(2, f"90% 구간의 폭은 {width:,.0f}포인트로 어제 종가의 {width / p['base_close'] * 100:.1f}%입니다.")
    if record:
        temp = "임시 예측 파일 기준으로 " if "임시" in p["model"] else ""
        out.append(f"{temp}지난 {record['n']}번의 하루 예측에서 실제 종가가 90% 구간 안에 든 비율은 {record['in90_pct']}%, "
                   f"방향을 맞힌 비율은 {record['hit_pct']}%입니다 (늘 '오른다'고 했을 때 {record['up_pct']}%).")
        if frame["weak_direction"]:
            out.append("방향 성적이 뚜렷이 좋지 않으므로 방향보다 범위를 봐 주세요.")
    return out


# ---------- 5) 점검하고 고치기 ----------
def add_evidence(body: dict, docs: dict[str, str], record: dict | None = None) -> dict:
    """리포트 JSON에 evidence 칸을 더하고, 점검에 걸린 문장을 빼거나 코드 문장으로 바꾼 새 JSON을 돌려줍니다.

    docs = {doc_id: 본문}. 글 칸(one_line, yesterday …)의 모양은 그대로라 화면·평가 코드가 그대로 씁니다.
    """
    ledger, frame = build_ledger(body, record), choose_frame(body["prediction"], record)
    skip, base = range_label_re(body), date.fromisoformat(body["base_date"])
    allowed, spare, replaced = allowed_numbers(body), code_draft(body), []
    dates = {s["doc_id"]: date.fromisoformat(s["published_at"]) for s in body["sources"]}

    def judge(where: str, text: str, sources: list[str], extra: list[dict] = ()) -> list[dict]:
        """문장마다 근거를 붙이고, 걸린 문장은 replaced 에 이유와 함께 적고 뺍니다."""
        ok_nums, keep = allowed + [n for s in sources for n in doc_numbers(docs.get(s, ""))], []
        for s in sentences(text):
            ids = sorted({*cite(s, ledger, sources, docs, skip), *_borrow(s, extra)})
            if not ids and keep and LINK_RE.match(s):  # '이 때문에 …'는 바로 앞 문장을 이어받음
                ids = keep[-1]["evidence"]
            why = ([f"근거 없는 숫자 {n}" for n in unknown_numbers(skip.sub(" ", s), ok_nums)]
                   + [f"금지 표현 '{w}'" for w in banned_phrases(s)] + ([] if ids else ["근거를 찾지 못함"]))
            if why:
                replaced.append({"where": where, "text": s, "why": ", ".join(why)})
            else:
                keep.append({"text": s, "evidence": ids})
        return keep

    def note(key: str, label: str) -> list[dict]:
        n = body[key]
        if late := missing_dates(n["text"], n["sources"], dates, base):
            replaced.append({"where": label, "text": n["text"], "why": f"{late[0]} 문서의 날짜를 밝히지 않음"})
            return judge(label, spare[key]["text"], [])
        return judge(label, n["text"], n["sources"]) or judge(label, spare[key]["text"], [])

    def items(key: str, label: str, name: str, text: str) -> list[dict]:
        rows = [{name: i[name], "sources": i["sources"], "sentences": judge(f"{label} '{i[name]}'", i[text], i["sources"])}
                for i in body[key] if not judge_title(f"{label} 제목", i[name], i["sources"])]
        return [r for r in rows if r["sentences"]]

    def judge_title(where: str, title: str, sources: list[str]) -> list[str]:
        ok = allowed + [n for s in sources for n in doc_numbers(docs.get(s, ""))]
        why = unknown_numbers(skip.sub(" ", title), ok) + banned_phrases(title)
        if why:
            replaced.append({"where": where, "text": title, "why": ", ".join(why)})
        return why

    def sectors() -> list[dict]:
        """코드가 고른 업종 순서대로: 등락 문장(코드) + 출처가 있는 이유(AI). 고른 업종이 없는 예전 리포트는 AI가 쓴 그대로."""
        written = items("sectors", "섹터", "name", "view")
        if not body.get("sector_rank"):
            return written
        ids = {r["name"]: r["id"] for r in ledger if r["src"] == "업종 지수"}
        why = {i["name"]: i for i in written if i["sources"]}
        told = {r["where"] for r in replaced}  # 문장 검사에서 이미 적은 것은 두 번 적지 않음
        replaced.extend({"where": w, "text": i["view"], "why": "고른 업종이 아니거나 출처가 없음"} for i in body["sectors"]
                        if (w := f"섹터 '{i['name']}'") not in told and (not i["sources"] or f"업종 {i['name']}" not in ids))
        rested = (date.fromisoformat(str(body["as_of"])) - date.fromisoformat(body["base_date"])).days > 1
        day = "지난 거래일" if rested else "어제"
        return [{"name": r["name"], "sources": why.get(r["name"], {}).get("sources", []),
                 "sentences": [{"text": fact_sentence(r, day), "evidence": [ids[f"업종 {r['name']}"]]}, *why.get(r["name"], {}).get("sentences", [])]}
                for r in body["sector_rank"]]

    sec = {"one_line": judge("한 줄 요약", body["one_line"], []) or judge("한 줄 요약", spare["one_line"], []),
           "yesterday": note("yesterday", "어제 장 해설"), "us_impact": note("us_impact", "간밤 미국 영향"),
           "factors": items("factors", "요인", "title", "explanation"), "sectors": sectors()}
    if not sec["factors"]:
        sec["factors"] = [{"title": f["title"], "sources": [], "sentences": judge("요인", f["explanation"], [])} for f in spare["factors"]]
    above = [s for k in ("yesterday", "us_impact") for s in sec[k]] + [s for k in ("factors", "sectors") for i in sec[k] for s in i["sentences"]]
    risks = lambda rs: [x for r in rs if (x := judge("조심할 점", r, [], above))]
    sec["risks"] = risks(body["risks"]) or risks(spare["risks"])
    model = [r for r in ledger if r["src"] == "예측 모델"] or [r for r in ledger if r["name"] == "KOSPI"]
    score = [r["id"] for r in model if r["name"] == "하루 예측의 지난 성적"]
    sec["forecast"] = [{"text": s, "evidence": score if score and re.search("지난|성적", s) else
                        cite(s, model, [], {}, skip) or [r["id"] for r in model[:1]]}
                       for s in forecast_sentences(body["prediction"], record, frame)]

    join = lambda ss: " ".join(s["text"] for s in ss)
    new = {**body, "one_line": join(sec["one_line"]),
           **{k: {"text": join(sec[k]), "sources": body[k]["sources"]} for k in ("yesterday", "us_impact")},
           "factors": [{"title": f["title"], "explanation": join(f["sentences"]), "sources": f["sources"]} for f in sec["factors"]],
           "sectors": [{"name": s["name"], "view": join(s["sentences"]), "sources": s["sources"]} for s in sec["sectors"]],
           "risks": [join(r) for r in sec["risks"]]}
    left = [(s["text"], i["sources"]) for k in ("factors", "sectors") for i in sec[k] for s in i["sentences"]]
    left += [(s["text"], body[k]["sources"]) for k in ("yesterday", "us_impact") for s in sec[k]]
    left += [(s["text"], []) for ss in (sec["one_line"], *sec["risks"]) for s in ss]
    bad_nums = [n for t, srcs in left for n in
                unknown_numbers(skip.sub(" ", t), allowed + [x for s in srcs for x in doc_numbers(docs.get(s, ""))])]
    checks = final_checks(sec, ledger, body, record, bad_nums)
    new["check"] = {**body["check"], "passed": all(c["ok"] for c in checks)}
    new["evidence"] = {"ledger": [{k: v for k, v in r.items() if k not in ("nums", "words", "market")} for r in ledger],
                       "frame": frame, "record": record, "sections": sec, "checks": checks, "replaced": replaced}
    return new


def _borrow(text: str, above: list[dict]) -> list[str]:
    """'조심할 점'처럼 출처 칸이 없는 글: 위에서 이미 근거와 함께 쓴 문장 중 낱말이 2개 이상 겹치는 가장 가까운 것의 근거."""
    words = nouns(text)
    best = max(above, key=lambda s: len(words & nouns(s["text"])), default=None)
    return best["evidence"] if best and len(words & nouns(best["text"])) >= 2 else []


def all_sentences(sec: dict) -> list[dict]:
    """모든 칸의 문장을 한 줄로 폅니다."""
    return ([s for k in ("one_line", "forecast", "yesterday", "us_impact") for s in sec[k]]
            + [s for k in ("factors", "sectors") for i in sec[k] for s in i["sentences"]] + [s for r in sec["risks"] for s in r])


def final_checks(sec: dict, ledger: list[dict], body: dict, record: dict | None, bad_nums: list[str]) -> list[dict]:
    """고친 뒤의 글을 6가지로 다시 점검합니다."""
    ss, ids = all_sentences(sec), {r["id"] for r in ledger}
    cited = sum(bool(s["evidence"]) for s in ss)
    late = [r for r in ledger if "doc_id" in r and r["date"] > (body["as_of"] if r["src"] == "뉴스" else body["base_date"])]
    missing = [label for k, label in (("one_line", "한 줄 요약"), ("yesterday", "어제 장"), ("us_impact", "간밤 미국"),
                                      ("forecast", "예측"), ("factors", "요인"), ("risks", "조심할 점")) if not sec[k]]
    if body["prediction"].get("horizons") and not record:
        missing.append("모델의 지난 성적")
    ghosts = [i for s in ss for i in s["evidence"] if i not in ids]
    banned = [w for s in ss for w in banned_phrases(s["text"])]
    row = lambda name, ok, detail: {"name": name, "ok": bool(ok), "detail": detail}
    return [row("문장마다 근거", cited == len(ss), f"{len(ss)}문장 중 {cited}문장"),
            row("표·문서에 없는 숫자", not bad_nums, f"{len(bad_nums)}개"),
            row("없는 근거 번호", not ghosts, f"{len(ghosts)}개"),
            row("마감선 뒤에 나온 문서", not late, f"{len(late)}개"),
            row("단정·매매 권유 표현", not banned, f"{len(banned)}개"),
            row("꼭 있어야 할 칸", not missing, "빠진 것: " + ", ".join(missing) if missing else "모두 있음")]

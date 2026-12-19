"""장 시작 전 아침 전망 리포트 생성 흐름 (LangGraph).

스냅샷 → 예측 → 검색어 만들기 → 문서 검색 → 초안 작성 → 검수 ─통과─▶ 마무리
                                              ▲               │
                                              └── 실패(최대 2회) ┘

리포트 날짜 T 아침 8시 기준: 어제(T 직전 거래일 D) 한국 장 + 간밤 미국 장 + 예측 모델 → 오늘 전망.
시험: cd backend && .venv/bin/python -m app.report.graph 2026-11-30
"""
import json
import re
import sys
from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from typing import TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import ANTHROPIC_API_KEY, require
from app.ingest.documents import CATEGORIES
from app.rag.search import hybrid_search, news_search
from app.report.predict import predict
from app.report.snapshot import build_snapshot

MODEL = "claude-opus-5-5"
MAX_RETRIES = 2
MAX_DOCS = 10
MAX_NEWS = 8
KST = timezone(timedelta(hours=9))
HALF_LIFE_DAYS = 7  # 리포트가 7일 묵을 때마다 검색 점수를 절반으로 (최근 리포트 우선)


# ---------- LLM 출력 모양 ----------
class Queries(BaseModel):
    queries: list[str] = Field(description="리포트 검색어 3~5개. 각 2~6단어, 한국어 명사 위주")


class Note(BaseModel):
    text: str
    sources: list[str] = Field(description="근거로 쓴 doc_id (참고 문서에 있는 것만, 없으면 빈 목록)")


class Factor(BaseModel):
    title: str = Field(description="오늘 장에서 볼 요인 한 줄 제목")
    explanation: str = Field(description="2~3문장 설명")
    sources: list[str] = Field(description="근거로 쓴 doc_id 목록 (참고 문서에 있는 것만)")


class Sector(BaseModel):
    name: str
    view: str = Field(description="1~2문장 전망")
    sources: list[str]


class Draft(BaseModel):
    one_line: str = Field(description="오늘 장 전망 한 줄 요약. 숫자는 표·모델 예측 값만")
    yesterday: Note = Field(description="어제 한국 장 해설 3~4문장: 표 숫자로 무슨 일이 있었나. 어제보다 앞선 문서는 날짜를 밝힌 배경으로만")
    us_impact: Note = Field(description="간밤 미국·글로벌 장이 오늘 한국 장에 줄 수 있는 영향 2~3문장")
    factors: list[Factor] = Field(description="오늘 볼 요인 3~4개")
    sectors: list[Sector] = Field(description="섹터 전망 2~4개")
    risks: list[str] = Field(description="리스크 2~3개")


class State(TypedDict, total=False):
    report_date: date
    snapshot: dict
    prediction: dict
    queries: list[str]
    docs: list[dict]
    draft: dict
    errors: list[str]
    attempts: int
    report: dict


# ---------- LLM 호출 ----------
@lru_cache
def _client() -> anthropic.Anthropic:
    require("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)
    return anthropic.Anthropic()


def _system(report_date: str, base_date: str) -> str:
    return f"""너는 한국 증시 '장 시작 전 아침 전망 리포트'를 쓰는 애널리스트다.
지금은 {report_date} 아침 8시, 한국 장이 열리기 전이다. 어제({base_date}) 한국 장 마감과 간밤 미국 장 마감까지만 알고, 그 뒤 일은 모른다.
규칙:
1. 숫자(지수, 등락률, 순매수 금액, 금리·물가, 공시 건수, 예측 범위)는 [어제 한국 장]·[간밤 미국·글로벌]·[모델 예측]에 있는 값만 쓴다. 새로 계산하거나 지어내지 않는다.
   지수와 금액은 5,221.17·1,234억원처럼 천 단위 쉼표를 넣고, 순매도는 '-' 대신 '순매도'라는 말로 쓴다.
   flows 의 market 은 KOSPI·KOSDAQ 중 어느 시장 수급인지 뜻한다.
2. 해석과 근거는 [참고 문서]에서만 가져오고, 쓴 문서의 doc_id를 sources에 넣는다. 목록에 없는 doc_id는 쓰지 않는다.
3. {report_date} 아침 이후의 일(오늘 장 결과 등)은 모른다. 학습으로 알고 있는 그 이후 정보는 쓰지 않는다.
4. 문서 문장을 그대로 옮기지 말고 요약해서 쓴다.
5. 한국어, 짧고 쉬운 문장.
6. 해설·요인·섹터 속 숫자는 위 표·예측이나 그 항목 sources 문서에 있는 것만 쓴다.
7. '무조건', '반드시', '확실히' 같은 단정 대신 '~할 수 있다', '~라는 시각이 있다'처럼 가능성으로 쓴다.
8. 어제 장 해설(yesterday)은 [어제 한국 장] 숫자로 '무슨 일이 있었나'(지수·수급·환율·금리 변화)를 쓴다.
   참고 문서의 date가 어제({base_date})보다 앞서면 어제 움직임의 원인이 아니라 배경이다.
   '지난 ○월 ○일 리포트에 따르면'처럼 날짜를 밝히고 원인으로 단정하지 않는다.
   어제 날짜 문서로 원인을 뒷받침할 수 없으면 원인을 지어내지 말고 숫자로 확인되는 사실까지만 쓴다.
   '문서가 없어서'처럼 리포트를 쓰는 과정 이야기는 쓰지 않는다.
   kind="뉴스" 문서는 어제 장이 열린 뒤부터 오늘 아침 8시까지 나온 기사다. 어제 움직임과 간밤 일의 직접 원인은 여기서 먼저 찾되,
   제목과 요약만 있으므로 거기 적힌 내용까지만 쓴다.
9. 간밤 미국 영향(us_impact)은 [간밤 미국·글로벌] 숫자(특히 반도체, 나스닥, MSCI 한국 ETF, VIX, 달러)로 오늘 한국 장에 줄 수 있는 영향을 쓴다.
   간밤 표가 비어 있으면 '반영할 간밤 미국 장 자료가 없다'고만 쓰고, 휴장이라고 단정하거나 숫자를 지어내지 않는다.
10. 오늘 전망은 [모델 예측]의 범위를 중심으로 쓴다. 이 모델은 방향을 맞히는 힘이 약하므로 '오른다/내린다'로 단정하지 말고
    '어느 범위에서 움직일 수 있다'로 쓴다. 모델은 어제 장 마감 기준이라 간밤 미국 장이 빠져 있으니 미국 영향과 함께 보라고 쓴다.
    모델 예측이 기준선(baseline)이면 범위를 지어내지 않는다."""


def _ask(schema: type[BaseModel], prompt: str, effort: str, system: str) -> BaseModel:
    """Claude에 묻고 정해진 모양(schema)으로 받습니다. 웹 검색 도구는 주지 않습니다."""
    resp = _client().beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": prompt}],
        output_format=schema,
        output_config={"effort": effort},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # 안전 필터에 걸리면 서버가 다른 모델로 다시 시도
    )
    if resp.stop_reason in ("refusal", "max_tokens"):
        raise RuntimeError(f"Claude 응답이 끝까지 오지 않았습니다 (stop_reason={resp.stop_reason})")
    return resp.parsed_output


# ---------- 코드로 하는 검수 ----------
NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(%p|%|조|억|원|pt|bp|건)(선|대(?!비))?")  # 끝의 선·대 = 어림 ('1,400원대')
JO_EOK_RE = re.compile(r"(?<![\d.,])(\d[\d,]*)\s*조\s*(\d[\d,]*)\s*억")  # '2조 2,935억' = 22,935억
# 단위 없이 쉼표로 묶인 큰 수 (지수 '5,180', 구간 '4,976~5,420'). 끝에 '선'·'대'가 붙으면 어림한 수준 ('5,200선', '5,000대')
PLAIN_RE = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?)(?!\d|[.,]\d|\s*(?:%p|%|조|억|원|pt|bp|건))(?:\s*(선|대(?!비)))?")


def _jo_eok(jo: str, eok: str) -> float:
    return int(jo.replace(",", "")) * 10000 + int(eok.replace(",", ""))


def _near(a: float, x: float, dec: int) -> bool:
    """a 를 소수 dec 자리로 반올림하면 x 가 되는지 (1.25 → 1.2·1.3 둘 다 인정, 부동소수 오차 허용)."""
    return abs(a - x) <= 0.5 * 10 ** -dec + 1e-9


def range_label_re(snapshot: dict) -> re.Pattern:
    """'80% 구간'·'90% 신뢰구간'·'80%와 90% 범위'처럼 모델 예측에 실제로 있는 구간의 이름 (숫자 검사에서 빼려고)."""
    hs = (snapshot.get("prediction") or {}).get("horizons", [])
    levels = "|".join(str(lvl) for lvl, k in ((80, "range80"), (90, "range90")) if any(h[k] for h in hs))
    more = r"(?:\s*(?:·|와|과|및|/)\s*(?:80|90)%)*"  # 이어 쓴 구간 이름 ('80%·90% 구간'). 쉼표는 목록과 헷갈려 뺌
    return re.compile(rf"(?<![\d.])(?:{levels or '(?!)'})%(?={more}\s*(?:신뢰|예측)?\s*(?:구간|범위))")


def allowed_numbers(snapshot: dict) -> list[float]:
    """글에 써도 되는 숫자: 어제 한국·간밤 미국 표, 수급, 금리·물가, 공시 건수, 모델 예측 (단위 바꾼 값 포함)."""
    nums: list[float] = []
    for r in snapshot.get("korea", []) + snapshot.get("overnight", []):
        nums += [abs(r["close"]), abs(r["change"]), abs(r["change_pct"]), abs(r["change"]) * 100]
    for f in snapshot.get("flows", []):
        for eok in (f["net_eok"], f["net_5d_eok"]):
            nums += [abs(eok), abs(eok) / 1e4]  # 억, 조
    nums += [abs(m["value"]) for m in snapshot.get("macro", [])]  # 물가 -0.3% 는 글에서 '0.3% 하락'
    nums += list((snapshot.get("filings") or {}).get("counts", {}).values())
    p = snapshot.get("prediction") or {}
    for h in p.get("horizons", []):
        nums += [h["q50"], abs(h["q50_pct"]), *(h["range80"] or []), *(h["range90"] or [])]
    nums += [abs(p[k]) for k in ("base_close", "daily_move_pct", "p_high_pct") if p.get(k) is not None]
    return nums


def doc_numbers(text: str) -> list[float]:
    """문서 본문에 나온 모든 숫자."""
    return ([float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]
            + [_jo_eok(j, e) for j, e in JO_EOK_RE.findall(text)])


def _band(raw: str) -> float:
    """'5,000대' → 1000, '5,200대' → 100, '2%대' → 1, '2.5%대' → 0.1: 그 수로 시작하는 구간의 폭."""
    digits = raw.replace(",", "")
    if "." in digits:
        return 10 ** -len(digits.split(".")[1])
    return 10 ** (len(digits) - len(digits.rstrip("0")))


def _matches(a: float, raw: str, approx: str) -> bool:
    """표·예측 값 a 가 글의 수와 맞는지: '○대'는 그 구간 안, '○선'은 ±2% 안, 나머지는 반올림해서 같음."""
    x = float(raw.replace(",", ""))
    if approx == "대":
        return x <= a < x + _band(raw)
    if approx == "선":
        return abs(a - x) <= 0.02 * a
    return _near(a, x, len(raw.split(".")[1]) if "." in raw else 0)


def unknown_numbers(text: str, allowed: list[float]) -> list[str]:
    """글 속 숫자 중 allowed 에 없는 것 ('숫자+단위', 단위 없는 큰 수, '5,200선'·'1,400원대' 같은 어림 수준)."""
    bad = [f"{j}조 {e}억" for j, e in JO_EOK_RE.findall(text) if not any(_near(a, _jo_eok(j, e), 0) for a in allowed)]
    text = JO_EOK_RE.sub(" ", text)
    found = NUM_RE.findall(text) + [(raw, "", approx) for raw, approx in PLAIN_RE.findall(text)]
    return bad + [f"{raw}{unit}{approx}" for raw, unit, approx in found
                  if not any(_matches(a, raw, approx) for a in allowed)]


def missing_dates(text: str, sources: list[str], doc_dates: dict[str, date], base: date) -> list[date]:
    """어제(base)보다 앞선 출처 문서인데 글에 그 날짜('○월 ○일' 또는 '○/○')를 밝히지 않은 것."""
    return sorted({d for s in sources if (d := doc_dates.get(s)) and d < base
                   and not re.search(rf"(?<!\d)0?{d.month}월\s*0?{d.day}일|(?<!\d)0?{d.month}/0?{d.day}(?!\d)", text)})


OVERCONFIDENT = ("무조건", "반드시", "확실히", "틀림없")  # 멘토링 12/14: 과도한 단정 표현 금지


def check_report(draft: dict, snapshot: dict, docs: dict[str, str],
                 doc_dates: dict[str, date] | None = None) -> list[str]:
    """틀린 점 목록을 돌려줍니다. 빈 목록이면 통과. docs = {doc_id: LLM에 보여 준 문서 본문}.

    출처 태그: 요인·섹터마다 sources 필수, 모든 sources 는 목록에 있는 doc_id 만.
    숫자: 한 줄 요약·리스크는 표·예측 값만, 해설·요인·섹터는 표·예측 + 그 항목 출처 문서에 나온 값만.
    날짜: 어제 장 해설·간밤 미국 영향이 어제보다 앞선 문서를 쓰면 그 날짜를 글에 밝혀야 함 (doc_dates 를 줄 때).
    """
    errors = []
    allowed = allowed_numbers(snapshot)
    range_names = range_label_re(snapshot)
    unknown = lambda text, ok: unknown_numbers(range_names.sub(" ", text), ok)  # 구간 이름 '90%'는 숫자 검사에서 뺌
    notes = [("어제 장 해설", draft["yesterday"]), ("간밤 미국 영향", draft["us_impact"])]
    items = [(f"요인 '{i['title']}'", f"{i['title']} {i['explanation']}", i["sources"]) for i in draft["factors"]]
    items += [(f"섹터 '{i['name']}'", f"{i['name']} {i['view']}", i["sources"]) for i in draft["sectors"]]
    errors += [f"{label}에 출처가 없습니다." for label, _, sources in items if not sources]
    for label, text, sources in items + [(k, n["text"], n["sources"]) for k, n in notes]:
        errors += [f"'{s}'는 참고 문서 목록에 없는 doc_id입니다." for s in sources if s not in docs]
        ok = allowed + [n for s in sources for n in doc_numbers(docs.get(s, ""))]
        errors += [f"{label}의 '{b}'은 표·예측에도 출처 문서에도 없는 숫자입니다." for b in unknown(text, ok)]
    if doc_dates and snapshot.get("base_date"):
        base = date.fromisoformat(snapshot["base_date"])
        errors += [f"{k}이 어제({base})보다 앞선 {d} 문서를 쓰면서 날짜를 밝히지 않았습니다. "
                   f"'{d.month}월 {d.day}일 리포트에 따르면'처럼 쓰고 어제 움직임의 원인으로 단정하지 마세요."
                   for k, n in notes for d in missing_dates(n["text"], n["sources"], doc_dates, base)]
    errors += [f"한 줄 요약의 '{b}'은 표·예측에 없는 숫자입니다." for b in unknown(draft["one_line"], allowed)]
    errors += [f"리스크의 '{b}'은 표·예측에 없는 숫자입니다." for r in draft["risks"] for b in unknown(r, allowed)]
    texts = [draft["one_line"], *draft["risks"], *(n["text"] for _, n in notes), *(t for _, t, _ in items)]
    errors += [f"과도한 단정 표현 '{w}'을 빼고 가능성으로 써 주세요." for w in OVERCONFIDENT if any(w in t for t in texts)]
    return errors


def pick_docs(hits: list[dict], as_of: date | None = None, max_docs: int = MAX_DOCS, per_doc: int = 2) -> list[dict]:
    """같은 리포트 조각이 상위를 독차지하지 않게 문서별로 묶어 점수 높은 순으로 고릅니다.

    as_of 를 주면 오래된 리포트일수록 점수를 깎습니다 (반감기 HALF_LIFE_DAYS일).
    """
    def weight(h: dict) -> float:
        if as_of is None:
            return h["score"]
        return h["score"] * 0.5 ** ((as_of - h["published_at"]).days / HALF_LIFE_DAYS)

    by_doc: dict[str, dict] = {}
    for h in sorted(hits, key=lambda h: -weight(h)):
        d = by_doc.setdefault(h["doc_id"], {**{k: h[k] for k in ("doc_id", "title", "broker", "published_at")},
                                            "score": weight(h), "chunks": []})
        if len(d["chunks"]) < per_doc and h["content"] not in d["chunks"]:
            d["chunks"].append(h["content"])
    return list(by_doc.values())[:max_docs]


# ---------- 단계(node) ----------
def _base(s: State) -> date:
    return date.fromisoformat(s["snapshot"]["base_date"])


def _sys(s: State) -> str:
    return _system(s["snapshot"]["report_date"], s["snapshot"]["base_date"])


def snapshot_node(s: State) -> State:
    return {"snapshot": build_snapshot(s["report_date"]), "attempts": 0, "errors": []}


def predict_node(s: State) -> State:
    return {"prediction": predict(_base(s), "KOSPI")}  # 어제 장 마감 기준 예측 → 오늘이 D+1


def queries_node(s: State) -> State:
    prompt = (f"[시장 스냅샷]\n{json.dumps(s['snapshot'], ensure_ascii=False)}\n\n"
              "어제 한국 장의 큰 변화(지수 등락, 외국인·기관 수급, 환율·금리)와 간밤 미국 장(반도체·나스닥·VIX·달러)의 "
              "원인, 그리고 오늘 전망을 증권사 리포트에서 찾을 검색어 3~5개를 만들어라.")
    out = _ask(Queries, prompt, effort="low", system=_sys(s))
    return {"queries": out.queries[:5]}


def news_window(base: date, report_date: date) -> tuple[datetime, datetime]:
    """리포트에 쓸 뉴스 시간: 어제 장 시작(09:00)부터 리포트 날짜 아침 8시까지 (한국 시각)."""
    return datetime.combine(base, time(9), KST), datetime.combine(report_date, time(8), KST)


def retrieve_node(s: State) -> State:
    # 어제까지 나온 문서만 (오늘 아침 리포트는 정답지라 못 봄). 넉넉히 20개 가져와 최근 리포트 가중치로 다시 고름
    hits = [h for q in s["queries"] for h in hybrid_search(q, _base(s), k=20, categories=list(CATEGORIES))]
    news = [{**{k: h[k] for k in ("doc_id", "title", "broker", "published_at", "score")}, "chunks": [h["content"]], "kind": "뉴스"}
            for h in news_search(s["queries"], *news_window(_base(s), s["report_date"]), k=MAX_NEWS)]
    return {"docs": pick_docs(hits, _base(s)) + news}


def _docs_text(docs: list[dict]) -> str:
    return "\n\n".join(
        f"<doc id=\"{d['doc_id']}\" kind=\"{d.get('kind', '증권사 리포트')}\" date=\"{d['published_at']}\" broker=\"{d['broker']}\">\n"
        f"제목: {d['title']}\n" + "\n…\n".join(d["chunks"]) + "\n</doc>"
        for d in docs)


def draft_node(s: State) -> State:
    snap, fix = s["snapshot"], ""
    if s.get("errors"):
        fix = ("\n\n[이전 초안에서 고칠 점]\n" + "\n".join(f"- {e}" for e in s["errors"]) +
               f"\n[이전 초안]\n{json.dumps(s['draft'], ensure_ascii=False)}")
    korea = {k: snap[k] for k in ("korea", "flows", "macro", "filings")}
    prompt = (f"[어제({snap['base_date']}) 한국 장]\n{json.dumps(korea, ensure_ascii=False)}\n\n"
              "[간밤 미국·글로벌 (어제 한국 장 마감 뒤 열린 미국 장. 변화는 since 종가 대비 누적. "
              "비어 있으면 그 뒤 열린 미국 장이 없거나 자료가 아직 안 들어온 것)]\n"
              f"{json.dumps(snap['overnight'], ensure_ascii=False)}\n\n"
              f"[모델 예측]\n{json.dumps(s['prediction'], ensure_ascii=False)}\n\n"
              f"[참고 문서]\n{_docs_text(s['docs'])}{fix}\n\n"
              f"위 자료로 오늘({snap['report_date']}) 아침 장 시작 전 리포트를 써라. "
              "one_line 1문장, yesterday 3~4문장, us_impact 2~3문장, factors 3~4개, sectors 2~4개, risks 2~3개.")
    out = _ask(Draft, prompt, effort="medium", system=_sys(s))
    return {"draft": out.model_dump()}


def check_node(s: State) -> State:
    docs = {d["doc_id"]: "\n".join(d["chunks"]) for d in s["docs"]}
    dates = {d["doc_id"]: d["published_at"] for d in s["docs"]}
    errors = check_report(s["draft"], {**s["snapshot"], "prediction": s["prediction"]}, docs, dates)
    return {"errors": errors, "attempts": s["attempts"] + 1}


def route_after_check(s: State) -> str:
    return "draft" if s["errors"] and s["attempts"] <= MAX_RETRIES else "finalize"


def cited_ids(body: dict) -> set[str]:
    """해설·요인·섹터가 인용한 doc_id 전부."""
    return ({src for k in ("yesterday", "us_impact") for src in body[k]["sources"]}
            | {src for k in ("factors", "sectors") for item in body[k] for src in item["sources"]})


def finalize_node(s: State) -> State:
    d, snap, docs = s["draft"], s["snapshot"], {x["doc_id"]: x for x in s["docs"]}
    report = {
        "format": "morning",
        "as_of": snap["report_date"],  # 리포트 날짜 (그날 아침 장 전)
        "base_date": snap["base_date"],  # 어제 = 숫자·문서 마감일
        "cutoff": {"한국": f"{snap['base_date']} 장 마감까지",
                   "미국·글로벌": f"{snap['report_date']} 아침 전에 끝난 간밤 장까지 (당일 아시아 장 제외)",
                   "문서": f"{snap['base_date']}까지 나온 리포트",
                   "뉴스": f"{snap['report_date']} 아침 8시까지 나온 기사 (제목·요약)"},
        "one_line": d["one_line"],                                            # 1 한 줄 요약 (AI)
        "korea": snap["korea"], "flows": snap["flows"], "macro": snap["macro"],  # 2 어제 한국 장 표 (코드)
        "yesterday": d["yesterday"],                                          # 3 어제 장 해설 (AI)
        "overnight": snap["overnight"],                                       # 4 간밤 미국·글로벌 표 (코드)
        "us_impact": d["us_impact"],                                          # 5 미국 장이 오늘 줄 영향 (AI)
        "prediction": s["prediction"],                                        # 6 오늘 예측 (모델 + 코드 문장)
        "factors": d["factors"],                                              # 7 오늘 볼 요인 (AI)
        "sectors": d["sectors"], "risks": d["risks"],                         # 8 섹터·리스크 (AI)
        "sources": [{k: str(docs[c][k]) for k in ("doc_id", "title", "broker", "published_at")}
                    for c in sorted(cited_ids(d)) if c in docs],             # 9 출처 (코드)
        "check": {"passed": not s["errors"], "errors": s["errors"], "attempts": s["attempts"]},
    }
    return {"report": report}


def build_graph():
    """단계들을 순서도로 연결해 실행 가능한 그래프를 만듭니다."""
    return (
        StateGraph(State)
        .add_node("snapshot", snapshot_node)
        .add_node("predict", predict_node)
        .add_node("queries", queries_node)
        .add_node("retrieve", retrieve_node)
        .add_node("draft", draft_node)
        .add_node("check", check_node)
        .add_node("finalize", finalize_node)
        .add_edge(START, "snapshot")
        .add_edge("snapshot", "predict")
        .add_edge("predict", "queries")
        .add_edge("queries", "retrieve")
        .add_edge("retrieve", "draft")
        .add_edge("draft", "check")
        .add_conditional_edges("check", route_after_check, ["draft", "finalize"])
        .add_edge("finalize", END)
        .compile()
    )


def generate_report(report_date: date) -> dict:
    """리포트 날짜(그날 아침 장 시작 전) 리포트 JSON을 만듭니다."""
    return build_graph().invoke({"report_date": report_date})["report"]


if __name__ == "__main__":
    d = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    print(json.dumps(generate_report(d), ensure_ascii=False, indent=2, default=str))

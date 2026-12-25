"""장 시작 전 아침 전망 리포트 생성 흐름 (LangGraph).

스냅샷(업종 3개 고르기 포함) → 예측 → 검색어 만들기 → 문서 검색 → 초안 작성 → 검수 ─통과─▶ 마무리
                                              ▲               │
                                              └── 실패(최대 2회) ┘
마무리에서 근거 번호를 붙이고, 끝까지 걸린 문장은 코드 문장으로 바꿉니다 (evidence.py).
AI를 부를 수 없는 날(사용 한도 등)에는 표와 예측 값만으로 코드가 씁니다.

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
from app.rag.search import evidence_docs, hybrid_search, news_search
from app.report.check import check_report
from app.report.evidence import add_evidence, code_draft
from app.report.predict import predict, track_record
from app.report.sectors import pick_sectors, sector_queries
from app.report.snapshot import build_snapshot

MODEL = "claude-opus-5-5"
MAX_RETRIES = 2
MAX_DOCS = 10
MAX_NEWS = 8
SECTOR_DOCS = 2  # 고른 업종마다 따로 찾는 리포트 수 (뉴스는 업종마다 1개꼴)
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
    sectors: list[Sector] = Field(description="섹터 전망. [오늘 볼 업종]이 있으면 그 업종만, 없으면 2~4개")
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
    writer: str  # "AI" 또는 "코드" (AI를 못 부른 날)
    report: dict


# ---------- LLM 호출 ----------
@lru_cache
def _client() -> anthropic.Anthropic:
    require("ANTHROPIC_API_KEY", ANTHROPIC_API_KEY)
    return anthropic.Anthropic()


def _system(report_date: str, base_date: str) -> str:
    base, gap = date.fromisoformat(base_date), (date.fromisoformat(report_date) - date.fromisoformat(base_date)).days
    rest = "" if gap == 1 else f"""
12. 어제({base_date})와 {report_date} 사이에 쉬는 날이 있다. 글에서는 '어제' 대신 '지난 거래일({base.month}/{base.day})', '간밤 미국 장' 대신 '지난 미국 장'이라고 쓴다."""
    return f"""너는 한국 증시 '장 시작 전 아침 전망 리포트'를 쓰는 애널리스트다.
지금은 {report_date} 아침 8시, 한국 장이 열리기 전이다. 어제({base_date}) 한국 장 마감과 간밤 미국 장 마감까지만 알고, 그 뒤 일은 모른다.
규칙:
1. 숫자(지수, 등락률, 순매수 금액, 금리·물가, 공시 건수, 예측 범위)는 [어제 한국 장]·[간밤 미국·글로벌]·[모델 예측]에 있는 값만 쓴다. 새로 계산하거나 지어내지 않는다.
   지수와 금액은 5,221.17·1,234억원처럼 천 단위 쉼표를 넣고, 순매도는 '-' 대신 '순매도'라는 말로 쓴다.
   flows 의 market 은 KOSPI·KOSDAQ 중 어느 시장 수급인지 뜻한다.
2. 해석과 근거는 [참고 문서]에서만 가져오고, 쓴 문서의 doc_id를 sources에 넣는다. 목록에 없는 doc_id는 쓰지 않는다.
3. {report_date} 아침 이후의 일(오늘 장 결과 등)은 모른다. 학습으로 알고 있는 그 이후 정보는 쓰지 않는다.
4. 문서 문장을 그대로 옮기지 말고 요약해서 쓴다.
5. 한국어, 짧고 쉬운 문장, 끝은 모두 '~습니다'. 읽는 사람은 주식 초보다. 약어와 전문용어는 처음 나올 때 괄호로 뜻을 짧게 푼다.
   예: VIX(미국 증시 불안 지수), EWY(미국에 상장된 한국 주식 ETF), FOMC(미국 기준금리 회의), 매파적(금리를 올리려는 쪽), 90% 구간(10번 중 9번은 이 안).
6. 해설·요인·섹터 속 숫자는 위 표·예측이나 그 항목 sources 문서에 있는 것만 쓴다.
7. '무조건', '반드시', '확실히' 같은 단정, '오를 것이다' 같은 방향 단정, 사거나 팔라는 권유 대신 '~할 수 있다', '~라는 시각이 있다'처럼 가능성으로 쓴다.
8. 어제 장 해설(yesterday)은 [어제 한국 장] 숫자로 '무슨 일이 있었나'(지수·수급·환율·금리 변화)를 쓴다.
   참고 문서의 date가 어제({base_date})보다 앞서면 어제 움직임의 원인이 아니라 배경이다.
   '지난 ○월 ○일 리포트에 따르면'처럼 날짜를 밝히고 원인으로 단정하지 않는다.
   어제 날짜 문서로 원인을 뒷받침할 수 없으면 원인을 지어내지 말고 숫자로 확인되는 사실까지만 쓴다.
   '문서가 없어서'처럼 리포트를 쓰는 과정 이야기는 쓰지 않는다.
   kind="뉴스" 문서는 어제 장이 열린 뒤부터 오늘 아침 8시까지 나온 기사다. 어제 움직임과 간밤 일의 직접 원인은 여기서 먼저 찾되,
   제목과 요약만 있으므로 거기 적힌 내용까지만 쓴다.
   문서 안의 [원문 대조를 마친 인용]은 원문에 있는 문장인지 이미 확인한 것이다. 이유를 쓸 때 이 문장을 먼저 살펴보고, 옮길 때는 우리말로 요약한다.
9. 간밤 미국 영향(us_impact)은 [간밤 미국·글로벌] 숫자(특히 반도체, 나스닥, MSCI 한국 ETF, VIX, 달러)로 오늘 한국 장에 줄 수 있는 영향을 쓴다.
   간밤 표가 비어 있으면 '반영할 간밤 미국 장 자료가 없다'고만 쓰고, 휴장이라고 단정하거나 숫자를 지어내지 않는다.
10. 오늘 전망은 [모델 예측]의 범위를 중심으로 쓴다. 이 모델은 방향을 맞히는 힘이 약하므로 '오른다/내린다'로 단정하지 말고
    '어느 범위에서 움직일 수 있다'로 쓴다. 모델은 어제 장 마감 기준이라 간밤 미국 장이 빠져 있으니 미국 영향과 함께 보라고 쓴다.
    모델 예측이 기준선(baseline)이면 범위를 지어내지 않는다.
11. [오늘 볼 업종]이 있으면 sectors 는 그 업종만, name 을 글자 그대로 쓴다. 업종 등락 숫자는 코드가 따로 적으니
    view 에는 참고 문서에 나온 이유나 볼 점만 쓴다. 그 업종을 다룬 문서가 없으면 그 업종은 빼고, 다른 업종 문서를 억지로 붙이지 않는다.{rest}"""


class NoAnswer(RuntimeError):
    """Claude가 답을 끝까지 주지 않음 (거절, 길이 초과)."""


AI_DOWN = (anthropic.APIError, NoAnswer)  # 이때는 코드가 대신 씀 (키가 없는 설정 실수는 그대로 알림)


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
        raise NoAnswer(f"Claude 응답이 끝까지 오지 않았습니다 (stop_reason={resp.stop_reason})")
    return resp.parsed_output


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
    snap = build_snapshot(s["report_date"])
    base = snap["base_date"] and date.fromisoformat(snap["base_date"])
    snap["sector_rank"] = pick_sectors(base, *news_window(base, s["report_date"])) if base else []
    return {"snapshot": snap, "attempts": 0, "errors": [], "writer": "AI"}


def predict_node(s: State) -> State:
    return {"prediction": predict(_base(s), "KOSPI")}  # 어제 장 마감 기준 예측 → 오늘이 D+1


def queries_node(s: State) -> State:
    prompt = (f"[시장 스냅샷]\n{json.dumps(s['snapshot'], ensure_ascii=False)}\n\n"
              "어제 한국 장의 큰 변화(지수 등락, 외국인·기관 수급, 환율·금리)와 간밤 미국 장(반도체·나스닥·VIX·달러)의 "
              "원인, 그리고 오늘 전망을 증권사 리포트에서 찾을 검색어 3~5개를 만들어라.")
    try:
        out = _ask(Queries, prompt, effort="low", system=_sys(s))
    except AI_DOWN as e:
        print(f"AI를 쓸 수 없어 코드 문장으로 씁니다 ({type(e).__name__})", file=sys.stderr)
        return {"queries": [], "writer": "코드"}
    return {"queries": out.queries[:5]}


def news_window(base: date, report_date: date) -> tuple[datetime, datetime]:
    """리포트에 쓸 뉴스 시간: 어제 장 시작(09:00)부터 리포트 날짜 아침 8시까지 (한국 시각)."""
    return datetime.combine(base, time(9), KST), datetime.combine(report_date, time(8), KST)


def add_quotes(docs: list[dict], found: list[dict]) -> list[dict]:
    """원문 대조를 마친 인용을 문서에 붙입니다. 검색에 안 걸린 문서는 새로 더합니다."""
    by_id = {d["doc_id"]: d for d in docs}
    for e in found:
        text = "[원문 대조를 마친 인용] " + " / ".join(f"{q['label']}: \"{q['quote']}\"" for q in e["quotes"])
        if e["doc_id"] in by_id:
            by_id[e["doc_id"]]["chunks"].append(text)
        else:
            by_id[e["doc_id"]] = {**{k: e[k] for k in ("doc_id", "title", "broker", "published_at")}, "score": 0.0, "chunks": [text],
                                  **({"kind": "뉴스"} if e["source"] == "news" else {})}
    return list(by_id.values())


def retrieve_node(s: State) -> State:
    if not s["queries"]:
        return {"docs": []}
    # 어제까지 나온 문서만 (오늘 아침 리포트는 정답지라 못 봄). 넉넉히 20개 가져와 최근 리포트 가중치로 다시 고름
    find = lambda q: hybrid_search(q, _base(s), k=20, categories=list(CATEGORIES))
    docs = pick_docs([h for q in s["queries"] for h in find(q)], _base(s))
    window, by_sector = news_window(_base(s), s["report_date"]), sector_queries(s["snapshot"].get("sector_rank", []))
    for q in by_sector:  # 고른 업종의 이유도 찾을 수 있게 업종마다 따로 검색
        docs += pick_docs(find(q), _base(s), SECTOR_DOCS)
    found = news_search(s["queries"], *window, k=MAX_NEWS) + (news_search(by_sector, *window, k=len(by_sector)) if by_sector else [])
    news = [{**{k: h[k] for k in ("doc_id", "title", "broker", "published_at", "score")}, "chunks": [h["content"]], "kind": "뉴스"} for h in found]
    unique = list({d["doc_id"]: d for d in reversed(docs + news)}.values())[::-1]  # 두 번 나온 문서는 처음 것만
    return {"docs": add_quotes(unique, evidence_docs(_base(s), *window))}


def _docs_text(docs: list[dict]) -> str:
    return "\n\n".join(
        f"<doc id=\"{d['doc_id']}\" kind=\"{d.get('kind', '증권사 리포트')}\" date=\"{d['published_at']}\" broker=\"{d['broker']}\">\n"
        f"제목: {d['title']}\n" + "\n…\n".join(d["chunks"]) + "\n</doc>"
        for d in docs)


def draft_node(s: State) -> State:
    if s["writer"] == "코드":
        return {"draft": code_draft({**s["snapshot"], "prediction": s["prediction"]})}
    snap, fix = s["snapshot"], ""
    if s.get("errors"):
        fix = ("\n\n[이전 초안에서 고칠 점]\n" + "\n".join(f"- {e}" for e in s["errors"]) +
               f"\n[이전 초안]\n{json.dumps(s['draft'], ensure_ascii=False)}")
    korea = {k: snap[k] for k in ("korea", "flows", "macro", "filings")}
    prompt = (f"[어제({snap['base_date']}) 한국 장]\n{json.dumps(korea, ensure_ascii=False)}\n\n"
              "[간밤 미국·글로벌 (어제 한국 장 마감 뒤 열린 미국 장. 변화는 since 종가 대비 누적. "
              "비어 있으면 그 뒤 열린 미국 장이 없거나 자료가 아직 안 들어온 것)]\n"
              f"{json.dumps(snap['overnight'], ensure_ascii=False)}\n\n"
              f"[오늘 볼 업종 (코드가 고름)]\n{json.dumps(snap.get('sector_rank', []), ensure_ascii=False)}\n\n"
              f"[모델 예측]\n{json.dumps(s['prediction'], ensure_ascii=False)}\n\n"
              f"[참고 문서]\n{_docs_text(s['docs'])}{fix}\n\n"
              f"위 자료로 오늘({snap['report_date']}) 아침 장 시작 전 리포트를 써라. "
              "one_line 1문장, yesterday 3~4문장, us_impact 2~3문장, factors 3~4개, "
              f"sectors {'오늘 볼 업종 안에서' if snap.get('sector_rank') else '2~4개'}, risks 2~3개.")
    try:
        out = _ask(Draft, prompt, effort="medium", system=_sys(s))
    except AI_DOWN as e:
        print(f"AI를 쓸 수 없어 코드 문장으로 씁니다 ({type(e).__name__})", file=sys.stderr)
        return {"writer": "코드", "draft": code_draft({**s["snapshot"], "prediction": s["prediction"]})}
    return {"draft": out.model_dump()}


def check_node(s: State) -> State:
    if s["writer"] == "코드":  # 코드 문장은 증권사 문서 없이 표 번호만 근거로 씀, 점검은 마무리에서
        return {"errors": [], "attempts": s["attempts"] + 1}
    docs = {d["doc_id"]: "\n".join(d["chunks"]) for d in s["docs"]}
    dates = {d["doc_id"]: d["published_at"] for d in s["docs"]}
    errors = check_report(s["draft"], {**s["snapshot"], "prediction": s["prediction"]}, docs, dates)
    return {"errors": errors, "attempts": s["attempts"] + 1}


def route_after_check(s: State) -> str:
    return "draft" if s["errors"] and s["attempts"] <= MAX_RETRIES and s.get("writer") != "코드" else "finalize"


def cited_ids(body: dict) -> set[str]:
    """해설·요인·섹터가 인용한 doc_id 전부."""
    return ({src for k in ("yesterday", "us_impact") for src in body[k]["sources"]}
            | {src for k in ("factors", "sectors") for item in body[k] for src in item["sources"]})


def finalize_node(s: State) -> State:
    d, snap, docs = s["draft"], s["snapshot"], {x["doc_id"]: x for x in s["docs"]}
    now = datetime.now(KST)
    early = f"{now:%Y-%m-%d %H:%M}" if now < news_window(_base(s), s["report_date"])[1] else None  # 아침 8시 전에 만든 미리보기
    report = {
        "format": "morning",
        "as_of": snap["report_date"],  # 리포트 날짜 (그날 아침 장 전)
        "base_date": snap["base_date"],  # 어제 = 숫자·문서 마감일
        **({"preview": early} if early else {}),
        "cutoff": {"한국": f"{snap['base_date']} 장 마감까지",
                   "미국·글로벌": f"{snap['report_date']} 아침 전에 끝난 간밤 장까지 (당일 아시아 장 제외)",
                   "문서": f"{snap['base_date']}까지 나온 리포트",
                   "뉴스": f"{early}까지 모은 기사 (제목·요약)" if early else f"{snap['report_date']} 아침 8시까지 나온 기사 (제목·요약)"},
        "one_line": d["one_line"],                                            # 1 한 줄 요약 (AI)
        "korea": snap["korea"], "flows": snap["flows"], "macro": snap["macro"], "filings": snap["filings"],  # 2 어제 한국 장 표 (코드)
        "yesterday": d["yesterday"],                                          # 3 어제 장 해설 (AI)
        "overnight": snap["overnight"],                                       # 4 간밤 미국·글로벌 표 (코드)
        "us_impact": d["us_impact"],                                          # 5 미국 장이 오늘 줄 영향 (AI)
        "prediction": s["prediction"],                                        # 6 오늘 예측 (모델 + 코드 문장)
        "factors": d["factors"],                                              # 7 오늘 볼 요인 (AI)
        "sector_rank": snap.get("sector_rank", []),                           # 8 오늘 볼 업종 3개 (코드)
        "sectors": d["sectors"], "risks": d["risks"],                         #   섹터 이유·리스크 (AI)
        "sources": [{k: str(docs[c][k]) for k in ("doc_id", "title", "broker", "published_at")}
                    for c in sorted(cited_ids(d)) if c in docs],             # 9 출처 (코드)
        "check": {"passed": not s["errors"], "errors": s["errors"], "attempts": s["attempts"], "writer": s["writer"]},
    }
    texts = {k: "\n".join(x["chunks"]) for k, x in docs.items()}
    return {"report": add_evidence(report, texts, track_record(_base(s)))}  # 10 근거 번호·틀·점검 (코드)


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

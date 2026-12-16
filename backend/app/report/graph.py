"""시황 리포트 생성 흐름 (LangGraph).

스냅샷 → 예측 → 검색어 만들기 → 문서 검색 → 초안 작성 → 검수 ─통과─▶ 마무리
                                              ▲               │
                                              └── 실패(최대 2회) ┘

시험: cd backend && .venv/bin/python -m app.report.graph 2026-11-28
"""
import json
import re
import sys
from datetime import date
from functools import lru_cache
from typing import TypedDict

import anthropic
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import ANTHROPIC_API_KEY, require
from app.rag.search import hybrid_search
from app.report.predict import predict
from app.report.snapshot import build_snapshot

MODEL = "claude-opus-5-5"
MAX_RETRIES = 2
MAX_DOCS = 10
HALF_LIFE_DAYS = 7  # 리포트가 7일 묵을 때마다 검색 점수를 절반으로 (최근 리포트 우선)


# ---------- LLM 출력 모양 ----------
class Queries(BaseModel):
    queries: list[str] = Field(description="리포트 검색어 3~5개. 각 2~6단어, 한국어 명사 위주")


class Driver(BaseModel):
    title: str = Field(description="시장을 움직인 요인 한 줄 제목")
    explanation: str = Field(description="2~3문장 설명")
    sources: list[str] = Field(description="근거로 쓴 doc_id 목록 (참고 문서에 있는 것만)")


class Sector(BaseModel):
    name: str
    view: str = Field(description="1~2문장 전망")
    sources: list[str]


class Draft(BaseModel):
    money_flow_one_line: str = Field(description="돈의 흐름 한 줄 요약. 숫자는 스냅샷 값만")
    drivers: list[Driver]
    sectors: list[Sector]
    risks: list[str]


class State(TypedDict, total=False):
    as_of: date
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


def _system(as_of: str) -> str:
    return f"""너는 한국 증시 시황 리포트를 쓰는 애널리스트다. 오늘은 {as_of}이다.
규칙:
1. 숫자(지수, 등락률, 순매수 금액, 금리·물가, 공시 건수)는 [시장 스냅샷]에 있는 값만 쓴다. 새로 계산하거나 지어내지 않는다.
   금액은 1,234억원처럼 천 단위 쉼표를 넣고, 순매도는 '-' 대신 '순매도'라는 말로 쓴다.
   flows 의 market 은 KOSPI·KOSDAQ 중 어느 시장 수급인지 뜻한다.
2. 해석과 근거는 [참고 문서]에서만 가져오고, 쓴 문서의 doc_id를 sources에 넣는다. 목록에 없는 doc_id는 쓰지 않는다.
3. {as_of} 이후의 일은 모른다. 학습으로 알고 있는 그 이후 정보는 쓰지 않는다.
4. 문서 문장을 그대로 옮기지 말고 요약해서 쓴다.
5. 한국어, 짧고 쉬운 문장.
6. 요인·섹터 설명의 숫자는 스냅샷이나 그 항목 sources 문서에 있는 것만 쓴다.
7. '무조건', '반드시', '확실히' 같은 단정 대신 '~할 수 있다', '~라는 시각이 있다'처럼 가능성으로 쓴다.
8. 참고 문서의 date가 오늘보다 앞서면 그 문서는 오늘 움직임의 원인이 아니라 배경이다. '지난 ○일 리포트에 따르면'처럼 날짜를 밝히고, 오늘 등락의 원인으로 단정하지 않는다."""


def _ask(schema: type[BaseModel], as_of: str, prompt: str, effort: str, system: str | None = None) -> BaseModel:
    """Claude에 묻고 정해진 모양(schema)으로 받습니다. 웹 검색 도구는 주지 않습니다."""
    resp = _client().beta.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=system or _system(as_of),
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
NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(%|%p|조|억|원|pt|bp|건)")


def allowed_numbers(snapshot: dict) -> list[float]:
    """한 줄 요약에 써도 되는 숫자 (스냅샷 값과 그 단위 바꾼 값)."""
    nums: list[float] = []
    for r in snapshot["indices"]:
        nums += [abs(r["close"]), abs(r["change"]), abs(r["change_pct"]), abs(r["change"]) * 100]
    for f in snapshot["flows"]:
        for eok in (f["net_eok"], f["net_5d_eok"]):
            nums += [abs(eok), abs(eok) / 1e4]  # 억, 조
    nums += [m["value"] for m in snapshot.get("macro", [])]
    nums += list((snapshot.get("filings") or {}).get("counts", {}).values())
    return nums


def doc_numbers(text: str) -> list[float]:
    """문서 본문에 나온 모든 숫자."""
    return [float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]


def unknown_numbers(text: str, allowed: list[float]) -> list[str]:
    """글 속 '숫자+단위' 중 allowed 에 없는 것 (소수 자릿수까지 반올림해 비교)."""
    bad = []
    for raw, unit in NUM_RE.findall(text):
        x = float(raw.replace(",", ""))
        dec = len(raw.split(".")[1]) if "." in raw else 0
        if not any(round(a, dec) == x for a in allowed):
            bad.append(f"{raw}{unit}")
    return bad


OVERCONFIDENT = ("무조건", "반드시", "확실히", "틀림없")  # 멘토링 12/14: 과도한 단정 표현 금지


def check_report(draft: dict, snapshot: dict, docs: dict[str, str]) -> list[str]:
    """틀린 점 목록을 돌려줍니다. 빈 목록이면 통과. docs = {doc_id: LLM에 보여 준 문서 본문}.

    출처 태그: 요인·섹터마다 sources 필수, 목록에 있는 doc_id 만.
    숫자: 한 줄 요약·리스크는 스냅샷 값만, 요인·섹터는 스냅샷 + 그 항목 출처 문서에 나온 값만.
    """
    errors = []
    allowed = allowed_numbers(snapshot)
    items = [("요인", i["title"], f"{i['title']} {i['explanation']}", i["sources"]) for i in draft["drivers"]]
    items += [("섹터", i["name"], f"{i['name']} {i['view']}", i["sources"]) for i in draft["sectors"]]
    for kind, name, text, sources in items:
        if not sources:
            errors.append(f"{kind} '{name}'에 출처가 없습니다.")
        errors += [f"'{s}'는 참고 문서 목록에 없는 doc_id입니다." for s in sources if s not in docs]
        ok = allowed + [n for s in sources for n in doc_numbers(docs.get(s, ""))]
        errors += [f"{kind} '{name}'의 '{b}'은 스냅샷에도 출처 문서에도 없는 숫자입니다." for b in unknown_numbers(text, ok)]
    errors += [f"한 줄 요약의 '{b}'은 스냅샷에 없는 숫자입니다."
               for b in unknown_numbers(draft["money_flow_one_line"], allowed)]
    errors += [f"리스크의 '{b}'은 스냅샷에 없는 숫자입니다." for r in draft["risks"] for b in unknown_numbers(r, allowed)]
    texts = [draft["money_flow_one_line"], *draft["risks"], *(t for _, _, t, _ in items)]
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
def snapshot_node(s: State) -> State:
    return {"snapshot": build_snapshot(s["as_of"]), "attempts": 0, "errors": []}


def predict_node(s: State) -> State:
    return {"prediction": predict(s["as_of"], "KOSPI")}


def queries_node(s: State) -> State:
    prompt = (f"[시장 스냅샷]\n{json.dumps(s['snapshot'], ensure_ascii=False)}\n\n"
              "눈에 띄는 변화(지수 등락, 외국인·기관 수급, 환율·금리)의 원인과 전망을 "
              "증권사 리포트에서 찾을 검색어 3~5개를 만들어라.")
    out = _ask(Queries, s["snapshot"]["as_of"], prompt, effort="low")
    return {"queries": out.queries[:5]}


def retrieve_node(s: State) -> State:
    # 넉넉히(20개) 가져온 뒤 최근 리포트 가중치로 다시 고름
    hits = [h for q in s["queries"] for h in hybrid_search(q, s["as_of"], k=20)]
    return {"docs": pick_docs(hits, s["as_of"])}


def _docs_text(docs: list[dict]) -> str:
    return "\n\n".join(
        f"<doc id=\"{d['doc_id']}\" date=\"{d['published_at']}\" broker=\"{d['broker']}\">\n"
        f"제목: {d['title']}\n" + "\n…\n".join(d["chunks"]) + "\n</doc>"
        for d in docs)


def draft_node(s: State) -> State:
    fix = ""
    if s.get("errors"):
        fix = ("\n\n[이전 초안에서 고칠 점]\n" + "\n".join(f"- {e}" for e in s["errors"]) +
               f"\n[이전 초안]\n{json.dumps(s['draft'], ensure_ascii=False)}")
    prompt = (f"[시장 스냅샷]\n{json.dumps(s['snapshot'], ensure_ascii=False)}\n\n"
              f"[예측 결과]\n{json.dumps(s['prediction'], ensure_ascii=False)}\n\n"
              f"[참고 문서]\n{_docs_text(s['docs'])}{fix}\n\n"
              "위 자료로 시황 리포트를 써라. 요인(drivers) 3~4개, 섹터 2~4개, 리스크 2~3개.")
    out = _ask(Draft, s["snapshot"]["as_of"], prompt, effort="medium")
    return {"draft": out.model_dump()}


def check_node(s: State) -> State:
    errors = check_report(s["draft"], s["snapshot"], {d["doc_id"]: "\n".join(d["chunks"]) for d in s["docs"]})
    return {"errors": errors, "attempts": s["attempts"] + 1}


def route_after_check(s: State) -> str:
    return "draft" if s["errors"] and s["attempts"] <= MAX_RETRIES else "finalize"


def finalize_node(s: State) -> State:
    d, docs = s["draft"], {x["doc_id"]: x for x in s["docs"]}
    cited = {src for k in ("drivers", "sectors") for item in d[k] for src in item["sources"]}
    report = {
        "as_of": s["snapshot"]["as_of"],
        "money_flow_one_line": d["money_flow_one_line"],
        "indices": s["snapshot"]["indices"],
        "flows": s["snapshot"]["flows"],
        "prediction": s["prediction"],
        "drivers": d["drivers"],
        "sectors": d["sectors"],
        "risks": d["risks"],
        "sources": [{k: str(docs[c][k]) for k in ("doc_id", "title", "broker", "published_at")}
                    for c in sorted(cited) if c in docs],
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


def generate_report(as_of: date) -> dict:
    """기준일 리포트 JSON을 만듭니다."""
    return build_graph().invoke({"as_of": as_of})["report"]


if __name__ == "__main__":
    d = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    print(json.dumps(generate_report(d), ensure_ascii=False, indent=2, default=str))

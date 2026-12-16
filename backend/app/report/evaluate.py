"""만든 리포트를 세 가지로 평가합니다 (12/14 멘토링 반영).

1) 실제 리포트 대조 (무료): 기준일 d 리포트를 '다음 날' 아침에 나온 실제 증권사 시장 리포트와 BGE-M3 벡터로 비교.
   그 리포트들은 d 이후에 나와서 생성 때 못 본 '정답지'입니다. 우리 리포트 문장마다 정답지에서 가장 비슷한 조각을 찾아
   그 유사도를 평균합니다. 여러 날짜의 정답지 중 자기 날짜와 가장 비슷하면
   (순위 1) 그날 시장을 제대로 짚은 것. 아무렇게나 쓰면 순위 1이 나올 확률은 1/(날짜 수)입니다.
2) Critic 채점 (Claude 요금, --critic): 정답 없이 기준표로 항목마다 1~10점 (Pointwise, LLM-as-a-Judge).
3) 새 검수 규칙으로 다시 검사 (무료): 저장된 리포트를 지금의 check_report 로 다시 봅니다.

실행: cd backend && .venv/bin/python -m app.report.evaluate --start 2026-07-01 --end 2026-09-30 --critic \\
        --out ../docs/report-eval-result.md
"""
import argparse
import json
from datetime import date

import numpy as np
import psycopg
from pydantic import BaseModel, Field

from app.config import DATABASE_URL, require
from app.rag.embed import vectors
from app.rag.text import nouns
from app.report.graph import _ask, check_report
from app.report.snapshot import build_snapshot


# ---------- 데이터 꺼내기 ----------
def stored_reports(start: date, end: date) -> list[tuple[date, dict]]:
    """reports 테이블에 저장된 리포트 (기준일, 본문)."""
    with psycopg.connect(DATABASE_URL) as conn:
        return conn.execute("select as_of, body from reports where as_of between %s and %s order by as_of",
                            (start, end)).fetchall()


def doc_texts(doc_ids: list[str]) -> dict[str, str]:
    """문서별 본문 (조각을 순서대로 이어 붙임)."""
    with psycopg.connect(DATABASE_URL) as conn:
        return dict(conn.execute(
            """select doc_id, string_agg(content, E'\\n' order by chunk_idx) from chunks
               where doc_id = any(%s) group by doc_id""", (doc_ids,)).fetchall())


def next_day_refs(as_of: date) -> tuple[date | None, list[dict]]:
    """as_of 다음에 처음 리포트가 나온 날의 실제 시장 리포트들 (본문 조각, 저장된 벡터)."""
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            """select d.published_at, d.doc_id, d.broker, d.title, c.content, c.embedding::text
               from documents d join chunks c on c.doc_id = d.doc_id
               where d.category = '시장' and d.published_at = (
                 select min(published_at) from documents where category = '시장' and published_at > %s)
               order by d.doc_id, c.chunk_idx""", (as_of,)).fetchall()
    docs: dict[str, dict] = {}
    for _, doc_id, broker, title, content, emb in rows:
        d = docs.setdefault(doc_id, {"doc_id": doc_id, "broker": broker, "title": title, "chunks": [], "vecs": []})
        d["chunks"].append(content)
        if emb:
            d["vecs"].append(json.loads(emb))
    return (rows[0][0] if rows else None), list(docs.values())


def report_parts(body: dict) -> list[str]:
    """리포트에서 LLM이 쓴 글 (한 줄 요약, 요인, 섹터, 리스크)."""
    return ([body["money_flow_one_line"]] + [f"{d['title']}. {d['explanation']}" for d in body["drivers"]]
            + [f"{s['name']}: {s['view']}" for s in body["sectors"]] + list(body["risks"]))


# ---------- 1) 실제 리포트 대조 ----------
def match_score(parts: np.ndarray, chunks: np.ndarray) -> float:
    """우리 문장마다 정답지 조각 중 가장 비슷한 것의 유사도 → 평균 (문장 내용이 정답지 어딘가에 있으면 높음)."""
    return float((parts @ chunks.T).max(axis=1).mean())


def rank_rows(sims: np.ndarray) -> list[dict]:
    """sims[i, j] = 리포트 i 와 날짜 j 정답지의 점수. 리포트 i 가 자기 날짜 i 를 몇 위로 고르는지."""
    return [{"own": round(float(sims[i, i]), 3),
             "others": round(float(np.delete(sims[i], i).mean()), 3) if len(sims) > 1 else None,
             "rank": 1 + int((sims[i] > sims[i, i]).sum())} for i in range(len(sims))]


def compare_with_real(reports: list[tuple[date, dict]]) -> list[dict]:
    """리포트마다 다음 날 실제 리포트와의 유사도 순위와, 그날에만 두드러진 겹친 단어."""
    refs = [next_day_refs(d) for d, _ in reports]
    keep = [i for i, (_, docs) in enumerate(refs) if docs]
    reports, refs = [reports[i] for i in keep], [refs[i] for i in keep]
    parts = [vectors(report_parts(b)) for _, b in reports]
    chunks = [np.array([v for d in docs for v in d["vecs"]], dtype=float) for _, docs in refs]
    sims = np.array([[match_score(p, c) for c in chunks] for p in parts])
    ref_words = [nouns("\n".join(c for d in docs for c in d["chunks"])) for _, docs in refs]
    df = {w: sum(w in rw for rw in ref_words) for rw in ref_words for w in rw}  # 몇 날짜에 나온 단어인지
    rows = []
    for (as_of, body), (ref_day, docs), rw, r in zip(reports, refs, ref_words, rank_rows(sims)):
        shared = sorted((w for w in nouns(" ".join(report_parts(body))) & rw if df[w] <= len(refs) / 2),
                        key=lambda w: (df[w], w))
        rows.append({"as_of": as_of, "ref_day": ref_day, "n_refs": len(docs), **r, "shared": shared[:6]})
    return rows


# ---------- 2) Critic 채점 ----------
class Score(BaseModel):
    score: int = Field(description="1~10점")
    reason: str = Field(description="점수 이유 한 문장")


class Critique(BaseModel):
    numbers: Score = Field(description="수치 정확성: 숫자가 스냅샷·인용 문서와 맞는가")
    coverage: Score = Field(description="입력 지표 반영도: 스냅샷의 큰 변화(지수·수급·환율·금리)를 빠뜨리지 않았나")
    grounding: Score = Field(description="근거 충실도: 요인·섹터 설명이 인용 문서에 실제로 있는 내용인가")
    logic: Score = Field(description="논리: 모순이나 인과 비약이 없나")
    tone: Score = Field(description="표현 절제: 과도한 단정 없이 불확실성을 드러내나")
    vs_real: Score = Field(description="실제 리포트 일치: 다음 날 실제 증권사 리포트와 핵심 요인이 겹치나")
    fix: str = Field(description="가장 먼저 고칠 점 한 줄")


CRITERIA = {"numbers": "수치", "coverage": "지표 반영", "grounding": "근거", "logic": "논리", "tone": "표현 절제"}
CRITIC_SYSTEM = """너는 증권사 리서치센터에서 AI가 쓴 한국 증시 시황 리포트를 검수하는 Critic이다.
항목마다 1~10점으로 따로 채점한다 (Pointwise). 기준: 10 문제 없음, 8 사소한 흠 1개, 5 분명한 문제, 2 심각한 오류.
- numbers·coverage 는 [시장 스냅샷]과 비교한다. grounding 은 [인용 문서 발췌]와 비교한다.
- vs_real 은 [다음 날 실제 증권사 리포트 발췌]와만 비교한다. 다른 항목을 채점할 때는 이 발췌를 쓰지 않는다.
- 후하게 주지 않는다. 감점하면 reason 에 무엇이 문제인지 구체적으로 쓴다. 한국어."""


def cited_excerpts(body: dict, k: int = 3) -> dict[str, str]:
    """인용 문서마다, 그 문서를 인용한 문장과 가장 비슷한 조각 k개 (리포트를 쓸 때 본 조각과 비슷하게)."""
    citing: dict[str, list[str]] = {}
    for kind, text in (("drivers", lambda i: f"{i['title']}. {i['explanation']}"), ("sectors", lambda i: f"{i['name']}: {i['view']}")):
        for item in body[kind]:
            for src in item["sources"]:
                citing.setdefault(src, []).append(text(item))
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute("""select doc_id, content, embedding::text from chunks
                               where doc_id = any(%s) and embedding is not null order by doc_id, chunk_idx""",
                            (list(citing),)).fetchall()
    out = {}
    for doc_id, texts in citing.items():
        chunks = [(c, json.loads(e)) for d, c, e in rows if d == doc_id]
        if not chunks:
            continue
        best = (np.array([v for _, v in chunks]) @ vectors(texts).T).max(axis=1)
        keep = sorted(np.argsort(-best)[:k])  # 원래 순서대로
        out[doc_id] = "\n…\n".join(chunks[i][0] for i in keep)
    return out


def critic(as_of: date, body: dict, refs: list[dict]) -> Critique:
    """리포트 1개를 Critic 기준표로 채점합니다 (Claude 호출 1번)."""
    cited = cited_excerpts(body)
    report = {k: body[k] for k in ("money_flow_one_line", "drivers", "sectors", "risks", "prediction")}
    prompt = (f"[시장 스냅샷]\n{json.dumps(build_snapshot(as_of), ensure_ascii=False)}\n\n"
              f"[평가할 리포트]\n{json.dumps(report, ensure_ascii=False)}\n\n"
              "[인용 문서 발췌]\n" + "\n\n".join(f"<doc id=\"{k}\">\n{v}\n</doc>" for k, v in cited.items())
              + "\n\n[다음 날 실제 증권사 리포트 발췌]\n"
              + "\n\n".join(f"<real broker=\"{d['broker']}\" title=\"{d['title']}\">\n{d['chunks'][0][:600]}\n</real>"
                            for d in refs[:8]))
    return _ask(Critique, as_of.isoformat(), prompt, effort="medium", system=CRITIC_SYSTEM)


# ---------- 3) 새 검수 규칙 ----------
def recheck(as_of: date, body: dict) -> list[str]:
    """저장된 리포트를 지금의 검수 규칙으로 다시 검사 (출처 문서는 전체 본문으로 봄)."""
    return check_report(body, build_snapshot(as_of), doc_texts([s["doc_id"] for s in body["sources"]]))


# ---------- 결과 표 ----------
def to_markdown(args: argparse.Namespace, cmp_rows: list[dict], crit: dict, checks: dict) -> str:
    """결과를 팀 공유용 마크다운으로 만듭니다."""
    n = len(cmp_rows)
    lines = [f"# 리포트 평가 ({args.start} ~ {args.end}, 리포트 {len(checks)}개)", "",
             "## 1. 실제 증권사 리포트와 비교 (무료)", "",
             "기준일 리포트를 **다음 날 아침에 나온 실제 증권사 시장 리포트**(생성 때 못 본 정답지)와 BGE-M3 벡터로 비교했습니다.",
             "유사도 = 우리 문장마다 정답지에서 가장 비슷한 조각을 찾아 평균 (1에 가까울수록 같은 얘기).",
             f"순위 = 정답지 {n}개 날짜 중 자기 날짜가 몇 번째로 비슷한가 (1이 최고, 아무렇게나 쓰면 평균 {(n + 1) / 2:.1f}위).", "",
             "| 기준일 | 정답지 날짜(문서 수) | 자기 날짜 유사도 | 다른 날 평균 | 순위 | 그날 리포트와 겹친 단어 |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {r['as_of']} | {r['ref_day']} ({r['n_refs']}) | {r['own']} | {r['others']} | {r['rank']} / {n} "
              f"| {', '.join(r['shared']) or '-'} |" for r in cmp_rows]
    if cmp_rows:
        lines += ["", f"- 순위 1: **{sum(r['rank'] == 1 for r in cmp_rows)} / {n}** (우연이면 약 1개)",
                  f"- 평균 순위: **{sum(r['rank'] for r in cmp_rows) / n:.1f}** (우연이면 {(n + 1) / 2:.1f})",
                  f"- 유사도 평균: 자기 날짜 {sum(r['own'] for r in cmp_rows) / n:.3f} / 다른 날 "
                  f"{sum(r['others'] for r in cmp_rows) / n:.3f}"]
    if crit:
        lines += ["", "## 2. Critic 채점 (LLM-as-a-Judge, Pointwise 10점)", "",
                  "정답이 없으니 기준표로 항목마다 따로 채점합니다. 평균은 앞 5개 항목, '실제 일치'는 위 1번 정답지와 비교한 점수입니다.",
                  "주의: 리포트를 쓴 모델과 같은 계열이 채점하므로 점수가 후할 수 있습니다 (자기 채점 편향).", "",
                  "| 기준일 | " + " | ".join(CRITERIA.values()) + " | 평균 | 실제 일치 | 가장 먼저 고칠 점 |",
                  "|---|" + "---|" * (len(CRITERIA) + 3)]
        for d, c in crit.items():
            s = [getattr(c, k).score for k in CRITERIA]
            lines.append(f"| {d} | " + " | ".join(map(str, s)) + f" | {sum(s) / len(s):.1f} | {c.vs_real.score} | {c.fix} |")
        avg = lambda k: sum(getattr(c, k).score for c in crit.values()) / len(crit)
        lines.append("| **평균** | " + " | ".join(f"{avg(k):.1f}" for k in CRITERIA)
                     + f" | {sum(avg(k) for k in CRITERIA) / len(CRITERIA):.1f} | {avg('vs_real'):.1f} | |")
    lines += ["", "## 3. 새 검수 규칙으로 다시 검사 (무료)", "",
              "추가한 규칙: 섹터 출처 필수, 요인·섹터·리스크 속 숫자 확인, 과도한 단정 표현 금지.", "",
              "| 기준일 | 통과 | 걸린 내용 (최대 3개) |", "|---|---|---|"]
    lines += [f"| {d} | {'O' if not e else 'X'} | {' / '.join(e[:3]) or '-'} |" for d, e in checks.items()]
    lines += ["", f"- 통과: {sum(not e for e in checks.values())} / {len(checks)}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=date(2026, 7, 1))
    ap.add_argument("--end", type=date.fromisoformat, default=date(2026, 9, 30))
    ap.add_argument("--critic", action="store_true", help="Critic 채점도 함 (리포트마다 Claude 1번, 요금 듦)")
    ap.add_argument("--out", default="", help="결과 마크다운 파일 경로")
    args = ap.parse_args()
    require("DATABASE_URL", DATABASE_URL)

    reports = stored_reports(args.start, args.end)
    checks = {d: recheck(d, b) for d, b in reports}
    cmp_rows = compare_with_real(reports)
    print(f"대조 끝: 순위 1 {sum(r['rank'] == 1 for r in cmp_rows)}/{len(cmp_rows)}", flush=True)
    crit = {}
    for d, b in reports if args.critic else []:
        crit[d] = critic(d, b, next_day_refs(d)[1])
        print(f"  Critic {d}: {[getattr(crit[d], k).score for k in CRITERIA]} 실제 {crit[d].vs_real.score}", flush=True)
    md = to_markdown(args, cmp_rows, crit, checks)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
    print(md)


if __name__ == "__main__":
    main()

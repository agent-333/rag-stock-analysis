"""우리 아침 리포트와 다른 시황 글을 AI 채점관으로 비교합니다 (12/21 멘토링: Pointwise + Pairwise).

Pointwise: 두 글을 따로따로 같은 기준으로 0~5점. Pairwise: 두 글을 나란히 놓고 기준마다 더 나은 쪽.
어느 쪽이 우리 글인지 알려 주지 않고, 순서를 바꿔 두 번 물어 두 번 다 이긴 것만 승리로 셉니다 (앞에 놓인 글을 고르는 버릇 막기).
비교 글: 기본은 같은 날 아침에 나온 증권사 데일리 시황(DB). 한경·매경 시황은 본문을 저장하지 않으므로 글 파일을 --rival 로 줍니다.

실행: cd backend && .venv/bin/python -m app.report.judge 2026-09-07 [리포트.json] [--rival 한경시황.txt] [--out 결과.json]
리포트 1개에 Claude 4번 (요금 듦). 리포트.json 을 안 주면 DB 에 저장된 리포트를 씁니다.
"""
import argparse
import json
import re
from datetime import date
from typing import Literal

from pydantic import Field, create_model

from app.report.evaluate import next_day_refs, stored_reports
from app.report.graph import _ask

DAILY_RE = re.compile(r"아침에\s*슼|start with ibks|morning brief|morning meeting", re.I)  # 매일 나오는 아침 시황
MAX_CHARS = 6000  # 두 글을 비슷한 길이로 맞춤

CRITERIA = {  # 프로젝트 목표: 초보도 읽는, 근거가 보이는, 뉴스 기반 아침 시황
    "why": ("원인 설명", "어제 시장이 왜 그렇게 움직였는지 뉴스·수급·지표로 설명하나 (숫자 나열만 있으면 낮게)"),
    "today": ("오늘 볼 것", "오늘 무엇을 어떤 범위·조건으로 봐야 하는지 구체적인가"),
    "support": ("근거", "주장마다 숫자나 출처가 있어 읽는 사람이 확인할 수 있나"),
    "easy": ("쉬움", "주식 초보가 막히지 않고 읽을 수 있나 (약어·전문용어를 풀지 않으면 낮게)"),
    "balance": ("절제", "반대 가능성과 위험을 함께 말하고 단정하지 않나"),
    "insight": ("인사이트", "지표·업종·뉴스를 이어 이 글에서만 얻는 볼 점을 주나 (흔한 요약이면 낮게)"),
}
RUBRIC = "\n".join(f"- {k} ({name}): {desc}" for k, (name, desc) in CRITERIA.items())
SYSTEM = f"""너는 한국 증시 아침 시황 글을 평가하는 편집장이다. 독자는 투자 경험이 적은 일반인이다.
기준:
{RUBRIC}
글의 길이, 글쓴 곳의 이름, 꾸밈새로 점수를 주지 않는다. 글에 없는 내용을 짐작해 채워 주지 않는다. 이유는 글의 실제 내용을 짚어 한 문장으로 쓴다. 한국어."""

Point = create_model("Point", **{k: (int, Field(ge=0, le=5, description=f"{n} 0~5점. 5 아주 좋음, 3 보통, 1 나쁨, 0 없음"))
                                 for k, (n, _) in CRITERIA.items()}, reason=(str, Field(description="가장 크게 깎은 점 한 문장")))
Pick = Literal["1", "2", "같음"]
Pair = create_model("Pair", **{k: (Pick, Field(description=f"{n}: 더 나은 글 번호")) for k, (n, _) in CRITERIA.items()},
                    overall=(Pick, Field(description="전체로 더 나은 글 번호")), reason=(str, Field(description="전체 판단 이유 한 문장")))


def report_text(b: dict) -> str:
    """리포트 JSON → 채점관에게 보일 글. 근거 번호 대신 출처 이름을 적습니다."""
    names = {s["doc_id"]: f"{s['broker']} {s['published_at']}" for s in b["sources"]}
    src = lambda ids: f" (출처: {', '.join(names[i] for i in ids if i in names)})" if any(i in names for i in ids) else ""
    table = lambda rows: ", ".join(f"{r['name']} {r['close']:,} ({r['change_pct']:+}%)" for r in rows)
    flows = ", ".join(f"{f['market']} {f['who']} {f['net_eok']:+,}억 원" for f in b["flows"])
    h1 = next((h for h in b["prediction"].get("horizons", []) if h["h"] == 1), None)
    span = f"\n[예측 범위] 오늘 KOSPI 90% 구간 {h1['range90'][0]:,}~{h1['range90'][1]:,}, 가운데 값 {h1['q50']:,}" if h1 and h1["range90"] else ""
    return "\n".join([
        b["one_line"], f"\n[어제 한국 장] {table(b['korea'])}", f"[순매수] {flows}", b["yesterday"]["text"] + src(b["yesterday"]["sources"]),
        f"\n[간밤 미국] {table(b['overnight'])}", b["us_impact"]["text"] + src(b["us_impact"]["sources"]), span, "\n[오늘 볼 요인]",
        *(f"- {f['title']}: {f['explanation']}{src(f['sources'])}" for f in b["factors"]), "\n[업종]",
        *(f"- {s['name']}: {s['view']}{src(s['sources'])}" for s in b["sectors"]), "\n[위험]", *(f"- {r}" for r in b["risks"])])


def daily_rival(base: date) -> tuple[str, str]:
    """base 다음 아침에 나온 증권사 데일리 시황 하나 (이름, 본문). 데일리가 없으면 가장 긴 시장 리포트."""
    _, docs = next_day_refs(base)
    if not docs:
        raise SystemExit("그날 아침 증권사 시황이 DB 에 없습니다. --rival 로 글 파일을 주세요.")
    size = lambda d: min(sum(map(len, d["chunks"])), MAX_CHARS)
    best = max(docs, key=lambda d: (bool(DAILY_RE.search(d["title"])), size(d)))
    return f"{best['broker']} {best['title']}", "\n".join(best["chunks"])


def settle(first: dict, second: dict) -> dict[str, str]:
    """순서를 바꾼 두 답을 합칩니다. first 는 우리 글이 1번, second 는 우리 글이 2번. 두 번 다 같은 쪽이어야 승패."""
    ours_first, ours_second = {"1": "우리", "2": "상대"}, {"1": "상대", "2": "우리"}
    out = {}
    for k in (*CRITERIA, "overall"):
        a, b = ours_first.get(first[k]), ours_second.get(second[k])
        out[k] = a if a and a == b else "비김"
    return out


def judge(ours: str, rival: str) -> dict:
    """Claude 4번: 따로 채점 2번 + 순서를 바꾼 나란히 비교 2번."""
    ours, rival = ours[:MAX_CHARS], rival[:MAX_CHARS]
    point = lambda t: _ask(Point, f"<글>\n{t}\n</글>\n\n이 글을 기준마다 0~5점으로 채점하라.", effort="medium", system=SYSTEM).model_dump()
    pair = lambda a, b: _ask(Pair, f"<글 번호=\"1\">\n{a}\n</글>\n\n<글 번호=\"2\">\n{b}\n</글>\n\n기준마다 더 나은 글을 골라라.",
                             effort="medium", system=SYSTEM).model_dump()
    first, second = pair(ours, rival), pair(rival, ours)
    return {"point": {"우리": point(ours), "상대": point(rival)}, "pair": settle(first, second),
            "pair_raw": [first, second]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("date", type=date.fromisoformat, help="리포트 날짜")
    ap.add_argument("report", nargs="?", default="", help="리포트 JSON 파일 (없으면 DB)")
    ap.add_argument("--rival", default="", help="비교할 시황 글 파일 (한경·매경 등, 직접 붙여 넣은 글)")
    ap.add_argument("--out", default="", help="결과 JSON 파일")
    args = ap.parse_args()
    if args.report:
        body = json.load(open(args.report, encoding="utf-8"))
    elif rows := stored_reports(args.date, args.date):
        body = rows[0][1]
    else:
        raise SystemExit(f"{args.date} 리포트가 DB 에 없습니다.")
    name, rival = (args.rival, open(args.rival, encoding="utf-8").read()) if args.rival else daily_rival(date.fromisoformat(body["base_date"]))
    r = {"date": str(args.date), "rival": name, **judge(report_text(body), rival)}
    if args.out:
        json.dump(r, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    p = r["point"]
    print(f"{args.date}  비교 글: {name}\n기준 | 우리 | 상대 | 나란히 비교")
    for k, (n, _) in CRITERIA.items():
        print(f"{n} | {p['우리'][k]} | {p['상대'][k]} | {r['pair'][k]}")
    avg = lambda who: sum(p[who][k] for k in CRITERIA) / len(CRITERIA)
    print(f"전체 | {avg('우리'):.1f} | {avg('상대'):.1f} | {r['pair']['overall']}")
    print("우리 글에서 고칠 점:", p["우리"]["reason"], "\n나란히 비교 이유:", r["pair_raw"][0]["reason"])


if __name__ == "__main__":
    main()

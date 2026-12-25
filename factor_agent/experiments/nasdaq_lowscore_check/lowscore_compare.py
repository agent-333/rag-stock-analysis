"""Tavily 관련도 0.3 미만 기사를 빼면 NASDAQ 일별 AI 점수가 얼마나 달라지는지 (캐시된 채점만 사용, LLM 호출 없음)."""
import json, sys, glob
from pathlib import Path
import pandas as pd
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "factor_agent"))
from pipeline_nasdaq.llm_scorer_us import parse_jsonl_runs_us, aggregate_doc_runs_us
from pipeline_nasdaq.aggregate_us import aggregate_daily_llm_us
out = ROOT / "factor_agent/outputs/nasdaq_full_3y_v11"
prep = json.loads((out / "prepared_state.json").read_text(encoding="utf-8"))
docs, dates = prep["llm_docs"], prep["target_dates"]
runs = sorted(glob.glob(str(ROOT / "factor_agent/outputs/nasdaq_shared_opus_cache/*.jsonl")))
by_doc, _ = parse_jsonl_runs_us([Path(r) for r in runs])
texts = {d["doc_id"]: f"{d.get('title','')}\n{d['llm_text']}" for d in docs}
scored, _ = aggregate_doc_runs_us(by_doc, texts)
score = {}
for line in open(ROOT / "tavily/data/results.jsonl", encoding="utf-8"):
    if line.strip():
        r = json.loads(line); score[r["url"]] = max(score.get(r["url"], 0), r.get("score") or 0)
SOCIAL = ("facebook.com","youtube.com","reddit.com","x.com","instagram.com","tiktok.com")
ok = lambda d: score.get(d["url"], 0) >= 0.3 and not d["url"].split("/")[2].removeprefix("www.").endswith(SOCIAL)
used = [d for d in docs if d["doc_id"] in scored]; keep = [d for d in used if ok(d)]
print(f"채점된 기사 {len(used)}건 | 0.3 이상 {len(keep)}건 | 빠지는 기사 {len(used)-len(keep)}건 ({(len(used)-len(keep))/len(used):.1%})")
A = pd.DataFrame(aggregate_daily_llm_us(dates, used, scored)).T
B = pd.DataFrame(aggregate_daily_llm_us(dates, keep, scored)).T
live = A.index[A["llm_block_ok"] == 1]
print(f"AI 점수가 있는 날 {len(live)}일 ({live.min()}~{live.max()}) | 기사 수 평균 {A.loc[live,'llm_n_docs'].astype(float).mean():.1f} → {B.loc[live,'llm_n_docs'].astype(float).mean():.1f} | 기사가 0건이 되는 날 {(B.loc[live,'llm_block_ok']==0).sum()}일")
rows = []
for c in [c for c in A.columns if c.endswith("_mean") or c.endswith("_max")]:
    a, b = pd.to_numeric(A.loc[live, c], errors="coerce"), pd.to_numeric(B.loc[live, c], errors="coerce")
    m = a.notna() & b.notna()
    if m.sum() < 20: continue
    rows.append({"칸": c, "두 쪽 다 값 있는 날": int(m.sum()), "값이 사라진 날": int((a.notna() & b.isna()).sum()),
                 "상관": round(a[m].corr(b[m]), 3), "평균 차이(절대값)": round((a[m]-b[m]).abs().mean(), 3),
                 "원래 값의 흔들림(표준편차)": round(a[m].std(), 3), "부호가 바뀐 날": int(((a[m]*b[m]) < 0).sum())})
df = pd.DataFrame(rows); print(df.to_string(index=False)); df.to_json(sys.argv[2], orient="records", force_ascii=False, indent=1)

"""재무 해석 에이전트를 날짜별로 동시에 돌린다 (live, 구독 Claude CLI Opus 5.5 · effort medium).
사용: python fin_live_driver.py KOSPI|NASDAQ <out_root> <workers> [from] [to]
날짜마다 결과를 <out_root>/<market>/results/<date>.json 에 남기고, 이미 있으면 건너뛴다(이어하기)."""
import json, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from fin.eval_graph import run_evaluation

market, root, workers = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
lo = sys.argv[4] if len(sys.argv) > 4 else "0000"
hi = sys.argv[5] if len(sys.argv) > 5 else "9999"
adapter = None
if market == "KOSPI":
    import os
    from fin.eval_kospi import available_kospi_dates, build_kospi_snapshot
    yj, fp = os.environ.get("FIN_KOSPI_YONGJU"), os.environ.get("FIN_KOSPI_FACTS")
    if yj and fp:   # 3년치 블록 폴더를 따로 지정했을 때
        avail = lambda: available_kospi_dates(Path(yj))
        adapter = lambda d: build_kospi_snapshot(d, yongju_dir=Path(yj), facts_path=Path(fp))
    else:
        avail = available_kospi_dates
else:
    # 나스닥은 2026년 앞 날짜도 입력 자료가 만들어지므로 미국 거래일 전체에서 고른다
    from fin.eval_nasdaq import _load_nasdaq_store
    avail = lambda: list(_load_nasdaq_store()["ixic_days"])
dates = [d for d in avail() if lo <= d <= hi]
base = root / market.lower(); res_dir = base / "results"; res_dir.mkdir(parents=True, exist_ok=True)
todo = [d for d in dates if not (res_dir / f"{d}.json").exists()]
print(f"{market}: 대상 {len(dates)}일, 남은 {len(todo)}일, 동시 {workers}", flush=True)

def one(d):
    t0 = time.time()
    try:
        r = run_evaluation(market, d, out_dir=base / "per_date" / d, cache_dir=root / "eval_cache", adapter=adapter)
        (res_dir / f"{d}.json").write_text(json.dumps(r, ensure_ascii=False, default=str), encoding="utf-8")
        return d, "fallback" if r["used_fallback"] else "ok", round(time.time() - t0)
    except Exception as e:
        (base / "errors.log").open("a", encoding="utf-8").write(f"{d}\t{type(e).__name__}: {e}\n{traceback.format_exc()}\n")
        return d, f"ERR {type(e).__name__}: {str(e)[:120]}", round(time.time() - t0)

done = 0
with ThreadPoolExecutor(max_workers=workers) as ex:
    for fut in as_completed([ex.submit(one, d) for d in todo]):
        d, st, sec = fut.result(); done += 1
        print(f"[{done}/{len(todo)}] {d} {st} {sec}s", flush=True)
print("끝", flush=True)

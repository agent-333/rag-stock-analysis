"""날짜별 live 결과(results/<date>.json)를 일별 표와 날짜별 보고서로 묶는다. 파이프라인의 _upsert_head_table 을 그대로 쓴다."""
import json, shutil, sys
from pathlib import Path
from fin.eval_graph import _upsert_head_table
market, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
dst.mkdir(parents=True, exist_ok=True); (dst / "reports").mkdir(exist_ok=True)
files = sorted((src / "results").glob("*.json"))
for f in files:
    r = json.loads(f.read_text(encoding="utf-8"))
    hj, hc = _upsert_head_table(dst, market, r["head_row"])
    for ext in ("json", "md"):
        p = src / "per_date" / r["date"] / f"{r['date']}.{ext}"
        if p.exists(): shutil.copy2(p, dst / "reports" / p.name)
rows = json.loads(Path(hj).read_text(encoding="utf-8")); rows = rows["rows"] if isinstance(rows, dict) else rows
print(market, "행", len(rows), rows[0]["date"], "~", rows[-1]["date"], "| 칸", len(rows[0]), "|", Path(hj).name, Path(hc).name, "| 보고서", len(list((dst / "reports").glob("*.json"))))

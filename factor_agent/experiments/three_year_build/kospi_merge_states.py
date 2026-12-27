"""기간을 토막 내어 뽑은 KOSPI prepared_state.json 여러 개를 하나로 합친다.

사용: python kospi_merge_states.py <out_dir> <chunk_dir> [<chunk_dir> ...]
- 날짜별 칸(tbl_daily, ibks_fwd, hk_meta_tp, dart_cnts, cal_feats)은 날짜로 합친다. 토막끼리 날짜가 겹치면 멈춘다.
- 목록(llm_docs, excluded_docs, tbl_evidence, tp_audit)은 이어 붙인다. llm_docs 는 doc_id 가 겹치면 멈춘다.
- 토막 끝에서 다음 거래일로 넘어가 'outside_target_dates' 로 빠진 문서가 다음 토막에 들어 있는지 세어 알려 준다.
"""
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
chunks = [Path(p) for p in sys.argv[2:]]
states = [json.loads((c / "prepared_state.json").read_text(encoding="utf-8")) for c in chunks]
states.sort(key=lambda s: s["target_dates"][0])

merged: dict = {"schema_version": states[0]["schema_version"], "target_dates": []}
by_date = ("tbl_daily", "ibks_fwd", "hk_meta_tp", "dart_cnts", "cal_feats")
lists = ("tbl_evidence", "tp_audit", "llm_docs", "excluded_docs")
for k in by_date:
    merged[k] = {}
for k in lists:
    merged[k] = []
merged["tbl_checks"] = {}
tmpl: set[str] = set()

for s in states:
    assert s["schema_version"] == merged["schema_version"]
    dup = set(s["target_dates"]) & set(merged["target_dates"])
    assert not dup, f"날짜 겹침 {sorted(dup)[:3]}"
    merged["target_dates"] += s["target_dates"]
    for k in by_date:
        merged[k].update(s[k])
    for k in lists:
        merged[k] += s[k]
    for k, v in s["tbl_checks"].items():
        merged["tbl_checks"][k] = merged["tbl_checks"].get(k, 0) + v if isinstance(v, (int, float)) else v
    tmpl |= set(s.get("template_timestamps_filtered", []))
merged["target_dates"].sort()
merged["template_timestamps_filtered"] = sorted(tmpl)

ids = [d["doc_id"] for d in merged["llm_docs"]]
assert len(ids) == len(set(ids)), "llm_docs 에 같은 doc_id 가 두 번 있음"
in_llm = set(ids)
# 토막 경계에서 빠진 문서가 다른 토막에서 살아났는지
lost = [e for e in merged["excluded_docs"] if e.get("reason") == "outside_target_dates"
        and e["doc_id"] not in in_llm and merged["target_dates"][0] <= str(e.get("usable_session")) <= merged["target_dates"][-1]]
merged["excluded_docs"] = [e for e in merged["excluded_docs"]
                           if not (e.get("reason") == "outside_target_dates" and e["doc_id"] in in_llm)]

out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "prepared_state.json").write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
packet = [{"doc_id": d["doc_id"], "date": d["usable_session"], "broker": d["broker"], "title": d["title"], "llm_text": d["llm_text"]}
          for d in merged["llm_docs"]]
(out_dir / "llm_input_packet.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2), encoding="utf-8")
td = merged["target_dates"]
print(f"토막 {len(states)}개 → 거래일 {len(td)} ({td[0]} ~ {td[-1]}), 채점 대상 {len(ids)}건, 경계에서 잃은 문서 {len(lost)}건")
for e in lost[:10]:
    print("  잃음:", e["doc_id"], e["doc_date"], "→", e.get("usable_session"), e["title"][:40])

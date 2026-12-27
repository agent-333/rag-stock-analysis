"""KOSPI 리포트 AI 채점을 여러 줄기로 동시에 돌린다 (구독 Claude CLI, opus = Opus 5.5, effort medium).

사용: python kospi_score_driver.py <prepared_state.json> <cache_root> <workers>
- 문서를 doc_id 해시로 workers 개 묶음에 나눠, 묶음마다 pipeline.llm_scorer.score_via_claude_cli 를 그대로 부른다.
  (채점 규칙·프롬프트·캐시 열쇠는 파이프라인과 같다. 이 파일은 동시에 돌리는 일만 한다)
- 캐시는 <cache_root>/w{i}/cache_*.json. 이미 있는 문서는 건너뛴다(이어하기).
- 끝난 뒤 <cache_root>/w*/cache_*.json 을 한 폴더에 모아 `pipeline.cli build --llm-mode claude-cli` 를 돌리면 전부 캐시에서 읽는다.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pipeline.llm_scorer import score_via_claude_cli

state, root, workers = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
docs = json.loads(state.read_text(encoding="utf-8"))["llm_docs"]
shards: list[list[dict]] = [[] for _ in range(workers)]
for d in docs:
    shards[int(hashlib.sha1(str(d["doc_id"]).encode()).hexdigest(), 16) % workers].append(d)
print(f"문서 {len(docs)}건, 동시 {workers}줄기", flush=True)
t0 = time.time()


def run(i: int) -> int:
    if not shards[i]:
        return 0
    try:
        score_via_claude_cli(shards[i], cache_dir=root / f"w{i}", model="opus", n_runs=1)
    except Exception as e:  # 한 줄기가 죽어도 나머지는 계속
        print(f"[w{i}] 오류 {type(e).__name__}: {str(e)[:200]}", flush=True)
    return len(shards[i])


with ThreadPoolExecutor(max_workers=workers) as ex:
    list(ex.map(run, range(workers)))
n = sum(1 for _ in root.glob("w*/cache_*.json"))
print(f"끝. 캐시 파일 {n}개, {round((time.time() - t0) / 60, 1)}분", flush=True)

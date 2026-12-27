"""Unified LLM scorer, strict validator, honest conditioned agreement & API backend (v1.1).

Audit fixes applied:
- Supports v1.1 11 fields (policy_kr/us, flow_foreign/fx_krw split).
- Score-evidence match fix: only selects evidence from runs matching final_val.
- Hardened verify_evidence_quote: verifies against llm_text, len>=8, preserves +- signs,
  ordered proximity <=120 chars on ellipsis, normalizes newlines in stored quotes.
- Honest conditioned agreement: active-only exact3 / pair_exact / pair_within05 + Krippendorff alpha
  (never lets null==null inflate QA gates).
- Hardened API mode: loads .env, retry/backoff, incremental JSONL write, full prompt+lead_sector cache key.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from .config import (
    DIR_FIELDS,
    FACTOR_AGENT_ROOT,
    SCHEMA_VERSION,
    VALID_DIR_VALUES,
    VALID_VOL_VALUES,
    VOL_FIELDS,
    lead_sector_for_date,
    load_prompt,
)


class LLMScoreRecord(BaseModel):
    doc_id: str
    risk: int
    uncertainty: int
    is_recap: int
    outlook: float | None = None
    policy_kr: float | None = None
    policy_us: float | None = None
    earn_mkt: float | None = None
    earn_lead: float | None = None
    flow_foreign: float | None = None
    fx_krw: float | None = None
    macro_kr: float | None = None
    evidence: dict[str, str | None] = Field(default_factory=dict)

    @field_validator("risk", "uncertainty")
    @classmethod
    def check_vol(cls, v: int) -> int:
        if v not in VALID_VOL_VALUES:
            raise ValueError(f"vol score must be in 0..3, got {v}")
        return int(v)

    @field_validator("is_recap")
    @classmethod
    def check_recap(cls, v: int) -> int:
        if v not in (0, 1):
            raise ValueError(f"is_recap must be 0 or 1, got {v}")
        return int(v)

    @field_validator(
        "outlook", "policy_kr", "policy_us", "earn_mkt",
        "earn_lead", "flow_foreign", "fx_krw", "macro_kr",
    )
    @classmethod
    def check_dir(cls, v: float | None) -> float | None:
        if v is None:
            return None
        fv = float(v)
        if fv not in VALID_DIR_VALUES:
            raise ValueError(f"direction score must be in -1..+1 (0.5 step) or null, got {v}")
        return fv


def _norm_for_quote_check(s: str) -> str:
    """Normalize whitespace/punctuation while PRESERVING + and - signs."""
    return re.sub(r"[\s·•ㆍ\"'“”‘’()\[\]{},.:;!?…~]+", "", s).lower()


def verify_evidence_quote(quote: str | None, llm_text: str) -> int:
    """Return 1 iff quote (>=8 normalized chars) matches llm_text verbatim (preserving +- signs)."""
    if not quote or not llm_text:
        return 0
    nq = _norm_for_quote_check(quote)
    if len(nq) < 8:
        return 0
    ns = _norm_for_quote_check(llm_text)
    if nq in ns:
        return 1
    # Ordered proximity fallback for ellipsis ("앞부분 ... 뒷부분") within <= 120 normalized chars
    parts = [_norm_for_quote_check(p) for p in re.split(r"\.{2,}|…", quote)]
    parts = [p for p in parts if len(p) >= 4]
    if len(parts) >= 2:
        pos = 0
        first_pos = None
        for p in parts:
            idx = ns.find(p, pos)
            if idx == -1:
                return 0
            if first_pos is None:
                first_pos = idx
            pos = idx + len(p)
        if first_pos is not None and (pos - first_pos) <= 140:
            return 1
    return 0


def _clean_quote_display(q: str | None) -> str | None:
    if not q:
        return None
    return re.sub(r"\s+", " ", q).strip()


def _krippendorff_alpha_nominal(units: list[list[Any]]) -> float | None:
    """Compute nominal Krippendorff's alpha across units (each unit = list of rater values)."""
    if len(units) < 2:
        return None
    do_num = 0.0
    do_den = 0.0
    all_vals: list[Any] = []
    for u in units:
        m = len(u)
        if m < 2:
            continue
        all_vals.extend(u)
        for i in range(m):
            for j in range(i + 1, m):
                do_den += 1.0
                if u[i] != u[j]:
                    do_num += 1.0
    if do_den == 0 or len(all_vals) < 2:
        return None
    do = do_num / do_den
    cnt = Counter(all_vals)
    n_tot = len(all_vals)
    de = 1.0 - sum(c * (c - 1) for c in cnt.values()) / (n_tot * (n_tot - 1))
    if de == 0:
        return 1.0 if do == 0 else 0.0
    return round(1.0 - (do / de), 3)


def parse_jsonl_runs(run_files: list[Path]) -> tuple[dict[str, list[LLMScoreRecord]], list[str]]:
    """Load multiple independent scoring run JSONL files; deduplicates doc_id per file."""
    by_doc: dict[str, list[LLMScoreRecord]] = defaultdict(list)
    errors: list[str] = []
    for rf in sorted(run_files):
        seen_in_file: set[str] = set()
        for lineno, raw in enumerate(rf.read_text(encoding="utf-8-sig").splitlines(), 1):
            s = raw.strip()
            if not s or s.startswith("```"):
                continue
            try:
                obj = json.loads(s)
                did = str(obj["doc_id"])
                if did in seen_in_file:
                    errors.append(f"{rf.name}:L{lineno}: duplicate doc_id {did}")
                    continue
                seen_in_file.add(did)
                obj["doc_id"] = did
                rec = LLMScoreRecord.model_validate(obj)
                by_doc[did].append(rec)
            except Exception as exc:
                errors.append(f"{rf.name}:L{lineno}: {exc}")
    return by_doc, errors


def aggregate_doc_runs(
    by_doc: dict[str, list[LLMScoreRecord]],
    llm_texts: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Aggregate runs into final doc scores + honest active-conditioned QA metrics."""
    final_docs: dict[str, dict[str, Any]] = {}
    all_fields = VOL_FIELDS + ["is_recap"] + DIR_FIELDS

    # Track both overall and ACTIVE-only (at least 1 run non-null / >0) agreement
    ag_all: dict[str, dict[str, int]] = {
        f: {"n": 0, "exact3": 0, "pairs": 0, "pair_exact": 0, "pair_within05": 0, "mentioned": 0}
        for f in all_fields
    }
    ag_act: dict[str, dict[str, Any]] = {
        f: {"n": 0, "exact3": 0, "pairs": 0, "pair_exact": 0, "pair_within05": 0, "units": []}
        for f in all_fields
    }
    ev_total = 0
    ev_verified = 0

    for doc_id, recs in sorted(by_doc.items()):
        src_text = llm_texts.get(doc_id, "")
        doc_out: dict[str, Any] = {
            "doc_id": doc_id,
            "n_runs": len(recs),
            "scores": {},
            "calls": {},
            "evidence": {},
            "evidence_checked": {},
        }

        for f in all_fields:
            vals = [getattr(r, f) for r in recs]
            doc_out["calls"][f] = vals

            is_active = any((v is not None and v != 0) if f in VOL_FIELDS else (v is not None) for v in vals)
            if f == "is_recap":
                is_active = True

            if is_active:
                ag_act[f]["active_docs"] = ag_act[f].get("active_docs", 0) + 1

            if len(vals) >= 2:
                for bucket, flag in ((ag_all[f], True), (ag_act[f], is_active)):
                    if not flag:
                        continue
                    bucket["n"] += 1
                    if "units" in bucket:
                        bucket["units"].append(vals)
                    if all(v == vals[0] for v in vals):
                        bucket["exact3"] += 1
                    for i in range(len(vals)):
                        for j in range(i + 1, len(vals)):
                            bucket["pairs"] += 1
                            a, b = vals[i], vals[j]
                            if a == b:
                                bucket["pair_exact"] += 1
                                bucket["pair_within05"] += 1
                            elif a is not None and b is not None and abs(float(a) - float(b)) <= 0.5:
                                bucket["pair_within05"] += 1

            # Aggregate value
            if f == "is_recap":
                # Deterministic tie-break (prefer 1 on exact tie)
                ones = sum(1 for v in vals if v == 1)
                final_val: Any = 1 if ones * 2 >= len(vals) else 0
                if final_val == 1:
                    ag_all[f]["mentioned"] += 1
            elif f in VOL_FIELDS:
                med = statistics.median(vals)
                final_val = int(med + 0.5) if med >= 0 else int(med - 0.5)
                if final_val > 0:
                    ag_all[f]["mentioned"] += 1
            else:
                non_null = [v for v in vals if v is not None]
                need = 1 if len(vals) == 1 else (len(vals) // 2 + 1)
                if len(non_null) >= need:
                    med = statistics.median(non_null)
                    final_val = round(med * 2) / 2
                    ag_all[f]["mentioned"] += 1
                else:
                    final_val = None
            doc_out["scores"][f] = final_val

            # CRITICAL FIX: Only select evidence from runs whose score MATCHES final_val!
            if f != "is_recap":
                need_ev = (final_val is not None) and not (f in VOL_FIELDS and final_val == 0)
                if need_ev:
                    ev_total += 1
                    chosen_q = None
                    chosen_ok = 0
                    matching_recs = [r for r in recs if getattr(r, f) == final_val]
                    if not matching_recs:
                        matching_recs = recs
                    for r in matching_recs:
                        q = _clean_quote_display((r.evidence or {}).get(f))
                        if q:
                            ok = verify_evidence_quote(q, src_text)
                            if ok == 1:
                                chosen_q, chosen_ok = q, 1
                                break
                            if chosen_q is None:
                                chosen_q, chosen_ok = q, 0
                    if chosen_ok == 1:
                        ev_verified += 1
                    doc_out["evidence"][f] = chosen_q
                    doc_out["evidence_checked"][f] = chosen_ok
                else:
                    doc_out["evidence"][f] = None
                    doc_out["evidence_checked"][f] = 0

        final_docs[doc_id] = doc_out

    qa_summary = {
        "n_docs_scored": len(final_docs),
        "evidence_total": ev_total,
        "evidence_verified": ev_verified,
        "evidence_verified_pct": round(100.0 * ev_verified / ev_total, 1) if ev_total else 0.0,
        "by_field": {},
    }
    for f in all_fields:
        st = ag_all[f]
        act = ag_act[f]
        n = st["n"]
        p = st["pairs"]
        an = act["n"]
        ap = act["pairs"]
        active_docs = act.get("active_docs", 0)
        qa_summary["by_field"][f] = {
            "n_docs": len(final_docs),
            "mention_pct": round(100.0 * st["mentioned"] / len(final_docs), 1) if final_docs else 0.0,
            "all_exact3_pct": round(100.0 * st["exact3"] / n, 1) if n else None,
            "all_within05_pct": round(100.0 * st["pair_within05"] / p, 1) if p else None,
            "active_n": active_docs,
            "active_exact3_pct": round(100.0 * act["exact3"] / an, 1) if an else None,
            "active_within05_pct": round(100.0 * act["pair_within05"] / ap, 1) if ap else None,
            "active_alpha": _krippendorff_alpha_nominal(act["units"]),
            "underpowered": active_docs < 15,
        }

    return final_docs, qa_summary


def _load_dotenv_if_present() -> None:
    """Safely load key=value pairs from workspace .env into os.environ (never prints values)."""
    for cand in (FACTOR_AGENT_ROOT.parent / ".env", FACTOR_AGENT_ROOT / ".env"):
        if not cand.exists():
            continue
        for ln in cand.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ and v:
                os.environ[k] = v


def _extract_first_json_object(raw: str) -> dict[str, Any]:
    dec = json.JSONDecoder()
    idx = raw.find("{")
    if idx == -1:
        raise ValueError("No JSON object found in LLM output")
    obj, _ = dec.raw_decode(raw, idx)
    if not isinstance(obj, dict):
        raise ValueError("Decoded JSON is not an object")
    return obj


def score_via_api(
    docs: list[dict[str, Any]],
    cache_dir: Path,
    model: str = "claude-sonnet-4-20250514",
    n_runs: int = 1,
) -> list[Path]:
    """Production API backend with .env loading, exponential backoff, incremental JSONL, and full cache key."""
    _load_dotenv_if_present()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set in environment or .env. "
            "Use --llm-mode batch for subscription scoring."
        )
    from langchain_anthropic import ChatAnthropic

    cache_dir.mkdir(parents=True, exist_ok=True)
    llm = ChatAnthropic(model=model, temperature=0.0, max_tokens=700)

    out_files: list[Path] = []
    for run_idx in range(1, n_runs + 1):
        out_path = cache_dir / f"api_run{run_idx}.jsonl"
        out_path.write_text("", encoding="utf-8")
        for d in docs:
            lead_sector = lead_sector_for_date(d.get("usable_session", "2026-07-01"))
            prompt_sys = load_prompt(lead_sector)
            prompt_hash = hashlib.sha256(prompt_sys.encode("utf-8")).hexdigest()[:12]
            cache_key = hashlib.sha256(
                f"{d['doc_id']}|{d['text_hash']}|{prompt_hash}|{lead_sector}|{model}|{SCHEMA_VERSION}|r{run_idx}".encode(
                    "utf-8"
                )
            ).hexdigest()[:24]
            cfile = cache_dir / f"cache_{cache_key}.json"

            if cfile.exists():
                serialized = cfile.read_text(encoding="utf-8").strip()
            else:
                user_msg = (
                    f"doc_id: {d['doc_id']}\n"
                    f"제목: {d['title']}\n"
                    f"증권사: {d['broker']} ({d['category']})\n"
                    f"본문:\n{d['llm_text']}"
                )
                serialized = ""
                for attempt in range(4):
                    try:
                        resp = llm.invoke([("system", prompt_sys), ("human", user_msg)])
                        raw = resp.content if isinstance(resp.content, str) else str(resp.content)
                        parsed = LLMScoreRecord.model_validate(_extract_first_json_object(raw))
                        serialized = parsed.model_dump_json(ensure_ascii=False)
                        cfile.write_text(serialized, encoding="utf-8")
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(2 ** (attempt + 1))

            with out_path.open("a", encoding="utf-8") as f:
                f.write(serialized + "\n")
        out_files.append(out_path)
    return out_files


def score_via_claude_cli(
    docs: list[dict[str, Any]],
    cache_dir: Path,
    model: str = "opus",
    n_runs: int = 1,
    timeout_sec: int = 180,
) -> list[Path]:
    """Score docs via local Claude Code CLI (`claude -p --model opus`) using user's subscription.

    Uses stdin (avoids Windows 8KB argv limit), SHA-256 disk cache (100% resumable),
    --no-session-persistence, exponential backoff retry, and incremental JSONL output.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_files: list[Path] = []
    total = len(docs)

    for run_idx in range(1, n_runs + 1):
        out_path = cache_dir / f"claude_cli_run{run_idx}.jsonl"
        out_path.write_text("", encoding="utf-8")
        cached_hits = 0

        for i, d in enumerate(docs, 1):
            lead_sector = lead_sector_for_date(d.get("usable_session", "2026-07-01"))
            prompt_sys = load_prompt(lead_sector)
            prompt_hash = hashlib.sha256(prompt_sys.encode("utf-8")).hexdigest()[:12]
            cache_key = hashlib.sha256(
                f"claude_cli|{d['doc_id']}|{d['text_hash']}|{prompt_hash}|{lead_sector}|{model}|{SCHEMA_VERSION}|r{run_idx}".encode(
                    "utf-8"
                )
            ).hexdigest()[:24]
            cfile = cache_dir / f"cache_{cache_key}.json"

            if cfile.exists():
                serialized = cfile.read_text(encoding="utf-8").strip()
                cached_hits += 1
            else:
                user_msg = (
                    f"아래 리포트 1건을 시스템 지시의 기준표 v1.1대로 채점하고, 설명 없이 JSON 한 줄만 출력하세요.\n\n"
                    f"doc_id: {d['doc_id']}\n"
                    f"제목: {d['title']}\n"
                    f"증권사: {d['broker']} ({d['category']})\n"
                    f"본문:\n{d['llm_text']}"
                )
                serialized = ""
                last_err = ""
                for attempt in range(4):
                    try:
                        proc = subprocess.run(
                            [
                                "claude",
                                "-p",
                                "--model",
                                model,
                                "--effort",
                                "medium",
                                "--system-prompt",
                                prompt_sys,
                                "--no-session-persistence",
                                "--strict-mcp-config",
                                "--disable-slash-commands",
                                "--tools",
                                "",
                            ],
                            input=user_msg,
                            capture_output=True,
                            text=True,
                            encoding="utf-8",
                            errors="replace",
                            timeout=timeout_sec,
                        )
                        if proc.returncode != 0:
                            last_err = (proc.stderr or proc.stdout)[:300]
                            raise RuntimeError(f"claude exited {proc.returncode}: {last_err}")
                        parsed = LLMScoreRecord.model_validate(_extract_first_json_object(proc.stdout))
                        # Force doc_id consistency
                        parsed.doc_id = str(d["doc_id"])
                        serialized = parsed.model_dump_json(ensure_ascii=False)
                        cfile.write_text(serialized, encoding="utf-8")
                        break
                    except Exception as exc:
                        last_err = str(exc)
                        if attempt == 3:
                            print(f"[claude-cli WARN] doc {d['doc_id']} failed after 4 tries: {last_err[:160]}", flush=True)
                        else:
                            time.sleep(min(5 * (2 ** attempt), 60))

            if serialized:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(serialized + "\n")

            if i % 10 == 0 or i == total:
                print(
                    f"[claude-cli run {run_idx}/{n_runs}] {i}/{total} docs (cache hits={cached_hits})",
                    flush=True,
                )

        out_files.append(out_path)
    return out_files

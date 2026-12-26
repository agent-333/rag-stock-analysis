"""Unified LLM scorer, strict 10-field validator, honest active-conditioned QA & CLI/API backend (v1.1-NASDAQ)."""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from ._paths import CLAUDE_BIN
from .config import (
    DIR_FIELDS,
    FACTOR_AGENT_ROOT,
    SCHEMA_VERSION,
    VALID_DIR_VALUES,
    VALID_VOL_VALUES,
    VOL_FIELDS,
    load_prompt,
)
from .extract_tavily import normalize_unicode_en


class NasdaqLLMScoreRecord(BaseModel):
    doc_id: str
    risk: int
    uncertainty: int
    is_recap: int
    outlook_ndx: float | None = None
    fed_policy: float | None = None
    inflation_us: float | None = None
    macro_us: float | None = None
    bigtech_earn: float | None = None
    ai_capex: float | None = None
    tariff_reg: float | None = None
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
        "outlook_ndx", "fed_policy", "inflation_us", "macro_us",
        "bigtech_earn", "ai_capex", "tariff_reg",
    )
    @classmethod
    def check_dir(cls, v: float | None) -> float | None:
        if v is None:
            return None
        fv = float(v)
        if fv not in VALID_DIR_VALUES:
            raise ValueError(f"direction score must be in -1..+1 (0.5 step) or null, got {v}")
        return fv


def _norm_en_for_quote_check(s: str) -> str:
    """Unicode-normalize and strip whitespace/punctuation while STRICTLY PRESERVING + and - signs."""
    u = normalize_unicode_en(s)
    return re.sub(r"[\s·•ㆍ\"'()\[\]{},.:;!?…~/$%]+", "", u).lower()


def verify_evidence_quote_en(quote: str | None, llm_text: str) -> int:
    """Return 1 iff English quote (>=16 normalized chars, >=3 words) matches llm_text verbatim (preserving +-)."""
    if not quote or not llm_text:
        return 0
    u_quote = normalize_unicode_en(quote)
    words = re.findall(r"[A-Za-z0-9+\-]+", u_quote)
    if len(words) < 3:
        return 0
    nq = _norm_en_for_quote_check(u_quote)
    if len(nq) < 16:
        return 0
    ns = _norm_en_for_quote_check(llm_text)
    if nq in ns:
        return 1
    # Ordered proximity fallback for ellipsis ("start ... end") within <= 220 normalized chars
    parts = [_norm_en_for_quote_check(p) for p in re.split(r"\.{2,}|…", u_quote)]
    parts = [p for p in parts if len(p) >= 6]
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
        if first_pos is not None and (pos - first_pos) <= 220:
            return 1
    return 0


def _clean_quote_display(q: str | None) -> str | None:
    if not q:
        return None
    s = re.sub(r"\s+", " ", normalize_unicode_en(q)).strip()
    return s[:160] if s else None


def _krippendorff_alpha_nominal(units: list[list[Any]]) -> float | None:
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


def parse_jsonl_runs_us(run_files: list[Path]) -> tuple[dict[str, list[NasdaqLLMScoreRecord]], list[str]]:
    by_doc: dict[str, list[NasdaqLLMScoreRecord]] = defaultdict(list)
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
                rec = NasdaqLLMScoreRecord.model_validate(obj)
                by_doc[did].append(rec)
            except Exception as exc:
                errors.append(f"{rf.name}:L{lineno}: {exc}")
    return by_doc, errors


def aggregate_doc_runs_us(
    by_doc: dict[str, list[NasdaqLLMScoreRecord]],
    llm_texts: dict[str, str],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    final_docs: dict[str, dict[str, Any]] = {}
    all_fields = VOL_FIELDS + ["is_recap"] + DIR_FIELDS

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

            if f == "is_recap":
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

            # Score-evidence match rule: only pick quote from runs matching final_val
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
                            ok = verify_evidence_quote_en(q, src_text)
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


def _extract_first_json_object(raw: str) -> dict[str, Any]:
    dec = json.JSONDecoder()
    idx = raw.find("{")
    if idx == -1:
        raise ValueError("No JSON object found in LLM output")
    obj, _ = dec.raw_decode(raw, idx)
    if not isinstance(obj, dict):
        raise ValueError("Decoded JSON is not an object")
    return obj


def _load_dotenv_if_present() -> None:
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


def _locate_claude_bin() -> str:
    return CLAUDE_BIN


def score_via_claude_cli_us(
    docs: list[dict[str, Any]],
    cache_dir: Path,
    model: str = "opus",
    n_runs: int = 1,
    timeout_sec: int = 180,
    max_workers: int = 1,
) -> list[Path]:
    """Score NASDAQ docs via local Claude Code CLI (`claude -p --model opus`) with SHA-256 disk cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_sys = load_prompt()
    prompt_hash = hashlib.sha256(prompt_sys.encode("utf-8")).hexdigest()[:12]
    claude_bin = _locate_claude_bin()

    out_files: list[Path] = []
    total = len(docs)

    def _score_one(d: dict[str, Any], run_idx: int) -> tuple[str, str, bool]:
        cache_key = hashlib.sha256(
            f"claude_cli_us|{d['doc_id']}|{d['text_hash']}|{prompt_hash}|{model}|{SCHEMA_VERSION}|r{run_idx}".encode(
                "utf-8"
            )
        ).hexdigest()[:24]
        cfile = cache_dir / f"cache_{cache_key}.json"
        if cfile.exists():
            return str(d["doc_id"]), cfile.read_text(encoding="utf-8").strip(), True

        user_msg = (
            f"Score the following document using Rubric v1.1-NASDAQ. Output ONLY one single JSON line.\n\n"
            f"doc_id: {d['doc_id']}\n"
            f"title: {d['title']}\n"
            f"publisher: {d['publisher']} (query: {d['query_id']})\n"
            f"text:\n{d['llm_text']}"
        )
        serialized = ""
        last_err = ""
        for attempt in range(4):
            try:
                proc = subprocess.run(
                    [
                        claude_bin,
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
                parsed = NasdaqLLMScoreRecord.model_validate(_extract_first_json_object(proc.stdout))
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
        return str(d["doc_id"]), serialized, False

    for run_idx in range(1, n_runs + 1):
        out_path = cache_dir / f"claude_cli_run{run_idx}.jsonl"
        results_by_id: dict[str, str] = {}
        cached_hits = 0
        done_cnt = 0

        if max_workers <= 1:
            for d in docs:
                did, ser, was_cached = _score_one(d, run_idx)
                done_cnt += 1
                if was_cached:
                    cached_hits += 1
                if ser:
                    results_by_id[did] = ser
                if done_cnt % 10 == 0 or done_cnt == total:
                    print(
                        f"[claude-cli run {run_idx}/{n_runs}] {done_cnt}/{total} docs (cache hits={cached_hits})",
                        flush=True,
                    )
        else:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                futs = [pool.submit(_score_one, d, run_idx) for d in docs]
                for fut in as_completed(futs):
                    did, ser, was_cached = fut.result()
                    done_cnt += 1
                    if was_cached:
                        cached_hits += 1
                    if ser:
                        results_by_id[did] = ser
                    if done_cnt % 10 == 0 or done_cnt == total:
                        print(
                            f"[claude-cli run {run_idx}/{n_runs}] {done_cnt}/{total} docs (cache hits={cached_hits})",
                            flush=True,
                        )

        with out_path.open("w", encoding="utf-8") as f:
            for d in docs:
                ser = results_by_id.get(str(d["doc_id"]))
                if ser:
                    f.write(ser + "\n")
        out_files.append(out_path)
    return out_files


def score_via_api_us(
    docs: list[dict[str, Any]],
    cache_dir: Path,
    model: str = "claude-sonnet-4-20250514",
    n_runs: int = 1,
) -> list[Path]:
    _load_dotenv_if_present()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not set. Use --llm-mode claude-cli or batch.")
    from langchain_anthropic import ChatAnthropic

    cache_dir.mkdir(parents=True, exist_ok=True)
    prompt_sys = load_prompt()
    prompt_hash = hashlib.sha256(prompt_sys.encode("utf-8")).hexdigest()[:12]
    llm = ChatAnthropic(model=model, temperature=0.0, max_tokens=800)

    out_files: list[Path] = []
    for run_idx in range(1, n_runs + 1):
        out_path = cache_dir / f"api_run{run_idx}.jsonl"
        out_path.write_text("", encoding="utf-8")
        for d in docs:
            cache_key = hashlib.sha256(
                f"api_us|{d['doc_id']}|{d['text_hash']}|{prompt_hash}|{model}|{SCHEMA_VERSION}|r{run_idx}".encode(
                    "utf-8"
                )
            ).hexdigest()[:24]
            cfile = cache_dir / f"cache_{cache_key}.json"
            if cfile.exists():
                serialized = cfile.read_text(encoding="utf-8").strip()
            else:
                user_msg = (
                    f"doc_id: {d['doc_id']}\n"
                    f"title: {d['title']}\n"
                    f"publisher: {d['publisher']} (query: {d['query_id']})\n"
                    f"text:\n{d['llm_text']}"
                )
                serialized = ""
                for attempt in range(4):
                    try:
                        resp = llm.invoke([("system", prompt_sys), ("human", user_msg)])
                        raw = resp.content if isinstance(resp.content, str) else str(resp.content)
                        parsed = NasdaqLLMScoreRecord.model_validate(_extract_first_json_object(raw))
                        parsed.doc_id = str(d["doc_id"])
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

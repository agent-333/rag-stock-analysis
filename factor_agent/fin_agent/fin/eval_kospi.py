"""KOSPI 시장 어댑터: 검증된 블록 5종 + 3년 재무제표(fin_fs_3y_v1) + 회사 사실표 → MarketSnapshot.

워크스페이스 내 산출물만 읽기 전용으로 로드하며, 기준일(as_of, 장 전 09:00 KST)
이전 공시·시세만 엄격히 사용해 미래 정보 누수를 차단한다.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from fin._paths import OUTPUTS_DIR
from typing import Any

from fin.eval_schema import AxisName, KeyCompany, MarketSnapshot

ROOT = Path(__file__).resolve().parent.parent
YONGJU_DIR = OUTPUTS_DIR / "fin_v1" / "yongju"
FACTS_PATH = OUTPUTS_DIR / "fin_v1" / "facts" / "fin_facts_company_2026.json"
FS_3Y_HEAD_PATH = OUTPUTS_DIR / "fin_fs_3y_v1" / "daily_kospi_fin_head.json"

BLOCK_FILES = {
    "idx": "fin_idx_kospi_daily.json",
    "dis": "fin_dis_kospi_daily.json",
    "fwd": "fin_fwd_kospi_daily.json",
    "ern": "fin_ern_kospi_daily.json",
    "fct": "fin_fct_kospi_daily.json",
}
TOP2_CODES = {"005930", "000660"}
EXCLUDED_OP = {"402340"}  # SK스퀘어
EXCLUDED_NI = {"402340", "034730"}  # SK스퀘어, SK


@functools.lru_cache(maxsize=4)
def _load_kospi_store(
    yongju_dir: str = str(YONGJU_DIR),
    facts_path: str = str(FACTS_PATH),
    fs3y_path: str = str(FS_3Y_HEAD_PATH),
) -> dict[str, Any]:
    ydir = Path(yongju_dir)
    blocks: dict[str, dict[str, dict[str, Any]]] = {}
    asof_by_date: dict[str, str] = {}
    for key, fname in BLOCK_FILES.items():
        raw = json.loads((ydir / fname).read_text(encoding="utf-8"))
        by_d = {}
        for row in raw["rows"]:
            by_d[row["date"]] = row["values"]
            asof_by_date.setdefault(row["date"], row["asof"])
        blocks[key] = by_d

    dis_events_path = ydir / "fin_dis_events.json"
    dis_events = json.loads(dis_events_path.read_text(encoding="utf-8")) if dis_events_path.exists() else []

    fpath = Path(facts_path)
    company_facts = json.loads(fpath.read_text(encoding="utf-8"))["rows"] if fpath.exists() else []

    fs3y_by_date: dict[str, dict[str, Any]] = {}
    f3p = Path(fs3y_path)
    if f3p.exists():
        fs3y_raw = json.loads(f3p.read_text(encoding="utf-8"))
        for row in fs3y_raw.get("rows", []):
            fs3y_by_date[row["date"]] = row

    return {
        "blocks": blocks,
        "asof_by_date": asof_by_date,
        "dis_events": dis_events,
        "company_facts": company_facts,
        "fs3y_by_date": fs3y_by_date,
    }


def available_kospi_dates(yongju_dir: Path = YONGJU_DIR) -> list[str]:
    store = _load_kospi_store(str(yongju_dir))
    return sorted(store["blocks"]["ern"].keys())


def _season_quarter_for_date(date_iso: str) -> str:
    y, m, _ = (int(p) for p in date_iso.split("-"))
    if m <= 3:
        return f"{y - 1}Q4"
    if m <= 6:
        return f"{y}Q1"
    if m <= 9:
        return f"{y}Q2"
    return f"{y}Q3"


def _select_key_companies(
    date_iso: str,
    cur_quarter: str,
    company_facts: list[dict[str, Any]],
    dis_events: list[dict[str, Any]],
    split_share: float | None,
) -> list[KeyCompany]:
    """시점(rcept_dt < date) 이전에 접수된 현재 시즌 공시에서 대표 기업 3~5곳을 자동 선정한다."""
    ymd = date_iso.replace("-", "")

    # 시총 비중(발표 전 기준, 미래 누수 차단: event["date"] < date_iso)
    cap_by_code: dict[str, float] = {}
    for ev in dis_events:
        if ev.get("date", "9999-99-99") < date_iso and ev.get("cap_share") is not None:
            cap_by_code[ev["code"]] = float(ev["cap_share"])

    # 현재 시즌 기준 회사별 최신 잠정 공시 (rcept_dt < ymd)
    latest: dict[str, dict[str, Any]] = {}
    for row in company_facts:
        if row.get("quarter") != cur_quarter:
            continue
        rdt = str(row.get("rcept_dt", ""))
        if not rdt or rdt >= ymd:
            continue
        if not row.get("period_ok", True):
            continue
        code = row["code"]
        prev = latest.get(code)
        if prev is None or rdt >= str(prev.get("rcept_dt", "")):
            latest[code] = row

    picked: list[KeyCompany] = []
    used: set[str] = set()

    def _to_key(row: dict[str, Any], role: str, note: str = "") -> KeyCompany:
        return KeyCompany(
            code=row["code"],
            name=row["name"],
            role=role,
            quarter=row.get("quarter"),
            rcept_no=row.get("rcept_no"),
            op_dir=row.get("op_dir"),
            op_yoy=row.get("op_yoy"),
            ni_dir=row.get("ni_dir"),
            ni_yoy=row.get("ni_yoy"),
            rev_yoy=row.get("rev_yoy"),
            margin_chg_pp=row.get("margin_chg_pp"),
            cap_share=cap_by_code.get(row["code"]),
            note=note,
        )

    def _cap(r: dict[str, Any]) -> float:
        return cap_by_code.get(r["code"], 0.0)

    # 1) 영업↑ 순이익↓ 갈림 대형주 (갈림 비중 >= 10%일 때 최대 2곳)
    if split_share is not None and split_share >= 0.10:
        splits = [
            r for r in latest.values()
            if r.get("split") == "영업↑순이익↓"
            and r["code"] not in TOP2_CODES
            and r["code"] not in EXCLUDED_NI
        ]
        splits.sort(key=_cap, reverse=True)
        for r in splits[:2]:
            picked.append(_to_key(r, "영업↑순이익↓", "본업 영업이익은 개선됐으나 순이익이 감소한 대형주"))
            used.add(r["code"])

    # 2) 빅2 제외 영업이익 증가 기여 대형주 (최대 2곳)
    gainers = [
        r for r in latest.values()
        if r.get("op_dir") in ("증가", "흑자전환")
        and r["code"] not in TOP2_CODES
        and r["code"] not in EXCLUDED_OP
        and r["code"] not in used
    ]
    gainers.sort(key=lambda r: _cap(r) * (1.0 + max(0.0, min(3.0, r.get("op_yoy") or 0.0))), reverse=True)
    for r in gainers[:2]:
        picked.append(_to_key(r, "기여상위", "상위 2사 제외 영업이익 증가 기여 대형주"))
        used.add(r["code"])

    # 3) 빅2 제외 영업이익 부진 대형주 (최대 1곳)
    laggards = [
        r for r in latest.values()
        if r.get("op_dir") in ("감소", "적자전환", "적자확대")
        and r["code"] not in TOP2_CODES
        and r["code"] not in EXCLUDED_OP
        and r["code"] not in used
    ]
    laggards.sort(key=_cap, reverse=True)
    for r in laggards[:1]:
        picked.append(_to_key(r, "부진상위", "상위 2사 제외 영업이익 감소·적자 대형주"))
        used.add(r["code"])

    # 4) 빅2(삼성전자·SK하이닉스)가 현재 시즌에 이미 발표했으면 참고 1곳 추가 (총 5곳 이내)
    if len(picked) < 5:
        top2 = [r for r in latest.values() if r["code"] in TOP2_CODES and r["code"] not in used]
        top2.sort(key=lambda r: str(r.get("rcept_dt", "")), reverse=True)
        for r in top2[: max(0, 5 - len(picked))]:
            picked.append(_to_key(r, "빅2발표", "전체 합계 쏠림 요인(상위 2사 제외 계산에서는 배제)"))
            used.add(r["code"])

    return picked[:5]


def build_kospi_snapshot(
    as_of: str,
    *,
    yongju_dir: Path = YONGJU_DIR,
    facts_path: Path = FACTS_PATH,
    fs3y_path: Path = FS_3Y_HEAD_PATH,
) -> MarketSnapshot:
    """기준일(as_of: YYYY-MM-DD, 장 전 09:00 KST)의 KOSPI MarketSnapshot을 조립한다."""
    store = _load_kospi_store(str(yongju_dir), str(facts_path), str(fs3y_path))
    blocks = store["blocks"]
    if as_of not in blocks["ern"]:
        avail = sorted(blocks["ern"].keys())
        raise ValueError(
            f"KOSPI 기준일 {as_of!r}은 2026년 거래일이 아닙니다 (가능 범위: {avail[0]} ~ {avail[-1]}, 총 {len(avail)}일)"
        )

    idx = blocks["idx"].get(as_of, {})
    dis = blocks["dis"].get(as_of, {})
    fwd = blocks["fwd"].get(as_of, {})
    ern = blocks["ern"].get(as_of, {})
    fct = blocks["fct"].get(as_of, {})
    fs3y = store["fs3y_by_date"].get(as_of, {})
    asof_date = store["asof_by_date"][as_of]

    cur_quarter = _season_quarter_for_date(as_of)
    cov_ex2 = fct.get("fin_fct_cov_ex2")
    cov_ni_ex2 = fct.get("fin_fct_cov_ni_ex2")
    op_ex2 = ern.get("fin_ern_op_yoy_ex2")
    ni_ex2 = fct.get("fin_fct_ni_yoy_ex2")

    # 시즌 단계 및 강제 null 축 판정
    forced_null: list[AxisName] = []
    if cov_ex2 is None or cov_ex2 < 0.10 or op_ex2 is None:
        season_stage = "early"
        forced_null.append("earnings")
    elif cov_ex2 < 0.90:
        season_stage = "mid"
    else:
        season_stage = "final"

    if (cov_ni_ex2 is None or cov_ni_ex2 < 0.10 or ni_ex2 is None) and "quality" not in forced_null:
        forced_null.append("quality")
    if fwd.get("fin_fwd_rev_1m") is None:
        forced_null.append("forward")
    if idx.get("fin_idx_pbr_pctl_250d") is None:
        forced_null.append("valuation")

    stage_ko = {"early": "시즌 초반(집계 대기)", "mid": "시즌 진행 중", "final": "시즌 말(확정 구간)"}[season_stage]
    season_label = f"{cur_quarter} {stage_ko}"

    margin_chg_raw = fct.get("fin_fct_margin_chg_ex2")
    margin_chg_pp = round(margin_chg_raw * 100.0, 2) if margin_chg_raw is not None else None

    axis_metrics: dict[str, dict[str, Any]] = {
        "earnings": {
            "op_yoy_all": ern.get("fin_ern_op_yoy_all"),
            "op_yoy_ex_top": op_ex2,
            "op_yoy_ex_top_chg": ern.get("fin_ern_op_yoy_ex2_chg"),
            "improved_ex_top": ern.get("fin_ern_improved_ex2"),
            "prev_op_yoy_all": ern.get("fin_ern_prev_op_yoy_all"),
            "prev_op_yoy_ex_top": ern.get("fin_ern_prev_op_yoy_ex2"),
            "fs3y_opm": fs3y.get("fin_opm"),
            "fs3y_ebitda_margin": fs3y.get("fin_ebitda_margin"),
        },
        "quality": {
            "ni_yoy_ex_top": ni_ex2,
            "ni_op_gap_ex_top": fct.get("fin_fct_ni_op_gap_ex2"),
            "ni_up_ex_top": fct.get("fin_fct_ni_up_ex2"),
            "split_up_dn_ex_top": fct.get("fin_fct_split_up_dn_ex2"),
            "split_dn_up_ex_top": fct.get("fin_fct_split_dn_up_ex2"),
            "loss_ex_top": fct.get("fin_fct_loss_ex2"),
            "rev_yoy_ex_top": fct.get("fin_fct_rev_yoy_ex2"),
            "margin_chg_pp": margin_chg_pp,
            "fs3y_ocf_to_ni": fs3y.get("fin_ocf_to_ni"),
            "fs3y_fcf_margin": fs3y.get("fin_fcf_margin"),
            "fs3y_accruals_ratio": fs3y.get("fin_accruals_ratio"),
            "fs3y_debt_to_equity": fs3y.get("fin_debt_to_equity"),
            "fs3y_current_ratio": fs3y.get("fin_current_ratio"),
        },
        "forward": {
            "rev_1w": fwd.get("fin_fwd_rev_1w"),
            "rev_1m": fwd.get("fin_fwd_rev_1m"),
            "rev_3m": fwd.get("fin_fwd_rev_3m"),
            "rev_1w_chg": fwd.get("fin_fwd_rev_1w_chg"),
            "rev_ann3d": fwd.get("fin_fwd_rev_ann3d"),
            "age_days": fwd.get("fin_fwd_age"),
            "new_report": fwd.get("fin_fwd_new"),
        },
        "confidence": {
            "cov_ex_top": cov_ex2,
            "cov_ni_ex_top": cov_ni_ex2,
            "cov_cap_all": ern.get("fin_ern_cov_cap"),
            "progress": dis.get("fin_dis_progress"),
            "season_day": dis.get("fin_dis_season_day"),
            "exp_cap_2w": dis.get("fin_dis_exp_cap_2w"),
            "exp_top_2w": dis.get("fin_dis_exp_top_2w"),
            "ann_cap_d1": dis.get("fin_dis_ann_cap_d1"),
        },
        "valuation": {
            "pbr_pctl_250d": idx.get("fin_idx_pbr_pctl_250d"),
            "pbr_pctl_all": idx.get("fin_idx_pbr_pctl_all"),
            "roe_impl": idx.get("fin_idx_roe_impl"),
            "per_rel20": idx.get("fin_idx_per_rel20"),
            "per_rel20_price": idx.get("fin_idx_per_rel20_price"),
            "per_rel20_eps": idx.get("fin_idx_per_rel20_eps"),
            "eps_basis_d0": idx.get("fin_idx_eps_basis_d0"),
            "eps_basis_age": idx.get("fin_idx_eps_basis_age"),
            "eps_yoy": idx.get("fin_idx_eps_yoy"),
        },
    }

    # Head 원값 47칸 + 3년 재무제표 현금흐름/건전성 핵심 칸
    raw_head: dict[str, float | int | None] = {}
    for grp in (idx, dis, fwd, ern, fct):
        raw_head.update(grp)
    for k in (
        "fin_ocf_to_ni",
        "fin_fcf_margin",
        "fin_accruals_ratio",
        "fin_debt_to_equity",
        "fin_current_ratio",
        "fin_ebitda_margin",
        "fin_roe_ann",
    ):
        if k in fs3y:
            raw_head[f"fs3y_{k}"] = fs3y[k]

    # 팩트체크용 허용 수치 카탈로그
    catalog: dict[str, Any] = {**raw_head}
    for ax_d in axis_metrics.values():
        catalog.update(ax_d)

    key_cos = _select_key_companies(
        as_of,
        cur_quarter,
        store["company_facts"],
        store["dis_events"],
        fct.get("fin_fct_split_up_dn_ex2"),
    )

    caveats = [
        "SK스퀘어(영업이익 지분법 착시)는 전체 합계에서, SK(순이익 지분법 착시)는 순이익 칸에서 제외됐습니다.",
        "지주회사·상장 자회사(12곳) 중복 합산은 미적용 상태입니다(적용 시 빅2 제외 수치가 3~7%p 낮아짐).",
        "종목별 시장 컨센서스가 없어 서프라이즈 여부는 판단하지 않으며, 세부 영업외 손익 원인은 개별 보고서 주석 확인이 필요합니다.",
    ]

    return MarketSnapshot(
        market="KOSPI",
        date=as_of,
        asof=asof_date,
        cutoff_rule="장 전 09:00 KST 기준. 공시는 접수일 다음 세션부터, 시총은 asof(직전 거래일) 종가.",
        top_excluded_label="상위 2사(삼성전자·SK하이닉스)",
        season_stage=season_stage,
        season_label=season_label,
        forced_null_axes=forced_null,
        axis_metrics=axis_metrics,
        raw_head_features=raw_head,
        key_companies=key_cos,
        caveats_code=caveats,
        evidence_catalog=catalog,
        source_meta={
            "blocks": "fin_idx_v1, fin_dis_v1, fin_fwd_v1, fin_ern_v2, fin_fct_v1",
            "fs3y": "kospi_fin_v1 (daily_kospi_fin_head.json)" if fs3y else "none",
            "facts": "fin_facts_v1 (fin_facts_company_2026.json)",
        },
    )

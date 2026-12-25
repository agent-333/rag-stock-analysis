"""코드 팩트체크 가드레일: Opus 5.5 출력의 수치·부호·결측·금지표현을 전수 검증한다.

- 문장에 등장한 모든 %·%p 수치가 입력 스냅샷에 실존하는지 대조
- forced_null_axes에 값이 억지로 채워지지 않았는지 검사
- 5대 축 점수가 코드 정량 지표의 방향과 명백히 모순되지 않는지 검사
- 컨센서스 없는 서프라이즈, 주가 예측, 발표 반응 과해석 등 금지 표현 차단
- 재시도 초과/오류 시 코드 사실 기반 안전 폴백 보고서 + 축 점수 null 반환
"""
from __future__ import annotations

import math
import re
from typing import Any

from fin.eval_schema import (
    AXIS_ORDER,
    AxisEvaluation,
    DisclosureNote,
    FactCheckResult,
    MarketEvaluationOutput,
    MarketSnapshot,
)

# 금지 표현: 면책/부정 맥락("없으므로", "판단하지 않", "제외", "불가")이 같은 문장에 없을 때만 위반
FORBIDDEN_PATTERNS: list[tuple[str, str]] = [
    (r"어닝\s*서프라이즈|어닝\s*쇼크", "컨센서스 없이 '어닝 서프라이즈/쇼크' 표현 사용 금지"),
    (r"(?:컨센서스|시장\s*예상|예상치)\s*(?:를\s*)?(?:상회|하회|웃돌|밑돌)", "종목별 예상치 없이 '예상 상회/하회' 표현 금지"),
    (r"(?:주가|코스피|나스닥|지수)\s*(?:가\s*)?(?:상승|하락|반등|급등|급락)(?:할\s*것|이\s*예상|전망|가능성이\s*높)", "주가·지수 방향 예측 표현 금지"),
    (r"매수\s*(?:추천|매력|기회)|매도\s*(?:추천|권고)", "투자 권유 표현 금지"),
    (r"시장이\s*실망", "발표 직후 주가 반응으로 '시장이 실망' 단정 금지"),
]
DISCLAIMER_RE = re.compile(r"판단하지\s*않|없으므로|부재|금지|불가|제외|알\s*수\s*없|확인\s*필요")
PCT_RE = re.compile(r"(?<![A-Za-z0-9_])([+\-−]?)\s*(\d+(?:\.\d+)?)\s*(%p|%)")


def _f(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


THRESHOLD_CONSTANTS: set[float] = {0.0, 1.0, 2.0, 10.0, 50.0, 60.0, 90.0, 95.0, 100.0}
NON_PCT_SUFFIXES = ("_pp", "_days", "_n", "_cnt", "_age", "_day", "_d0", "_new", "_ok", "_close", "_est")


def _collect_allowed_percents(
    snapshot: MarketSnapshot,
    disclosure_notes: list[DisclosureNote] | None = None,
) -> set[float]:
    """스냅샷에서 Opus 5.5에 실제 전달된 입력 중 퍼센트(% / %p)로 인용 가능한 숫자를 수집한다."""
    allowed: set[float] = set()

    def _add_val(key: str, val: Any) -> None:
        fv = _f(val)
        if fv is None:
            return
        kl = key.lower()
        if any(kl.endswith(suf) for suf in ("_days", "_n", "_cnt", "_age", "_day", "_d0", "_new", "_ok", "_close")):
            return
        allowed.add(round(fv, 4))
        allowed.add(round(abs(fv), 4))
        if not kl.endswith("_pp"):
            allowed.add(round(fv * 100.0, 4))
            allowed.add(round(abs(fv * 100.0), 4))
            # 로그 수익률(fin_fwd_rev_*)의 exp(x)-1 표기도 허용
            if ("rev_1" in kl or "rev_3" in kl or "rev_ann" in kl) and -2.0 < fv < 2.0:
                simple = (math.exp(fv) - 1.0) * 100.0
                allowed.add(round(simple, 4))
                allowed.add(round(abs(simple), 4))

    for ax_dict in snapshot.axis_metrics.values():
        for k, v in ax_dict.items():
            _add_val(k, v)
    for co in snapshot.key_companies:
        for k in ("op_yoy", "ni_yoy", "rev_yoy", "margin_chg_pp", "cap_share"):
            _add_val(k, getattr(co, k, None))
    # 원문 발췌 속 % 숫자도 허용
    for note in disclosure_notes or []:
        for m in PCT_RE.finditer(note.excerpt + " " + note.reason_summary):
            sign = -1.0 if m.group(1) in ("-", "−") else 1.0
            num = float(m.group(2)) * sign
            allowed.add(round(num, 4))
            allowed.add(round(abs(num), 4))
    return allowed


def _is_number_matched(num: float, raw_digits: str, allowed: set[float]) -> bool:
    """반올림 오차를 엄격히 감안해 허용 수치와 대조한다.

    - 소수 표기(예: 20.1%, 42.5%): 허용 오차 ±0.12%p (또는 200% 이상 큰 값은 ±0.5% 상대오차)
    - 정수 표기(예: 20%, 76%): 반올림 허용 오차 ±0.55%p
    - 문턱 상수(10%, 95% 등): 정확히 일치(±0.05)할 때만 허용
    """
    for c in THRESHOLD_CONSTANTS:
        if abs(num - c) <= 0.05 or abs(abs(num) - c) <= 0.05:
            return True
    has_decimal = "." in raw_digits
    base_tol = 0.12 if has_decimal else 0.55
    for ref in allowed:
        tol = max(base_tol, abs(ref) * 0.005 if abs(ref) >= 100.0 else 0.0)
        if abs(num - ref) <= tol:
            return True
    return False


def _metric(snapshot: MarketSnapshot, axis: str, *keys: str) -> float | None:
    ax = snapshot.axis_metrics.get(axis, {})
    for k in keys:
        if k in ax and ax[k] is not None:
            return _f(ax[k])
        if k in snapshot.evidence_catalog and snapshot.evidence_catalog[k] is not None:
            return _f(snapshot.evidence_catalog[k])
    return None


def verify_evaluation(
    output: MarketEvaluationOutput,
    snapshot: MarketSnapshot,
    disclosure_notes: list[DisclosureNote] | None = None,
) -> FactCheckResult:
    """Opus 5.5 출력을 5가지 코드 가드레일로 검수한다."""
    violations: list[str] = []
    by_axis = output.axis_map()

    # 1. 5대 축 완비 및 점수 범위 검사
    missing_axes = [a for a in AXIS_ORDER if a not in by_axis]
    if missing_axes:
        violations.append(f"누락된 평가 축이 있습니다: {missing_axes}")
    if len(output.axes) != len(AXIS_ORDER):
        violations.append(f"axes 개수는 정확히 5개여야 합니다 (현재 {len(output.axes)}개)")

    for axis in AXIS_ORDER:
        ev = by_axis.get(axis)
        if ev is None:
            continue
        if axis in snapshot.forced_null_axes:
            if ev.score is not None:
                violations.append(
                    f"'{axis}' 축은 자료/커버리지 부족(forced_null_axes)이므로 score를 반드시 null로 두어야 합니다 (현재 {ev.score})"
                )
        elif ev.score is not None:
            lo, hi = (0.0, 1.0) if axis == "confidence" else (-1.0, 1.0)
            if not (lo <= ev.score <= hi):
                violations.append(f"'{axis}' 축 score({ev.score})가 허용 범위 [{lo}, {hi}] 밖입니다")

    # 2. 축별 점수 부호 모순 검사
    if "earnings" in by_axis and "earnings" not in snapshot.forced_null_axes:
        sc = by_axis["earnings"].score
        op_ex = _metric(snapshot, "earnings", "op_yoy_ex_top", "fin_ern_op_yoy_ex2")
        imp = _metric(snapshot, "earnings", "improved_ex_top", "fin_ern_improved_ex2")
        if sc is not None and op_ex is not None:
            if op_ex < -0.02 and sc > 0.15:
                violations.append(
                    f"earnings 부호 모순: 상위사 제외 영업이익({op_ex*100:.1f}%)이 음수인데 score={sc}"
                )
            if op_ex > 0.05 and (imp is None or imp >= 0.55) and sc < -0.15:
                violations.append(
                    f"earnings 부호 모순: 상위사 제외 영업이익({op_ex*100:.1f}%)이 플러스인데 score={sc}"
                )

    if "quality" in by_axis and "quality" not in snapshot.forced_null_axes:
        sc = by_axis["quality"].score
        ni_ex = _metric(snapshot, "quality", "ni_yoy_ex_top", "fin_fct_ni_yoy_ex2")
        split_dn = _metric(snapshot, "quality", "split_up_dn_ex_top", "fin_fct_split_up_dn_ex2")
        if sc is not None and ni_ex is not None and ni_ex < -0.05 and split_dn is not None and split_dn >= 0.25 and sc > 0.20:
            violations.append(
                f"quality 부호 모순: 순이익({ni_ex*100:.1f}%) 감소 및 갈림({split_dn*100:.1f}%) 구간인데 score={sc}"
            )

    if "forward" in by_axis and "forward" not in snapshot.forced_null_axes:
        sc = by_axis["forward"].score
        rev_1m = _metric(snapshot, "forward", "rev_1m", "fin_fwd_rev_1m")
        if sc is not None and rev_1m is not None:
            if rev_1m > 0.02 and sc < -0.10:
                violations.append(f"forward 부호 모순: 1달 예상 EPS({rev_1m*100:.1f}%) 상향인데 score={sc}")
            if rev_1m < -0.02 and sc > 0.10:
                violations.append(f"forward 부호 모순: 1달 예상 EPS({rev_1m*100:.1f}%) 하향인데 score={sc}")

    if "confidence" in by_axis and by_axis["confidence"].score is not None:
        sc = by_axis["confidence"].score
        cov = _metric(snapshot, "confidence", "cov_ex_top", "fin_fct_cov_ex2", "rolling_coverage")
        if cov is not None and abs(sc - cov) > 0.28:
            violations.append(
                f"confidence 괴리: 실제 커버리지({cov:.2f})와 score({sc:.2f}) 차이가 0.28을 초과합니다"
            )

    if "valuation" in by_axis and "valuation" not in snapshot.forced_null_axes:
        sc = by_axis["valuation"].score
        pbr_pctl = _metric(snapshot, "valuation", "pbr_pctl_250d", "fin_idx_pbr_pctl_250d", "val_pctl_250d")
        if sc is not None and pbr_pctl is not None:
            if pbr_pctl > 0.85 and sc > 0.50:
                violations.append(f"valuation 부호 모순: 1년 백분위({pbr_pctl*100:.0f}%) 상단인데 강한 저평가 score={sc}")
            if pbr_pctl < 0.15 and sc < -0.50:
                violations.append(f"valuation 부호 모순: 1년 백분위({pbr_pctl*100:.0f}%) 하단인데 강한 고평가 score={sc}")

    # 3. 전체 영업이익 언급 시 '상위사 제외' 병기 검사
    if "earnings" in by_axis and "earnings" not in snapshot.forced_null_axes:
        op_all = _metric(snapshot, "earnings", "op_yoy_all", "fin_ern_op_yoy_all")
        op_ex = _metric(snapshot, "earnings", "op_yoy_ex_top", "fin_ern_op_yoy_ex2")
        ern_text = by_axis["earnings"].narrative + " " + output.headline
        if op_all is not None and op_ex is not None and not re.search(
            r"제외|빅2|상위\s*[27]사|Top-?7|Mag\s*7", ern_text, flags=re.IGNORECASE
        ):
            violations.append(
                "earnings 서술 또는 headline에 '상위사 제외(빅2/Top-7 제외)' 비교 기준을 반드시 함께 명시해야 합니다"
            )

    # 4. 금지 표현 검사 (headline + 각 축 narrative + key_companies_summary)
    texts_to_scan = [
        ("headline", output.headline),
        ("key_companies_summary", output.key_companies_summary),
        *((f"axes.{a.axis}", a.narrative) for a in output.axes),
    ]
    for loc, txt in texts_to_scan:
        for sent in re.split(r"[.!?。\n]+", txt):
            if not sent.strip() or DISCLAIMER_RE.search(sent):
                continue
            for pat, reason in FORBIDDEN_PATTERNS:
                if re.search(pat, sent):
                    violations.append(f"[{loc}] 금지 표현 위반: {reason} (문장: {sent.strip()[:80]})")

    # 5. 수치 실존 대조 (모든 % / %p)
    allowed = _collect_allowed_percents(snapshot, disclosure_notes)
    checked = 0
    matched = 0
    unmatched_tokens: list[str] = []
    for loc, txt in texts_to_scan:
        for m in PCT_RE.finditer(txt):
            sign = -1.0 if m.group(1) in ("-", "−") else 1.0
            val = float(m.group(2)) * sign
            checked += 1
            if _is_number_matched(val, m.group(2), allowed):
                matched += 1
            else:
                unmatched_tokens.append(f"{loc}:{m.group(0).strip()}")

    if unmatched_tokens:
        violations.append(
            f"입력 스냅샷에 없는 % 수치가 인용되었습니다: {', '.join(unmatched_tokens[:6])}"
        )

    return FactCheckResult(
        passed=len(violations) == 0,
        violations=violations,
        checked_numbers=checked,
        matched_numbers=matched,
    )


def _fmt_pct(v: Any, signed: bool = True) -> str:
    fv = _f(v)
    if fv is None:
        return "미집계(null)"
    pct = fv * 100.0
    if signed:
        return f"+{pct:.1f}%" if pct >= 0 else f"−{abs(pct):.1f}%"
    return f"{pct:.1f}%"


def build_safe_fallback(snapshot: MarketSnapshot, reason: str) -> MarketEvaluationOutput:
    """검수 2회 초과 실패 또는 LLM 장애 시 반환하는 100% 결정론적 안전 요약.

    모든 Head 보조 축 점수는 None으로 비우고, 코드가 확인한 수치만 담는다.
    """
    ern = snapshot.axis_metrics.get("earnings", {})
    qual = snapshot.axis_metrics.get("quality", {})
    fwd = snapshot.axis_metrics.get("forward", {})
    conf = snapshot.axis_metrics.get("confidence", {})
    val = snapshot.axis_metrics.get("valuation", {})

    op_ex = _fmt_pct(ern.get("op_yoy_ex_top"))
    op_all = _fmt_pct(ern.get("op_yoy_all"))
    ni_ex = _fmt_pct(qual.get("ni_yoy_ex_top"))
    cov = _fmt_pct(conf.get("cov_ex_top", conf.get("rolling_coverage")), signed=False)

    headline = (
        f"[{snapshot.market} {snapshot.date} 코드 안전 요약] "
        f"{snapshot.top_excluded_label} 제외 영업이익 {op_ex}, 순이익 {ni_ex} (커버리지 {cov})."
    )
    axes: list[AxisEvaluation] = [
        AxisEvaluation(
            axis="earnings",
            score=None,
            narrative=(
                f"{snapshot.season_label} 기준 전체 영업이익 전년 대비 {op_all}, "
                f"{snapshot.top_excluded_label} 제외 {op_ex}, "
                f"이익 증가 기업 비중 {_fmt_pct(ern.get('improved_ex_top'), signed=False)}입니다."
            ),
            cited_fields=[k for k, v in ern.items() if v is not None][:4],
        ),
        AxisEvaluation(
            axis="quality",
            score=None,
            narrative=(
                f"{snapshot.top_excluded_label} 제외 순이익 전년 대비 {ni_ex}, "
                f"매출 {_fmt_pct(qual.get('rev_yoy_ex_top'))}, "
                f"영업↑순이익↓ 갈림 비중 {_fmt_pct(qual.get('split_up_dn_ex_top'), signed=False)}입니다."
            ),
            cited_fields=[k for k, v in qual.items() if v is not None][:4],
        ),
        AxisEvaluation(
            axis="forward",
            score=None,
            narrative=(
                "선행 기대치 핵심 지표: "
                + (", ".join(f"{k}={v}" for k, v in list(fwd.items())[:3]) or "제공 수치 없음")
                + "."
            ),
            cited_fields=[k for k, v in fwd.items() if v is not None][:4],
        ),
        AxisEvaluation(
            axis="confidence",
            score=None,
            narrative=f"시즌 단계는 {snapshot.season_stage}이며 반영 커버리지는 {cov}입니다.",
            cited_fields=[k for k, v in conf.items() if v is not None][:4],
        ),
        AxisEvaluation(
            axis="valuation",
            score=None,
            narrative=(
                "밸류에이션 핵심 지표: "
                + (", ".join(f"{k}={v}" for k, v in list(val.items())[:3]) or "제공 수치 없음")
                + "."
            ),
            cited_fields=[k for k, v in val.items() if v is not None][:4],
        ),
    ]
    co_names = ", ".join(f"{c.name}({c.role})" for c in snapshot.key_companies[:5]) or "선정된 대표 기업 없음"
    return MarketEvaluationOutput(
        headline=headline[:250],
        axes=axes,
        key_companies_summary=f"자동 선정 대표 기업: {co_names}.",
        caveats=[
            *snapshot.caveats_code,
            f"안전 폴백 적용 사유: {reason}",
        ],
    )

"""리포트 글을 코드로 검수합니다: 지어낸 숫자, 없는 출처, 밝히지 않은 옛날 날짜, 단정 표현 (AI 안 씀)."""
import re
from datetime import date

NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(%p|%|조|억|원|pt|bp|건)(선|대(?!비))?")  # 끝의 선·대 = 어림 ('1,400원대')
JO_EOK_RE = re.compile(r"(?<![\d.,])(\d[\d,]*)\s*조\s*(\d[\d,]*)\s*억")  # '2조 2,935억' = 22,935억
# 단위 없이 쉼표로 묶인 큰 수 (지수 '5,180', 구간 '4,976~5,420'). 끝에 '선'·'대'가 붙으면 어림한 수준 ('5,200선', '5,000대')
PLAIN_RE = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?)(?!\d|[.,]\d|\s*(?:%p|%|조|억|원|pt|bp|건))(?:\s*(선|대(?!비)))?")


def _jo_eok(jo: str, eok: str) -> float:
    return int(jo.replace(",", "")) * 10000 + int(eok.replace(",", ""))


def _near(a: float, x: float, dec: int) -> bool:
    """a 를 소수 dec 자리로 반올림하면 x 가 되는지 (1.25 → 1.2·1.3 둘 다 인정, 부동소수 오차 허용)."""
    return abs(a - x) <= 0.5 * 10 ** -dec + 1e-9


def range_label_re(snapshot: dict) -> re.Pattern:
    """'80% 구간'·'90% 신뢰구간'·'80%와 90% 범위'처럼 모델 예측에 실제로 있는 구간의 이름 (숫자 검사에서 빼려고)."""
    hs = (snapshot.get("prediction") or {}).get("horizons", [])
    levels = "|".join(str(lvl) for lvl, k in ((80, "range80"), (90, "range90")) if any(h[k] for h in hs))
    more = r"(?:\s*(?:·|와|과|및|/)\s*(?:80|90)%)*"  # 이어 쓴 구간 이름 ('80%·90% 구간'). 쉼표는 목록과 헷갈려 뺌
    return re.compile(rf"(?<![\d.])(?:{levels or '(?!)'})%(?={more}\s*(?:신뢰|예측)?\s*(?:구간|범위))")


def allowed_numbers(snapshot: dict) -> list[float]:
    """글에 써도 되는 숫자: 어제 한국·간밤 미국 표, 수급, 금리·물가, 공시 건수, 모델 예측 (단위 바꾼 값 포함)."""
    nums: list[float] = []
    for r in snapshot.get("korea", []) + snapshot.get("overnight", []):
        nums += [abs(r["close"]), abs(r["change"]), abs(r["change_pct"]), abs(r["change"]) * 100]
    for r in snapshot.get("sector_rank", []):
        nums += [abs(r["change_pct"]), abs(r["excess_pct"])]
    for f in snapshot.get("flows", []):
        for eok in (f["net_eok"], f["net_5d_eok"]):
            nums += [abs(eok), abs(eok) / 1e4]  # 억, 조
    nums += [abs(m["value"]) for m in snapshot.get("macro", [])]  # 물가 -0.3% 는 글에서 '0.3% 하락'
    nums += list((snapshot.get("filings") or {}).get("counts", {}).values())
    p = snapshot.get("prediction") or {}
    for h in p.get("horizons", []):
        nums += [h["q50"], abs(h["q50_pct"]), *(h["range80"] or []), *(h["range90"] or [])]
    nums += [abs(p[k]) for k in ("base_close", "daily_move_pct", "p_high_pct") if p.get(k) is not None]
    return nums


def doc_numbers(text: str) -> list[float]:
    """문서 본문에 나온 모든 숫자."""
    return ([float(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)]
            + [_jo_eok(j, e) for j, e in JO_EOK_RE.findall(text)])


def _band(raw: str) -> float:
    """'5,000대' → 1000, '5,200대' → 100, '2%대' → 1, '2.5%대' → 0.1: 그 수로 시작하는 구간의 폭."""
    digits = raw.replace(",", "")
    if "." in digits:
        return 10 ** -len(digits.split(".")[1])
    return 10 ** (len(digits) - len(digits.rstrip("0")))


def _matches(a: float, raw: str, approx: str) -> bool:
    """표·예측 값 a 가 글의 수와 맞는지: '○대'는 그 구간 안, '○선'은 ±2% 안, 나머지는 반올림해서 같음."""
    x = float(raw.replace(",", ""))
    if approx == "대":
        return x <= a < x + _band(raw)
    if approx == "선":
        return abs(a - x) <= 0.02 * a
    return _near(a, x, len(raw.split(".")[1]) if "." in raw else 0)


def unknown_numbers(text: str, allowed: list[float]) -> list[str]:
    """글 속 숫자 중 allowed 에 없는 것 ('숫자+단위', 단위 없는 큰 수, '5,200선'·'1,400원대' 같은 어림 수준)."""
    bad = [f"{j}조 {e}억" for j, e in JO_EOK_RE.findall(text) if not any(_near(a, _jo_eok(j, e), 0) for a in allowed)]
    text = JO_EOK_RE.sub(" ", text)
    found = NUM_RE.findall(text) + [(raw, "", approx) for raw, approx in PLAIN_RE.findall(text)]
    return bad + [f"{raw}{unit}{approx}" for raw, unit, approx in found
                  if not any(_matches(a, raw, approx) for a in allowed)]


def missing_dates(text: str, sources: list[str], doc_dates: dict[str, date], base: date) -> list[date]:
    """어제(base)보다 앞선 출처 문서인데 글에 그 날짜('○월 ○일' 또는 '○/○')를 밝히지 않은 것."""
    return sorted({d for s in sources if (d := doc_dates.get(s)) and d < base
                   and not re.search(rf"(?<!\d)0?{d.month}월\s*0?{d.day}일|(?<!\d)0?{d.month}/0?{d.day}(?!\d)", text)})


OVERCONFIDENT = ("무조건", "반드시", "확실히", "틀림없", "보장")  # 멘토링 12/14: 과도한 단정 표현 금지
ADVICE_RE = re.compile(r"(?:매수|매도|비중\s?확대|비중\s?축소)\S*\s*(?:추천|권유|권고|하세요|해야)|사야 한|팔아야 한|담아야 한")
DIRECTION_RE = re.compile(r"(?:오를|내릴|상승할|하락할|반등할|급등할|급락할)\s*것(?:이다|입니다|으로\s*(?:보인다|예상|전망))")
QUOTED_RE = re.compile(r"증권|은행|리포트|보고서|기사")  # 남의 전망을 옮긴 문장은 우리 단정이 아님


def banned_phrases(text: str) -> list[str]:
    """단정, 매매 권유, (인용이 아닌) 방향 단정 표현."""
    bad = [w for w in OVERCONFIDENT if w in text] + ADVICE_RE.findall(text)
    return bad + [m.group(0) for s in sentences(text) if not QUOTED_RE.search(s) for m in DIRECTION_RE.finditer(s)]


def sentences(text: str) -> list[str]:
    """글을 문장으로 나눕니다 (소수점 '1.64%'는 뒤에 빈칸이 없어 안 나뉨)."""
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def check_report(draft: dict, snapshot: dict, docs: dict[str, str],
                 doc_dates: dict[str, date] | None = None) -> list[str]:
    """틀린 점 목록을 돌려줍니다. 빈 목록이면 통과. docs = {doc_id: LLM에 보여 준 문서 본문}.

    출처 태그: 요인·섹터마다 sources 필수, 모든 sources 는 목록에 있는 doc_id 만.
    숫자: 한 줄 요약·리스크는 표·예측 값만, 해설·요인·섹터는 표·예측 + 그 항목 출처 문서에 나온 값만.
    날짜: 어제 장 해설·간밤 미국 영향이 어제보다 앞선 문서를 쓰면 그 날짜를 글에 밝혀야 함 (doc_dates 를 줄 때).
    """
    errors = []
    allowed = allowed_numbers(snapshot)
    range_names = range_label_re(snapshot)
    unknown = lambda text, ok: unknown_numbers(range_names.sub(" ", text), ok)  # 구간 이름 '90%'는 숫자 검사에서 뺌
    notes = [("어제 장 해설", draft["yesterday"]), ("간밤 미국 영향", draft["us_impact"])]
    items = [(f"요인 '{i['title']}'", f"{i['title']} {i['explanation']}", i["sources"]) for i in draft["factors"]]
    items += [(f"섹터 '{i['name']}'", f"{i['name']} {i['view']}", i["sources"]) for i in draft["sectors"]]
    if names := [r["name"] for r in snapshot.get("sector_rank", [])]:
        errors += [f"섹터 '{i['name']}'은 [오늘 볼 업종]에 없습니다. {', '.join(names)} 중에서 글자 그대로 쓰세요."
                   for i in draft["sectors"] if i["name"] not in names]
    errors += [f"{label}에 출처가 없습니다." for label, _, sources in items if not sources]
    for label, text, sources in items + [(k, n["text"], n["sources"]) for k, n in notes]:
        errors += [f"'{s}'는 참고 문서 목록에 없는 doc_id입니다." for s in sources if s not in docs]
        ok = allowed + [n for s in sources for n in doc_numbers(docs.get(s, ""))]
        errors += [f"{label}의 '{b}'은 표·예측에도 출처 문서에도 없는 숫자입니다." for b in unknown(text, ok)]
    if doc_dates and snapshot.get("base_date"):
        base = date.fromisoformat(snapshot["base_date"])
        errors += [f"{k}이 어제({base})보다 앞선 {d} 문서를 쓰면서 날짜를 밝히지 않았습니다. "
                   f"'{d.month}월 {d.day}일 리포트에 따르면'처럼 쓰고 어제 움직임의 원인으로 단정하지 마세요."
                   for k, n in notes for d in missing_dates(n["text"], n["sources"], doc_dates, base)]
    errors += [f"한 줄 요약의 '{b}'은 표·예측에 없는 숫자입니다." for b in unknown(draft["one_line"], allowed)]
    errors += [f"리스크의 '{b}'은 표·예측에 없는 숫자입니다." for r in draft["risks"] for b in unknown(r, allowed)]
    texts = [draft["one_line"], *draft["risks"], *(n["text"] for _, n in notes), *(t for _, t, _ in items)]
    errors += [f"단정·매매 권유 표현 '{w}'을 빼고 가능성으로 써 주세요." for w in sorted({w for t in texts for w in banned_phrases(t)})]
    return errors

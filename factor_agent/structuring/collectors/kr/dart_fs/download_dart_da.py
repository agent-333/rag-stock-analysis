"""감가상각비·무형자산상각비(주석 포함)를 XBRL 원문(fnlttXbrl.xml)에서 뽑는다.

fnlttSinglAcntAll 은 재무제표 본문만 줘서 감가상각비 보유율이 23%다. XBRL 원문에는 주석 수치도 태그로 들어 있다.
대상: fs_raw.jsonl 에서 성공(000)한 보고서의 rcept_no 전부.
저장: raw/da_facts.jsonl (보고서당 한 줄, 이름에 Depreciation/Amortisation 이 들어간 사실만). zip 원본은 저장하지 않는다.
이어받기·020 처리는 download_dart_fs.py 와 같다.
  python download_dart_da.py fetch [개수]   # 받기
  python download_dart_da.py tidy           # da_tidy.parquet, 회사·보고서별 D&A 요약
"""
import io, json, re, sys, time, zipfile, xml.etree.ElementTree as ET
import pandas as pd, requests
import download_dart_fs as M

OUT, RAW = M.OUT, M.RAW
PATH = RAW / "da_facts.jsonl"
TAG = re.compile(r"(Depreciation|Amortisation|Amortization)", re.I)
XBRLI = "{http://www.xbrl.org/2003/instance}"
XBRLDI = "{http://xbrl.org/2006/xbrldi}"


def targets():
    seen = {}
    for line in open(RAW / "fs_raw.jsonl", encoding="utf-8"):
        d = json.loads(line)
        if d["status"] == "000" and d["list"]:
            seen[d["list"][0]["rcept_no"]] = (d["corp_code"], d["bsns_year"], d["reprt_code"], d["fs_div"])
    return seen


def parse(content):
    z = zipfile.ZipFile(io.BytesIO(content))
    name = next(n for n in z.namelist() if n.endswith(".xbrl"))
    root = ET.fromstring(z.read(name))
    ctx = {}
    for c in root.iter(XBRLI + "context"):
        p = c.find(XBRLI + "period")
        inst = p.find(XBRLI + "instant")
        start, end = (None, inst.text) if inst is not None else (p.find(XBRLI + "startDate").text, p.find(XBRLI + "endDate").text)
        dims = {m.get("dimension"): m.text for m in c.iter(XBRLDI + "explicitMember")}
        cons = dims.pop("ifrs-full:ConsolidatedAndSeparateFinancialStatementsAxis", None)
        ctx[c.get("id")] = (start, end, cons, ";".join(f"{k}={v}" for k, v in sorted(dims.items())) + (
            ";typed" if c.find(f".//{XBRLDI}typedMember") is not None else ""))
    facts = []
    for el in root:
        tag = el.tag
        if not tag.startswith("{") or not TAG.search(tag) or el.get("contextRef") not in ctx or el.text is None:
            continue
        ns, local = tag[1:].split("}")
        pre = "ifrs-full" if "ifrs" in ns else "dart" if "dart" in ns else "entity"
        s, e, cons, dims = ctx[el.get("contextRef")]
        try:
            v = float(el.text)
        except ValueError:
            continue
        facts.append({"tag": f"{pre}_{local}", "start": s, "end": e, "cons": cons, "dims": dims, "value": v})
    return facts


def fetch(limit=None):
    done = set()
    if PATH.exists():
        for line in open(PATH, encoding="utf-8"):
            d = json.loads(line)
            if d["status"] in ("000", "013", "014"):
                done.add(d["rcept_no"])
    key, n = M.api_key(), 0
    with open(PATH, "a", encoding="utf-8") as f:
        for rno, (cc, y, rc, fs_div) in targets().items():
            if rno in done:
                continue
            status, facts, msg = "NET", [], ""
            for i in range(4):
                try:
                    r = requests.get(f"{M.BASE}/fnlttXbrl.xml", params={"crtfc_key": key, "rcept_no": rno, "reprt_code": rc}, timeout=90)
                    time.sleep(M.SLEEP)
                    if r.content[:2] == b"PK":
                        facts, status = parse(r.content), "000"
                    else:  # 오류는 XML/JSON 메시지로 온다
                        m = re.search(rb"<status>(\d+)</status>.*?<message>(.*?)</message>", r.content, re.S)
                        status, msg = (m.group(1).decode(), m.group(2).decode("utf-8", "ignore")) if m else ("ERR", r.content[:100].decode("utf-8", "ignore"))
                    break
                except Exception as e:
                    status, msg = "NET", type(e).__name__
                    time.sleep(2 ** i * 3)
            if status == "020":
                print("일일 한도 초과(020) — 내일 재실행하면 이어받습니다."); sys.exit(2)
            f.write(json.dumps({"rcept_no": rno, "corp_code": cc, "bsns_year": y, "reprt_code": rc, "fs_div": fs_div,
                                "status": status, "message": msg, "facts": facts}, ensure_ascii=False) + "\n")
            f.flush()
            n += 1
            if limit and n >= limit:
                break
    print("이번 실행 호출:", n)


# 개념 → 태그 (우선순위 순). 상각 포함 합계 태그가 있으면 그것을, 없으면 감가 + 상각.
DEP = ["ifrs-full_AdjustmentsForDepreciationExpense", "ifrs-full_DepreciationExpense",
       "ifrs-full_DepreciationPropertyPlantAndEquipment"]
DEP_ROU = ["dart_AdjustmentsForDepreciationRightofuseAssets", "ifrs-full_DepreciationRightofuseAssets"]
AMO = ["ifrs-full_AdjustmentsForAmortisationExpense", "ifrs-full_AmortisationExpense",
       "ifrs-full_AmortisationIntangibleAssetsOtherThanGoodwill"]
DA = ["ifrs-full_AdjustmentsForDepreciationAndAmortisationExpense", "ifrs-full_DepreciationAndAmortisationExpense",
      "ifrs-full_AdjustmentsForDepreciationAmortisationAndImpairmentLossReversalOfImpairmentLossRecognisedInProfitOrLoss"]


def tidy():
    rows = []
    for line in open(PATH, encoding="utf-8"):
        d = json.loads(line)
        for x in d["facts"]:
            rows.append({k: d[k] for k in ("rcept_no", "corp_code", "bsns_year", "reprt_code", "fs_div")} | x)
    df = pd.DataFrame(rows)
    df.to_parquet(OUT / "da_facts.parquet", index=False, compression="zstd")
    # 요약: 차원 없는(합계) 기간형 사실 중 연결/별도가 fs_div 와 맞는 것. 기간은 보고서의 가장 긴(=누계) 당기 구간.
    want = {"CFS": "ifrs-full:ConsolidatedMember", "OFS": "ifrs-full:SeparateMember"}
    # '보고금액' 멤버는 합계와 같은 뜻이라 차원에서 뺀다
    df["dims_core"] = df.dims.str.replace(r"ifrs-full:CarryingAmountAccumulatedDepreciationAmortisationAndImpairmentAndGrossCarryingAmountAxis=dart:ReportedAmountMember;?", "", regex=True)
    t = df[(df.dims_core == "") & df.start.notna()].copy()
    # 연결/별도 축이 맞는 사실을 우선, 그 보고서에 없으면 축 없는 사실(기본값)을 쓴다
    t["match"] = t.cons == t.fs_div.map(want)
    t = t[t.match | t.cons.isna()]
    t = t[t.match == t.groupby("rcept_no").match.transform("max")]
    t["days"] = (pd.to_datetime(t.end) - pd.to_datetime(t.start)).dt.days
    # 당기 = 그 보고서의 가장 늦은 기말, 그중 가장 긴 구간(누계)
    t["max_end"] = t.groupby("rcept_no").end.transform("max")
    t = t[t.end == t.max_end]
    t["max_days"] = t.groupby("rcept_no").days.transform("max")
    t = t[t.days == t.max_days]
    def first(g, tags):
        for tg in tags:
            s = g[g.tag == tg]
            if len(s):
                return s.value.iloc[0], tg
        return None, None
    out = []
    for rno, g in t.groupby("rcept_no"):
        r = g.iloc[0]
        da, da_t = first(g, DA); dep, dep_t = first(g, DEP); rou, rou_t = first(g, DEP_ROU); amo, amo_t = first(g, AMO)
        if da is None and dep is not None:
            da = dep + (amo or 0) + (rou or 0 if dep_t == "ifrs-full_DepreciationPropertyPlantAndEquipment" else 0)
            da_t = "+".join(x for x in (dep_t, amo_t, rou_t if dep_t == "ifrs-full_DepreciationPropertyPlantAndEquipment" else None) if x)
        out.append({"rcept_no": rno, "corp_code": r.corp_code, "bsns_year": r.bsns_year, "reprt_code": r.reprt_code,
                    "fs_div": r.fs_div, "period_start": r.start, "period_end": r.end, "depreciation": dep, "dep_tag": dep_t,
                    "rou_depreciation": rou, "amortisation": amo, "amo_tag": amo_t, "da_cum": da, "da_source": da_t})
    s = pd.DataFrame(out)
    s.to_parquet(OUT / "da_summary.parquet", index=False)
    st = pd.Series([json.loads(l)["status"] for l in open(PATH, encoding="utf-8")]).value_counts().to_dict()
    print("XBRL 응답:", st, "| 사실", len(df), "| 요약 보고서", len(s), "| D&A 있음", s.da_cum.notna().sum())


if __name__ == "__main__":
    if sys.argv[1] != "merge":
        {"fetch": lambda: fetch(int(sys.argv[2]) if len(sys.argv) > 2 else None), "tidy": tidy}[sys.argv[1]]()


def merge():
    """XBRL 요약에 없으면 fs_tidy 현금흐름표 본문의 '감가상각'·'상각' 조정 행 합으로 메운다."""
    s = pd.read_parquet(OUT / "da_summary.parquet")
    fs = pd.read_parquet(OUT / "fs_tidy.parquet", columns=["rcept_no", "corp_code", "bsns_year", "reprt_code", "fs_div",
                                                           "sj_div", "account_nm", "thstrm_amount", "first_rcept_dt", "split"])
    cf = fs[(fs.sj_div == "CF") & fs.account_nm.str.replace(" ", "").str.contains(r"감가상각|상각비")
            & ~fs.account_nm.str.contains("누계|처분|손상")]
    cf_sum = cf.groupby("rcept_no").thstrm_amount.sum(min_count=1).rename("da_cf_body")
    reps = fs.drop_duplicates("rcept_no")[["rcept_no", "corp_code", "bsns_year", "reprt_code", "fs_div", "first_rcept_dt", "split"]]
    out = reps.merge(s[["rcept_no", "period_start", "period_end", "da_cum", "da_source", "depreciation", "amortisation"]], on="rcept_no", how="left")
    out = out.join(cf_sum, on="rcept_no")
    out["da_final_cum"] = out.da_cum.fillna(out.da_cf_body)
    out["da_final_source"] = out.da_source.where(out.da_cum.notna(), out.da_cf_body.notna().map({True: "fs_tidy CF 본문", False: None}))
    out.to_parquet(OUT / "da_final.parquet", index=False)
    print("보고서", len(out), "| XBRL", out.da_cum.notna().sum(), "| CF 본문으로 보충", (out.da_cum.isna() & out.da_cf_body.notna()).sum(),
          "| 최종", out.da_final_cum.notna().sum())
    both = out.dropna(subset=["da_cum", "da_cf_body"])
    print("두 출처 다 있는 보고서", len(both), "| 차이 1% 이내", ((both.da_cum - both.da_cf_body).abs() <= both.da_cum.abs() * 0.01).mean().round(3))
    return out


if __name__ == "__main__" and sys.argv[1] == "merge":
    merge()

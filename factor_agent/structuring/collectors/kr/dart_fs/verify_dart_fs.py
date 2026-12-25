"""수집 결과 검증: 건수, 연결/별도, split, 접수일 규칙, 정정 처리, 잠정실적 대조, 계정 보유율.
결과는 OUT/verify_report.md 와 OUT/account_coverage.csv."""
import json, re, zipfile, collections
from pathlib import Path
import os
import pandas as pd
import download_dart_fs as M

OUT = M.OUT
PRELIM = (Path(os.environ.get("DATA_DIR", "data/drive")) / "OpenDART 공시 (2026.01.01~2026.11.30)")
md = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); md.append(s)

# ---------------- 1. 건수
raw = [json.loads(l) for l in open(M.RAW / "fs_raw.jsonl", encoding="utf-8")]
last = {}
for d in raw:
    k = (d["corp_code"], d["bsns_year"], d["reprt_code"])
    last.setdefault(k, {})[d["fs_div"]] = d["status"]
def final(st):
    if st.get("CFS") == "000": return "성공(연결)"
    if st.get("OFS") == "000": return "성공(별도)"
    if st.get("CFS") == "013" and st.get("OFS") == "013": return "없음(013)"
    return "실패/미완:" + ",".join(f"{k}={v}" for k, v in st.items())
res = pd.DataFrame([{"corp_code": k[0], "bsns_year": k[1], "reprt": M.REPRTS[k[2]], "result": final(v)} for k, v in last.items()])
res["result_g"] = res.result.str.replace(r":.*", "", regex=True)
p("## 1. 수집 건수 (회사×연도×보고서)\n")
p(f"호출 {len(raw)}회, 작업 {len(res)}건 / 예정 {sum(1 for _ in M.jobs())}건\n")
p(res.pivot_table(index=["bsns_year", "reprt"], columns="result_g", values="corp_code", aggfunc="count", fill_value=0).to_markdown(), "\n")
p("오류 코드:", collections.Counter(d["status"] for d in raw), "\n")
ok = res[res.result.str.startswith("성공")]
p(f"연결 비율: {(ok.result=='성공(연결)').mean():.1%} (연결 {sum(ok.result=='성공(연결)')}, 별도 {sum(ok.result=='성공(별도)')})\n")

# ---------------- 2. tidy / split
df = pd.read_parquet(OUT / "fs_tidy.parquet")
p("## 2. 정리 표\n")
p(f"행 {len(df):,}, 회사 {df.corp_code.nunique()}\n")
rep = df.drop_duplicates(["corp_code", "bsns_year", "reprt_code"])
p(pd.crosstab([rep.bsns_year, rep.period], rep.split).to_markdown(), "\n")
p("행 기준 split:", df.split.value_counts().to_dict(), "\n")

# ---------------- 3. 접수일·정정
p("## 3. 접수일·정정본 확인\n")
fl = M.load_filings()
rcp = fl.set_index("rcept_no").rcept_dt.to_dict()
r = rep.dropna(subset=["rcept_no"])
match = r.rcept_no.map(rcp)
p(f"rcept_no 앞 8자리 = list.json rcept_dt: {(match == r.rcept_no.str[:8]).sum()} / {match.notna().sum()} (목록에 있는 것만)")
p(f"API 판이 목록에 없음: {match.isna().sum()}, 앞 8자리와 목록 접수일이 다른 것은 목록 값을 씀")
if "first_rcept_dt" in r:
    multi = r[r.n_versions > 1]
    later = (multi.rcept_dt > multi.first_rcept_dt).sum()
    p(f"정정 있는 보고서 {len(multi)}건 중 API가 최초본보다 뒤 판(정정본)을 준 것 {later}건, 최초본 {len(multi)-later}건")
    p(f"→ split 이 최초 접수일 기준과 달라지는 보고서: {(r.rcept_dt.map(M.split_of) != r.split).sum()}건 (split은 최초 접수일 기준, 값은 API가 준 판)\n")

# ---------------- 4. 잠정실적 대조 (2026 2분기, 3개월 값)
p("## 4. 잠정실적(공정공시) 대조 — 2026년 2분기 3개월, 연결\n")
def prelim_q(corp):
    lst = json.load(open(PRELIM / "목록/2026-07.json", encoding="utf-8")) + json.load(open(PRELIM / "목록/2026-08.json", encoding="utf-8"))
    cands = sorted([x for x in lst if x["corp_code"] == corp and "잠정" in x["report_nm"] and "연결" in x["report_nm"]], key=lambda x: x["rcept_no"])
    for x in reversed(cands):  # 최신(정정 포함)부터
        z = PRELIM / "원문" / (x["rcept_dt"][:4] + "-" + x["rcept_dt"][4:6]) / (x["rcept_no"] + ".zip")
        if not z.exists(): continue
        zf = zipfile.ZipFile(z); t = re.sub(r"<[^>]+>", " ", zf.read(zf.namelist()[0]).decode("utf-8", "ignore")); t = re.sub(r"\s+", " ", t)
        if "정정후" in t:   # 정정 공시: 정정후 값(조원) 사용
            nums = re.findall(r"\d[\d,]*\.\d{2}\b", t[t.find("4. 정정사항"):])  # 정정전 4개, 정정후 4개 (조원)
            if len(nums) >= 8: return x["rcept_no"], float(nums[4].replace(",", "")) * 1e12, float(nums[6].replace(",", "")) * 1e12, "정정후, 조원 둘째자리"
        m1 = re.search(r"매출액 당해실적 ([\d,]+)", t); m2 = re.search(r"영업이익 당해실적 ([\d,-]+)", t)
        unit = 1e6 if "백만원" in t[:3000] else 1e8 if "억원" in t[:3000] else 1
        if m1 and m2: return x["rcept_no"], float(m1.group(1).replace(",", "")) * unit, float(m2.group(1).replace(",", "")) * unit, "원문"
    return None
def pick(sub, pat, sj=("IS", "CIS")):
    s = sub[sub.sj_div.isin(sj) & sub.account_nm.str.replace(" ", "").str.contains(pat)]
    return s.iloc[0] if len(s) else None
rows = []
for corp, nm in [("00126380", "삼성전자"), ("00164779", "SK하이닉스"), ("00401731", "LG전자"), ("00164742", "현대차")]:
    sub = df[(df.corp_code == corp) & (df.bsns_year == "2026") & (df.reprt_code == "11012")]
    pr = prelim_q(corp)
    if sub.empty or not pr: rows.append({"회사": nm, "비고": "자료 없음"}); continue
    rev = pick(sub, r"^(매출액|수익\(매출액\)|영업수익|매출)$"); op = pick(sub, r"^영업이익(\(손실\))?$")
    for lab, a, b in [("매출", rev, pr[1]), ("영업이익", op, pr[2])]:
        v = a.thstrm_amount if a is not None else None
        rows.append({"회사": nm, "항목": lab, "반기보고서 3개월(원)": v, "잠정(원)": b,
                     "차이%": None if v is None else round((v - b) / b * 100, 3), "잠정 출처": pr[0] + " " + pr[3]})
p(pd.DataFrame(rows).to_markdown(index=False), "\n")

# ---------------- 5. 주요 계정 원문 값 (FY2025 사업보고서, 연결)
p("## 5. 주요 회사 FY2025 사업보고서 값 (조원, 공시 원문과 눈으로 대조용)\n")
KEYS = {"매출": (r"^(매출액|수익\(매출액\)|영업수익|매출)$", ("IS", "CIS")), "영업이익": (r"^영업이익(\(손실\))?$", ("IS", "CIS")),
        "이익잉여금": (r"^이익잉여금", ("BS",)), "부채총계": (r"^부채총계$", ("BS",))}
rows = []
for corp, nm in [("00126380", "삼성전자"), ("00164779", "SK하이닉스")]:
    sub = df[(df.corp_code == corp) & (df.bsns_year == "2025") & (df.reprt_code == "11011")]
    for lab, (pat, sj) in KEYS.items():
        a = pick(sub, pat, sj)
        rows.append({"회사": nm, "항목": lab, "account_id": None if a is None else a.account_id,
                     "당기(조원)": None if a is None else round(a.thstrm_amount / 1e12, 3),
                     "전기(조원)": None if a is None else round(a.frmtrm_amount / 1e12, 3) if a.frmtrm_amount else None,
                     "rcept_no": None if a is None else a.rcept_no})
p(pd.DataFrame(rows).to_markdown(index=False), "\n")

# ---------------- 6. 계정 보유율
CONCEPTS = {
    "이익잉여금": ("BS", r"^이익잉여금|^결손금|이익잉여금\(결손금\)"), "부채총계": ("BS", r"^부채총계$"),
    "자본총계": ("BS", r"^자본총계$"), "유동자산": ("BS", r"^유동자산$"), "유동부채": ("BS", r"^유동부채$"),
    "차입금(사채 포함)": ("BS", r"차입금|사채$"), "현금및현금성자산": ("BS", r"^현금및현금성자산$"),
    "감가상각비": ("CF", r"감가상각"), "영업현금흐름": ("CF", r"^영업활동(으로인한|으로부터의|)?현금흐름|^영업활동현금흐름"),
    "설비투자(유형자산취득)": ("CF", r"^유형자산의?취득"), "재고자산": ("BS", r"^재고자산$"), "매출채권": ("BS", r"^매출채권"),
}
p("## 6. 계정 보유율 (회사별 최신 사업보고서 기준)\n")
fy = df[df.reprt_code == "11011"]
latest_y = fy.groupby("corp_code").bsns_year.max()
fy = fy[fy.bsns_year == fy.corp_code.map(latest_y)]
n = fy.corp_code.nunique()
cov = []
for c, (sj, pat) in CONCEPTS.items():
    sjs = ("CF",) if sj == "CF" else ("BS",)
    s = fy[fy.sj_div.isin(sjs) & fy.account_nm.str.replace(" ", "").str.contains(pat)]
    have = s.corp_code.nunique()
    ids = s.drop_duplicates(["corp_code", "account_id"]).account_id.value_counts()
    top = "; ".join(f"{i} ({v/n:.0%})" for i, v in ids.head(4).items())
    cov.append({"개념": c, "보유 회사": have, "보유율": f"{have/n:.1%}", "주요 account_id (회사 비율)": top})
cv = pd.DataFrame(cov)
cv.to_csv(OUT / "account_coverage.csv", index=False, encoding="utf-8-sig")
p(f"대상 {n}개 회사\n"); p(cv.to_markdown(index=False))
(OUT / "verify_report.md").write_text("\n".join(md), encoding="utf-8")

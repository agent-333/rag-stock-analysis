"""OpenDART 전체 재무제표(fnlttSinglAcntAll) 수집기 — KOSPI 전수.

단계 (python download_dart_fs.py <단계>):
  corpmap   corpCode.xml → 종목코드-corp_code 매핑 (corp_map.csv, unmapped.csv)
  filings   list.json(정기공시) → 보고서별 최초·정정 접수일 (filings.jsonl)
  fs        fnlttSinglAcntAll 원본 응답 (raw/fs_raw.jsonl)  — CFS 먼저, 013이면 OFS
  tidy      원본 → 정리 표 (fs_tidy.parquet), split 표시
  all       위 순서대로

이어받기: raw jsonl에 이미 있는 키(corp_code, 연도, 보고서, fs_div)는 건너뛴다.
020(한도 초과)이면 즉시 멈춘다 → 다음 날 같은 명령으로 재실행.
키: .env 의 OPENDART_API_KEY (값은 출력·저장하지 않음).
"""
import io, json, os, sys, time, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd, requests

OUT = (Path(os.environ.get("FACTOR_DATA_DIR", "data/work")) / "dart_fs")
RAW = OUT / "raw"
BASE = "https://opendart.fss.or.kr/api"
YEARS = [2022, 2021, 2020, 2019, 2018, 2017, 2016, 2026, 2025, 2024, 2023]
REPRTS = {"11013": "1Q", "11012": "H1", "11014": "3Q", "11011": "FY"}
CUTOFF, VAL_END, TRAIN_START = "20260701", "20260930", "20160101"
SLEEP = float(os.environ.get("DART_SLEEP", "0.12"))


class RateLimit(Exception):
    pass


def api_key():
    k = os.environ.get("OPENDART_API_KEY")
    if not k:
        for p in [Path(__file__).parent / ".env", Path(__file__).parent.parent / ".env"]:
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if line.strip().startswith("OPENDART_API_KEY="):
                        k = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not k:
        sys.exit("OPENDART_API_KEY 가 .env 에 없습니다.")
    return k


def get(path, params, key, binary=False, tries=4):
    for i in range(tries):
        try:
            r = requests.get(f"{BASE}/{path}", params={"crtfc_key": key, **params}, timeout=30)
            time.sleep(SLEEP)
            if binary:
                return r.content
            j = r.json()
            if j.get("status") == "020":
                raise RateLimit(j.get("message"))
            return j
        except RateLimit:
            raise
        except Exception as e:  # 네트워크 오류: 지수 대기 후 재시도
            if i == tries - 1:
                return {"status": "NET", "message": type(e).__name__}
            time.sleep(2 ** i * 3)


def done_keys(path, fields):
    s = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("status") in ("000", "013"):  # 성공·없음만 완료로 본다 (기타 오류는 재시도)
                    s.add(tuple(d[k] for k in fields))
    return s


import re


def _norm_name(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = re.sub(r"(\(주\)|주식회사|㈜|\(유\)|유한회사)", "", s)
    s = re.sub(r"\s+", "", s)
    return s.strip().upper()


# ---------------------------------------------------------------- corpmap
def step_corpmap(key):
    content = get("corpCode.xml", {}, key, binary=True)
    zf = zipfile.ZipFile(io.BytesIO(content))
    root = ET.fromstring(zf.read(zf.namelist()[0]))
    rows = [{c.tag: (c.text or "").strip() for c in el} for el in root.iter("list")]
    cc_all = pd.DataFrame(rows)
    cc_listed = cc_all[cc_all.stock_code != ""].copy()
    cc_listed.to_csv(OUT / "corpcode_listed.csv", index=False, encoding="utf-8-sig")

    uni = pd.read_csv(OUT / "universe_companies.csv", dtype=str)
    # 1차: stock_code 매칭
    m = uni.merge(
        cc_listed[["stock_code", "corp_code", "corp_name"]],
        left_on="common_cd", right_on="stock_code", how="left",
    )
    m["match_method"] = m.corp_code.notna().map({True: "stock_code", False: ""})

    # 2차: 상장폐지 등 stock_code 빈칸 회사 → 전체 corpCode.xml에서 corp_name 정규화 매칭
    miss_idx = m.index[m.corp_code.isna()].tolist()
    if miss_idx:
        cc_all["norm_name"] = cc_all["corp_name"].map(_norm_name)
        cc_all["_has_sc"] = (cc_all["stock_code"] != "").astype(int)
        # 최신 modify_date 우선 (stock_code 없는 상폐 법인 포함)
        cc_sorted = cc_all.sort_values(["_has_sc", "modify_date"], ascending=[False, False])
        name_lookup = cc_sorted.drop_duplicates("norm_name", keep="first").set_index("norm_name")
        matched_by_name = 0
        for idx in miss_idx:
            nn = _norm_name(m.at[idx, "name"])
            if nn and nn in name_lookup.index:
                hit = name_lookup.loc[nn]
                m.at[idx, "corp_code"] = hit["corp_code"]
                m.at[idx, "corp_name"] = hit["corp_name"]
                m.at[idx, "stock_code"] = hit["stock_code"]
                m.at[idx, "match_method"] = "corp_name_norm"
                matched_by_name += 1
        print(f"2차 corp_name 정규화 보충 매칭: {matched_by_name} / {len(miss_idx)}건")

    m[m.corp_code.notna()].to_csv(OUT / "corp_map.csv", index=False, encoding="utf-8-sig")
    m[m.corp_code.isna()].to_csv(OUT / "unmapped.csv", index=False, encoding="utf-8-sig")
    print(f"매핑 {m.corp_code.notna().sum()} / {len(m)}  (실패 {m.corp_code.isna().sum()} → unmapped.csv)")


def corps():
    return pd.read_csv(OUT / "corp_map.csv", dtype=str)


# ---------------------------------------------------------------- filings
def step_filings(key):
    old_path = RAW / "filings.jsonl"
    old_done = done_keys(old_path, ["corp_code"])
    path = RAW / "filings_2016_2022.jsonl"
    done = done_keys(path, ["corp_code"])
    n_calls = 0
    with open(path, "a", encoding="utf-8") as f:
        for cc in corps().corp_code:
            if (cc,) in done:
                continue
            # 기존 filings.jsonl에 없는 신규 상폐 회사는 2016~2026 전체 수집
            end_de = "20221231" if (cc,) in old_done else "20261231"
            items, page, status = [], 1, None
            while True:
                j = get("list.json", {"corp_code": cc, "bgn_de": "20160101", "end_de": end_de,
                                      "pblntf_ty": "A", "page_no": page, "page_count": 100}, key)
                n_calls += 1
                status = j.get("status")
                items += j.get("list", [])
                if status != "000" or page >= int(j.get("total_page", 1)):
                    break
                page += 1
            f.write(json.dumps({"corp_code": cc, "bgn_de": "20160101", "end_de": end_de,
                                "status": status, "message": j.get("message"), "list": items},
                               ensure_ascii=False) + "\n")
            f.flush()
    print(f"filings_2016_2022 수집 완료 (호출 {n_calls}회)")


# ---------------------------------------------------------------- fs
def jobs():
    cm = corps()
    corp_rows = list(cm[["corp_code", "first_dd", "last_dd"]].itertuples(index=False, name=None))
    # 최신 과거 연도부터 역순으로 연도 단위 순회 (020 도달 시 최신 연도부터 완전 확보)
    for y in YEARS:
        for cc, first_dd, last_dd in corp_rows:
            y_min = max(2016, int(str(first_dd)[:4]) - 1)
            y_max = min(2026, int(str(last_dd)[:4]))
            if not (y_min <= y <= y_max):
                continue
            for rc in REPRTS:
                if y == 2026 and rc in ("11011",):  # FY2026 사업보고서는 2027-03 제출 → 존재하지 않음
                    continue
                yield cc, str(y), rc


def load_fs_status(path):
    """fs_raw.jsonl을 한 번만 읽어 (corp_code, bsns_year, reprt_code, fs_div) -> status 맵 구성."""
    st = {}
    if path.exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d.get("status") in ("000", "013"):
                    st[(d["corp_code"], d["bsns_year"], d["reprt_code"], d["fs_div"])] = d["status"]
    return st


def step_fs(key, limit=None):
    path = RAW / "fs_raw.jsonl"
    st = load_fs_status(path)
    # CFS가 000이면 OFS는 받지 않음, CFS가 013이면 OFS 시도
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for cc, y, rc in jobs():
            cfs_st = st.get((cc, y, rc, "CFS"))
            ofs_st = st.get((cc, y, rc, "OFS"))
            if cfs_st == "000" or (cfs_st == "013" and ofs_st in ("000", "013")):
                continue
            for fs_div in ("CFS", "OFS"):
                k = (cc, y, rc, fs_div)
                if k in st:
                    if fs_div == "CFS" and st[k] == "000":
                        break
                    continue
                j = get("fnlttSinglAcntAll.json", {"corp_code": cc, "bsns_year": y, "reprt_code": rc, "fs_div": fs_div}, key)
                status = j.get("status")
                rec = {"corp_code": cc, "bsns_year": y, "reprt_code": rc, "fs_div": fs_div, "status": status,
                       "message": j.get("message"), "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "list": j.get("list", [])}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if status in ("000", "013"):
                    st[k] = status
                n += 1
                if n % 500 == 0:
                    print(f"  [진행] 호출 {n}회 (현재 연도 {y})", flush=True)
                if status == "000":
                    break
            if limit and n >= limit:
                break
    print("이번 실행 호출:", n)


# ---------------------------------------------------------------- tidy
def amt(x):
    if x is None:
        return None
    x = str(x).replace(",", "").strip()
    if x in ("", "-"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def split_of(d):
    if not isinstance(d, str):
        return "범위 밖"
    if TRAIN_START <= d < CUTOFF:
        return "학습"
    if CUTOFF <= d <= VAL_END:
        return "검증"
    return "범위 밖"


def load_filings():
    """보고서(연도·종류)별 최초 접수일·최종 접수일. filings.jsonl + filings_2016_2022.jsonl 합쳐 중복 제거."""
    rows = []
    kind = {"분기보고서": None, "반기보고서": "11012", "사업보고서": "11011"}
    for fname in ("filings.jsonl", "filings_2016_2022.jsonl"):
        p = RAW / fname
        if not p.exists():
            continue
        for line in open(p, encoding="utf-8"):
            d = json.loads(line)
            for it in d.get("list", []):
                nm = it["report_nm"]
                base = nm.split("]")[-1].strip()
                t = next((k for k in kind if base.startswith(k)), None)
                if not t or "(" not in base:
                    continue
                ym = base.split("(")[-1].rstrip(")")  # 2025.03
                yr, mo = ym.split(".")[:2]
                rc = kind[t] or ("11013" if mo in ("03",) else "11014")
                rows.append({"corp_code": it["corp_code"], "bsns_year_guess": yr, "reprt_code": rc, "period_ym": ym,
                             "rcept_no": it["rcept_no"], "rcept_dt": it["rcept_dt"], "report_nm": nm,
                             "is_correction": nm.startswith("[")})
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(subset=["rcept_no"], keep="last").reset_index(drop=True)


def step_tidy():
    recs = []
    for line in open(RAW / "fs_raw.jsonl", encoding="utf-8"):
        d = json.loads(line)
        for it in d["list"]:
            recs.append({"corp_code": d["corp_code"], "bsns_year": d["bsns_year"], "reprt_code": d["reprt_code"],
                         "period": REPRTS[d["reprt_code"]], "fs_div": d["fs_div"], "rcept_no": it.get("rcept_no"),
                         "sj_div": it.get("sj_div"), "sj_nm": it.get("sj_nm"), "account_id": it.get("account_id"),
                         "account_nm": it.get("account_nm"), "account_detail": it.get("account_detail"),
                         "ord": it.get("ord"), "currency": it.get("currency"),
                         "thstrm_nm": it.get("thstrm_nm"), "thstrm_amount": amt(it.get("thstrm_amount")),
                         "thstrm_add_amount": amt(it.get("thstrm_add_amount")),
                         "frmtrm_nm": it.get("frmtrm_nm"), "frmtrm_amount": amt(it.get("frmtrm_amount")),
                         "frmtrm_q_amount": amt(it.get("frmtrm_q_amount")),
                         "frmtrm_add_amount": amt(it.get("frmtrm_add_amount")),
                         "bfefrmtrm_amount": amt(it.get("bfefrmtrm_amount"))})
    df = pd.DataFrame(recs)
    # 접수일: 공시목록(list.json)의 rcept_dt 우선. rcept_no 앞 8자리와 하루 어긋나는 경우가 있음(19건).
    fl = load_filings()
    df["rcept_dt"] = df.rcept_no.str[:8]
    if len(fl):
        fl["base_nm"] = fl.report_nm.str.replace(r"^\[[^\]]*\]", "", regex=True).str.strip()
        df["rcept_dt"] = df.rcept_no.map(fl.set_index("rcept_no").rcept_dt).fillna(df.rcept_dt)
        # 같은 보고서(회사 + '반기보고서 (2025.06)' 같은 이름)의 최초 접수일. 결산월이 12월이 아닌 회사도 맞게 묶인다.
        grp = fl.groupby(["corp_code", "base_nm"]).agg(first_rcept_dt=("rcept_dt", "min"), n_versions=("rcept_no", "nunique"))
        key = fl.set_index("rcept_no")[["corp_code", "base_nm", "report_nm"]]
        info = key.join(grp, on=["corp_code", "base_nm"])[["report_nm", "first_rcept_dt", "n_versions"]]
        df = df.join(info, on="rcept_no")
        df["first_rcept_dt"] = df.first_rcept_dt.fillna(df.rcept_dt)
    else:
        df["first_rcept_dt"] = df.rcept_dt
    df["is_later_version"] = df.rcept_dt > df.first_rcept_dt  # 값은 정정본, 최초 공개는 더 이전
    cm = corps()[["corp_code", "common_cd", "name"]]
    df = df.merge(cm, on="corp_code", how="left")
    # split: 보고서가 처음 공개된 날(first_rcept_dt) 기준. 쓸 때는 그 다음 거래일부터.
    df["split"] = df.first_rcept_dt.map(split_of)
    df.to_parquet(OUT / "fs_tidy.parquet", index=False, compression="zstd")
    print("행", len(df), df.split.value_counts().to_dict())


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        if step in ("corpmap", "all"):
            step_corpmap(api_key())
        if step in ("filings", "all"):
            step_filings(api_key())
        if step in ("fs", "all"):
            step_fs(api_key(), int(sys.argv[2]) if len(sys.argv) > 2 else None)
        if step in ("tidy", "all"):
            step_tidy()
    except RateLimit as e:
        print("일일 한도 초과(020) — 내일 같은 명령으로 재실행하면 이어받습니다.")
        sys.exit(2)

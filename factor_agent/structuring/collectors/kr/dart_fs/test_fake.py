"""가짜 응답으로 수집·이어받기·tidy 흐름 시험 (네트워크·키 불필요)."""
import json, tempfile, shutil
from pathlib import Path
import pandas as pd
import download_dart_fs as M
tmp = Path(tempfile.mkdtemp()); M.OUT = tmp; M.RAW = tmp / "raw"; M.RAW.mkdir()
pd.DataFrame({"corp_code": ["00126380", "00999999"], "common_cd": ["005930", "000001"], "name": ["삼성전자", "가짜"]}).to_csv(tmp/"corp_map.csv", index=False)
calls = []
def fake(path, params, key, binary=False, tries=4):
    calls.append((params.get("corp_code"), params.get("bsns_year"), params.get("reprt_code"), params.get("fs_div")))
    if params["corp_code"] == "00999999" and params["fs_div"] == "CFS":
        return {"status": "013", "message": "조회된 데이타가 없습니다."}
    rn = {"11013": "0515", "11012": "0814", "11014": "1114", "11011": "0310"}[params["reprt_code"]]
    y = int(params["bsns_year"]) + (1 if params["reprt_code"] == "11011" else 0)
    return {"status": "000", "list": [{"rcept_no": f"{y}{rn}000123", "sj_div": "BS", "account_id": "ifrs-full_Assets",
            "account_nm": "자산총계", "thstrm_amount": "1,000", "frmtrm_amount": "-"}]}
M.get = fake
M.step_fs("x"); n1 = len(calls)
M._stat_cache.clear(); M.step_fs("x"); n2 = len(calls) - n1
M.step_tidy()
df = pd.read_parquet(tmp/"fs_tidy.parquet")
assert n2 == 0, "재실행 시 호출이 없어야 함"
assert n1 == 15 + 30, n1  # 정상 회사 15, CFS 없는 회사 15×2
assert set(df[df.corp_code=="00999999"].fs_div) == {"OFS"}
print(df.groupby(["bsns_year","period","split"]).size().to_string())
print("OK", n1, "호출, 재실행 0회"); shutil.rmtree(tmp)

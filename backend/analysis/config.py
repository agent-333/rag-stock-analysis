"""2차 가공·관계 분석의 설정을 한곳에 모읍니다. 기간, 대상 지수, 창 길이, 시차를 여기서만 바꿉니다."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from data_paths import KRX_DIR, PROCESSED_DIR  # noqa: E402

# ---- 기간 ----
START, END = "20160101", "20261130"
TRADING_DAYS = 252  # 연율화에 쓰는 1년 거래일 수
SEED = 42

# ---- 위치 ----
RAW_DIR = KRX_DIR  # 원본 CSV (읽기만 합니다)
OUT_DIR = PROCESSED_DIR  # 가공 결과 (parquet, csv)
REPORT_DIR = BACKEND_DIR.parent / "docs" / "analysis"
FIG_DIR = REPORT_DIR / "figures"
PAGE_HTML = REPORT_DIR / "krx_analysis.html"

# ---- 대상 지수: 열 이름 -> (계열, 원본 지수 이름) ----
REP = {"코스피": ("kospi", "코스피"), "코스닥": ("kosdaq", "코스닥"),
       "코스피 200": ("kospi", "코스피 200"), "코스닥 150": ("kosdaq", "코스닥 150")}
SIZE = {"코스피 대형주": ("kospi", "코스피 대형주"), "코스피 중형주": ("kospi", "코스피 중형주"),
        "코스피 소형주": ("kospi", "코스피 소형주")}
SECTOR_NAMES = ["전기전자", "화학", "제약", "금속", "기계·장비", "운송장비·부품", "유통", "음식료·담배", "건설",
                "운송·창고", "전기·가스", "통신", "증권", "보험", "일반서비스"]
SECTORS = {name: ("kospi", name) for name in SECTOR_NAMES}
SELECTED = {**REP, **SIZE, **SECTORS}
MARKET = "코스피"  # 기준 지수
# VAR·그랜저·연결성에 넣는 변수. 코스피와 규모 지수는 업종의 합이라 뺍니다.
SYSTEM = SECTOR_NAMES + ["코스닥"]

# ---- 채권지수(bond_idx)와 변동성지수(drv_idx) ----
# 열 이름 -> 원본 채권지수 그룹 이름. 값은 총수익지수(이자 재투자 포함)를 씁니다.
BONDS = {"KRX 채권": "KRX 채권지수", "국고채": "KTB 지수"}
BOND_SLUG = {"KRX 채권": "krx", "국고채": "ktb"}  # 변수 이름에 붙이는 짧은 이름
BOND_MAIN = "KRX 채권"  # 주식-채권 상관, 위험선호 지표에 쓰는 대표 채권지수
VKOSPI_NAME = "코스피 200 변동성지수"  # drv_idx 안의 VKOSPI 이름
# VKOSPI 이상값 규칙: 하루에 로그 기준 0.6(약 1.8배) 넘게 움직였다가 다음 날 전전날 수준(로그 차이 0.1 안)으로 돌아온 값
VKOSPI_SPIKE_JUMP, VKOSPI_SPIKE_BACK = 0.6, 0.1
VKOSPI_CHG = "VKOSPI 변화"  # VKOSPI 의 하루 로그 변화
MACRO = [VKOSPI_CHG, *BONDS]  # 관계 분석에 덧붙이는 변수 (수익률·변화 기준)
WAVELET_BANDS = [(4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256)]  # 주기 구간 (거래일)
WAVELET_SIMS = 200  # 코히어런스 기준선(무관한 두 계열)을 구하는 모의실험 횟수

# ---- 창 길이·시차 ----
WINDOWS = (5, 20, 60, 120)
BETA_WINDOW = 60
ROLL_CORR_WINDOWS = (20, 60)
GARCH_MIN_OBS = 250
GARCH_REFIT_EVERY = 63  # 약 3개월마다 다시 추정 (그 사이에는 모수를 고정)
ZSCORE_WINDOW = 250  # 위험선호 지표를 표준화할 때 쓰는 과거 창
VAR_MAXLAG = 5
GFEVD_H = 10
ROLL_CONN_WINDOW = 250
ROLL_CONN_STEP = 5
ROLL_CONN_LAG = 1
LABEL_HORIZONS = (1, 20, 60)
COINT_PAIRS = [("코스피", "코스닥"), ("코스피 대형주", "코스피 소형주"), ("코스피 200", "코스닥 150"), ("전기전자", "화학")]
FDR_ALPHA = 0.05

# ---- 분석별 최소 표본 (거래일) ----
MIN_OBS = {"A": 60, "B": 80, "C": 100, "D": 250, "E": 120, "F": 120, "F_rolling": 250, "G": 500, "H": 500, "I": 250}
"""설정 파일과 데이터 로더. KRX 7종에서 만든 하루 단위 표를 읽어 실험용 표로 정리합니다."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict:
    """configs/experiment.yaml 을 읽습니다."""
    cfg_path = Path(path) if path else ROOT / "configs" / "experiment.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg["root"] = str(ROOT)
    return cfg


def source_csv(cfg: dict) -> Path:
    """원본 하루 단위 표의 위치. auto 이면 backend/data_paths.py 의 가공 폴더를 씁니다."""
    src = cfg["data"]["source_csv"]
    if src != "auto" and not src.startswith("processed:"):
        return Path(src)
    backend = ROOT.parent
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    from data_paths import PROCESSED_DIR

    # "processed:파일이름" 이면 가공 폴더의 그 파일, auto 이면 KOSPI 하루 단위 표
    return PROCESSED_DIR / (src.split(":", 1)[1] if src != "auto" else "kospi_daily_2016_2026.csv")


def processed_file(name: str) -> Path:
    """'processed:파일이름' 을 가공 폴더 안의 경로로 바꿉니다."""
    backend = ROOT.parent
    if str(backend) not in sys.path:
        sys.path.insert(0, str(backend))
    from data_paths import PROCESSED_DIR

    return PROCESSED_DIR / name.split(":", 1)[1] if name.startswith("processed:") else Path(name)


def external_feature(dates: pd.Series, spec: dict) -> np.ndarray:
    """다른 시장(예: 미국) 자료에서 만든 변수. 미래 정보가 섞이지 않게 날짜를 엄격히 맞춥니다.

    거래일 t 의 값에는 't 보다 앞선 날짜'의 마지막 값만 씁니다. 미국 장은 한국 시각으로 다음 날 새벽에 끝나므로,
    미국 날짜 t 의 종가는 한국 거래일 t 의 장 마감 때 아직 알 수 없기 때문입니다.
    값은 그렇게 붙인 수준(level)의 로그 차이입니다. 한국이 며칠 쉬면 그 사이 미국 움직임이 한 번에 더해집니다.
    """
    ext = pd.read_csv(processed_file(spec["file"]), parse_dates=["date"]).sort_values("date")
    level = ext[["date", spec["source"]]].dropna()
    left = pd.DataFrame({"date": pd.to_datetime(dates).to_numpy()})
    merged = pd.merge_asof(left, level, on="date", allow_exact_matches=False)  # 같은 날짜는 쓰지 않습니다
    return np.log(merged[spec["source"]]).diff().to_numpy()


def same_day_feature(dates: pd.Series, spec: dict) -> np.ndarray:
    """장 시작 전에 확정되는 하루 단위 피처(예: 증권사 리포트·공시에서 뽑은 비정형 피처)를 같은 날짜로 붙입니다.

    t 일 행은 t 일 09:00 이전 정보이고 예측은 t 일 장 마감 뒤에 하므로, 같은 날짜 값을 써도 미래 정보가 아닙니다.
    빈칸은 과거 값만으로 채웁니다: 직전 값(최대 5거래일), 그래도 비면 그날 이전 값들의 중간값.
    맨 앞의 채울 수 없는 날은 빈칸으로 남고, build_dataset 이 그 구간을 잘라 냅니다.
    shuffle_seed 가 있으면 날짜와 값의 연결을 끊은 '가짜 피처'를 만듭니다(같은 seed 면 모든 열이 같은 순서로 섞임).
    """
    path = processed_file(spec["file"])
    ext = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    ext["date"] = pd.to_datetime(ext["date"])
    s = ext.set_index("date")[spec["column"]].astype(float).reindex(pd.to_datetime(dates).to_numpy())
    if spec.get("shuffle_seed") is not None:
        inside = np.flatnonzero((s.index >= ext["date"].min()) & (s.index <= ext["date"].max()))
        s.iloc[inside] = s.iloc[np.random.default_rng(int(spec["shuffle_seed"])).permutation(inside)].to_numpy()
    s = s.ffill(limit=5)
    return s.fillna(s.expanding().median().shift(1)).to_numpy()


def build_dataset(cfg: dict) -> Path:
    """KRX 7종 하루 단위 표에서 타겟(종가)과 입력 변수 7개만 뽑아 parquet 로 저장합니다."""
    d = cfg["data"]
    raw = pd.read_csv(source_csv(cfg), parse_dates=["date"]).sort_values("date")
    out = pd.DataFrame({d["date_col"]: raw["date"], d["target_col"]: raw["close"]})
    for name, spec in d["features"].items():
        if spec.get("kind") == "same_day":
            out[name] = same_day_feature(raw["date"], spec)
        else:
            out[name] = external_feature(raw["date"], spec) if "file" in spec else raw[spec["source"]].to_numpy()
    if "short_value" in raw:  # 공매도 금액이 비어 있거나 0 인 날은 결측으로 둡니다.
        out.loc[~(raw["short_value"] > 0).to_numpy(), "short_r"] = np.nan
    if d.get("start_date"):  # 자료의 시작을 제한할 때 (예: 2026년에만 있는 피처를 시험할 때)
        out = out[out[d["date_col"]] >= pd.Timestamp(d["start_date"])]
    first = out.dropna().index.min()  # 모든 변수가 있는 첫 거래일부터
    out = out.loc[first:].reset_index(drop=True)
    path = ROOT / d["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def load_dataset(cfg: dict) -> pd.DataFrame:
    """실험용 표를 읽습니다(색인=날짜, 오름차순). 파일이 없으면 먼저 만듭니다."""
    d = cfg["data"]
    path = ROOT / d["path"]
    if not path.exists():
        build_dataset(cfg)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, parse_dates=[d["date_col"]])
    df = df.sort_values(d["date_col"]).set_index(d["date_col"])
    if df.index.duplicated().any():
        raise ValueError("날짜가 중복됩니다.")
    return df


def feature_labels(cfg: dict) -> dict[str, str]:
    """변수 이름 -> 한글 설명."""
    return {k: v["label"] for k, v in cfg["data"]["features"].items()}

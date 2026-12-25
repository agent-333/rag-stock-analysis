"""명령 한 번으로 자료 수집 → 예측 읽기 → 리포트 작성·검사 → HTML 저장까지 합니다.

실행: cd backend && .venv/bin/python -m app.daily              # 오늘: 뉴스·지수를 새로 받고 만듦 (아침 8시 넘어서)
      .venv/bin/python -m app.daily 2026-12-01                # 지난 날짜: DB 에 있는 자료로 만듦
      .venv/bin/python -m app.daily 2026-12-28                # 다음 평일: 새로 받아 미리보기로 만듦 (평일은 저녁 7시부터)
      .venv/bin/python -m app.daily 2026-12-01 --new          # 저장된 리포트를 새로 써서 바꿈 (예측 파일이 바뀌었을 때)
이미 만든 리포트가 DB 에 있으면 그대로 꺼내 씁니다 (Claude 요금 없음). 새로 쓰면 Claude 요금이 듭니다.
예측은 DATA_DIR/예측/kospi_forecast.csv 에서 읽습니다 (모양은 app/report/predict.py 맨 위).
"""
import argparse
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

import anthropic
from fastapi import HTTPException

from app.main import KST, check_date
from app.report.charts import build_charts
from app.report.graph import generate_report
from app.report.render import render
from app.report.store import load_report, save_report

BACKEND = Path(__file__).resolve().parents[1]
COLLECT = {"뉴스": "app.ingest.news", "지수·금리·환율·수급": "app.ingest.refresh_index"}
READY_HOUR = 8  # 리포트가 쓰는 뉴스의 마감 시각(한국). 그 전에 만든 오늘 리포트는 자료가 덜 들어와 저장하지 않음


def collect() -> list[str]:
    """오늘 자료를 받습니다. 하나가 실패해도 나머지는 계속하고, 실패한 이름을 돌려줍니다."""
    failed = []
    for name, module in COLLECT.items():
        print(f"[수집] {name}", flush=True)
        if subprocess.run([sys.executable, "-m", module], cwd=BACKEND).returncode:
            failed.append(name)
    return failed


def run(as_of: date, out: Path, new: bool = False) -> dict:
    """as_of 아침 리포트를 HTML 로 저장하고 리포트 내용을 돌려줍니다."""
    now = datetime.now(KST)
    today = now.date()
    failed = collect() if as_of >= today else []
    check_date(as_of)
    body = None if new else load_report(as_of)
    if body:
        print("[리포트] 저장된 리포트를 씁니다")
    else:
        print("[리포트] 새로 씁니다 (1~2분)", flush=True)
        body = generate_report(as_of)
        if body["check"]["passed"] and (as_of < today or (as_of == today and now.hour >= READY_HOUR and not failed)):
            save_report(as_of, body)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(body, build_charts(as_of)), encoding="utf-8")
    print(f"[저장] {out}")
    for w in warnings(body, failed):
        print(f"[주의] {w}")
    return body


def warnings(body: dict, failed: list[str]) -> list[str]:
    """사람이 보고 판단해야 할 점."""
    w = [f"{name} 수집에 실패해 새 자료가 빠졌을 수 있습니다." for name in failed]
    if body.get("preview"):
        w.append(f"{body['preview']}에 만든 미리보기입니다. DB 에 저장하지 않았으니 아침 8시 뒤에 다시 만드세요.")
    if not body["prediction"]["horizons"]:
        w.append(f"예측 파일에 base_date {body['base_date']} 행이 없어 예측 범위가 비어 있습니다.")
    if not body["check"]["passed"]:
        w.append(f"검사를 통과하지 못해 DB 에 저장하지 않았습니다: {body['check']['errors']}")
    if body["check"].get("writer") == "코드":
        w.append("Claude 를 쓸 수 없어 코드가 쓴 문장입니다. DB 에 저장하지 않았습니다.")
    return w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("as_of", nargs="?", type=date.fromisoformat, default=datetime.now(KST).date(), help="리포트 날짜 (없으면 오늘)")
    ap.add_argument("--out", type=Path, help="저장할 HTML (없으면 backend/output/)")
    ap.add_argument("--new", action="store_true", help="저장된 리포트를 쓰지 않고 새로 씀")
    args = ap.parse_args()
    try:
        run(args.as_of, args.out or BACKEND / "output" / f"AI 아침 시황 리포트 {args.as_of}.html", args.new)
    except HTTPException as e:
        raise SystemExit(f"리포트를 만들지 않았습니다: {e.detail}") from None
    except (RuntimeError, anthropic.APIError) as e:
        raise SystemExit(f"리포트 생성에 실패했습니다 ({type(e).__name__}). 잠시 뒤 다시 실행해 주세요.") from e


if __name__ == "__main__":
    main()

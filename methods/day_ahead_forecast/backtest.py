"""前一天預測的回測：留一場颱風（2024–2026 的 9 天），以及只用 2024 的颱風預測 2026 的 4 天。

輸出 results/wape_summary.csv、results/wape_per_day.csv
用法：.venv/bin/python -I methods/day_ahead_forecast/backtest.py [--forecast-dir data/raw/forecast_previous_runs]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I 不會把程式所在的資料夾放進搜尋路徑
from config import CLOSURE_DAYS, DAYS_2026, FORECAST_DIR, FULL_SERVICE_DAYS, RESULTS_DIR, TYPHOON_DATES
from data import ACTUAL, EVENT, VALID
from model import day_ahead, leave_one_typhoon_out, prepare, train_on_2024, wape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast-dir", default=FORECAST_DIR)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    old_days = prepare(args.forecast_dir)
    loto = day_ahead(leave_one_typhoon_out(old_days))
    to_2026 = day_ahead(train_on_2024(old_days))

    summary = pd.DataFrame([
        {"驗證方式": "留一場颱風", "哪幾天": "全部 9 天", "WAPE": wape(TYPHOON_DATES, loto)},
        {"驗證方式": "留一場颱風", "哪幾天": "整天有車 5 天", "WAPE": wape(FULL_SERVICE_DAYS, loto)},
        {"驗證方式": "留一場颱風", "哪幾天": "有停駛 4 天", "WAPE": wape(CLOSURE_DAYS, loto)},
        {"驗證方式": "2024 → 2026", "哪幾天": "2026 的 4 天", "WAPE": wape(DAYS_2026, to_2026)},
    ])
    summary.to_csv(RESULTS_DIR / "wape_summary.csv", index=False, encoding="utf-8-sig")
    print("## 前一天的預測（逐站逐時 WAPE，108 站 × 6 時到隔天 1 時）")
    print(summary.round(3).to_string(index=False))

    per_day = pd.DataFrame({
        "颱風": {d: EVENT[d] for d in TYPHOON_DATES},
        "實際人數": {d: ACTUAL[d][VALID[d]].sum() for d in TYPHOON_DATES},
        "留一場颱風 WAPE": {d: wape([d], loto) for d in TYPHOON_DATES},
        "留一場颱風 預測÷實際": {d: loto[d][VALID[d]].sum() / ACTUAL[d][VALID[d]].sum() for d in TYPHOON_DATES},
        "2024 → 2026 WAPE": {d: wape([d], to_2026) for d in DAYS_2026},
    })
    per_day.index.name = "日期"
    per_day.to_csv(RESULTS_DIR / "wape_per_day.csv", encoding="utf-8-sig")
    print("\n每一天")
    print(per_day.round(3).to_string())


if __name__ == "__main__":
    main()

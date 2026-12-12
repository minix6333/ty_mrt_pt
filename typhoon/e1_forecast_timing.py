"""實驗 1：previous_day1 用的是哪一次 run，前一天 20 時拿不拿得到。

用 2026 兩場颱風（Single Runs 有存檔）核對：把 previous_day1、previous_day2 每個小時的值，
和各次 run 在同一個小時的值比，找出完全相同的那次 run，看它的初始時間離這個小時多遠。

輸出 results/e1_run_lead.csv、results/e1_day_rain.csv
用法：.venv/bin/python -I typhoon/e1_forecast_timing.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DAYS_2026, RESULTS_DIR, TYPHOON_DATES, WEATHER_MODELS
from forecast import available, previous_runs, single_runs


def matched_run_lead():
    """每個 (模式, lead, 目標小時)：值完全相同的 run 的初始時間（換成臺北時間）離目標小時幾小時。"""
    runs = single_runs()
    runs["init_local"] = runs.run + pd.Timedelta(8, "h")
    prev = previous_runs()
    prev = prev[prev.time.dt.normalize().isin(pd.to_datetime(DAYS_2026))]
    merged = prev.merge(runs, on=["time", "zone", "model"], suffixes=("", "_run"))
    rows = []
    for variable in ("rain", "gust"):
        x = merged[merged[variable].notna() & merged[f"{variable}_run"].notna()]
        same = x[np.isclose(x[variable], x[f"{variable}_run"], atol=1e-6)].copy()
        same["lead_hours"] = (same.time - same.init_local) / pd.Timedelta(1, "h")
        # 同一格可能和好幾次 run 相同（例如都是 0），取最新的那次
        best = same.groupby(["model", "lead", "zone", "time"]).lead_hours.min().reset_index()
        best["hour"] = best.time.dt.hour
        table = best.groupby(["model", "lead", "hour"]).lead_hours.agg(lambda s: s.mode().iloc[0]).unstack("hour")
        table.insert(0, "variable", variable)
        rows.append(table)
    return pd.concat(rows)


def day_rain_table():
    """各種時間來源的 4 模式平均全天雨量（6–23 時，mm）。"""
    rows = {}
    for d in TYPHOON_DATES:
        row = {}
        for source in ("pd1", "late", "safe", "run_late", "run_safe", "pd2"):
            totals = [available(d, source, m, "rain").iloc[6:24].sum(min_count=1) for m in WEATHER_MODELS]
            row[source] = np.nanmean(totals) if np.isfinite(totals).any() else np.nan
        rows[d] = row
    return pd.DataFrame(rows).T


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    lead = matched_run_lead()
    lead.to_csv(RESULTS_DIR / "e1_run_lead.csv", encoding="utf-8-sig")
    print("## 和 previous_dayN 相同的 run：初始時間（臺北時間）離目標小時幾小時")
    print(lead.to_string())
    rain = day_rain_table()
    rain.index.name = "日期"
    rain.to_csv(RESULTS_DIR / "e1_day_rain.csv", encoding="utf-8-sig")
    print("\n## 4 模式平均的全天雨量（mm）")
    print(rain.round(0).to_string())


if __name__ == "__main__":
    main()

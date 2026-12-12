"""整合版的回測：前一天預測，加上當天用實際停駛和全網人數修正。和原本的做法（methods/）並排。

兩種驗證：留一場颱風（2024–2026 的 9 天），以及只用 2024 的颱風預測 2026 的 4 天。
當天修正的全網人數用每月公布的 OD（9 天都有）；儀表板有資料的 7 天另外用儀表板算一次。

輸出 results/wape_summary.csv、wape_per_day.csv、wape_by_horizon.csv、dashboard_vs_od.csv
用法：.venv/bin/python -I typhoon/backtest.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab
import model as M
import update as U
from config import CLOSURE_DAYS, DAYS_2026, FULL_SERVICE_DAYS, RESULTS_DIR, TYPHOON_DATES
from dashboard import estimate_network
from data import ACTUAL, CELL_HOUR, EVENT, N_STATIONS, VALID
from model import INTEGRATED, INTEGRATED_LATE, ORIGINAL

HOURLY = range(7, 24)
THREE_TIMES = (10, 14, 18)
HORIZONS = ((99, "剩下整天"), (3, "未來 3 小時"), (1, "下一小時"))


def scores(loto, to2026):
    return {"留一場 9 天": M.wape(TYPHOON_DATES, loto), "留一場：有停駛 4 天": M.wape(CLOSURE_DAYS, loto),
            "留一場：整天有車 5 天": M.wape(FULL_SERVICE_DAYS, loto), "2024 → 2026 的 4 天": M.wape(DAYS_2026, to2026)}


def summary_table(results, od):
    rows = {}
    for name, result in results.items():
        rows[(name, "前一天預測")] = scores(result["loto"], result["to2026"])
    cases = (("原本的做法", "ratio", "當天修正（9 時起每小時）", range(9, 24)),
             ("原本的做法", "ratio", "當天修正（10、14、18 時）", THREE_TIMES),
             ("整合版", "kalman", "當天修正（7 時起每小時）", HOURLY),
             ("整合版", "kalman", "當天修正（10、14、18 時）", THREE_TIMES))
    for name, method, label, hours in cases:
        result = results[name]
        update = {which: lab.updater(result, which, od, method) for which in ("loto", "to2026")}
        rows[(name, label)] = scores(lab.intraday(result, "loto", update["loto"], hours),
                                     lab.intraday(result, "to2026", update["to2026"], hours))
    return pd.DataFrame(rows).T


def per_day_table(results, od, dashboard):
    original, integrated = results["原本的做法"], results["整合版"]
    updated = lab.intraday(integrated, "loto", lab.updater(integrated, "loto", od), HOURLY)
    by_dashboard = lab.intraday(integrated, "loto", lab.updater(integrated, "loto", dashboard), HOURLY, list(dashboard))
    M.prepare(INTEGRATED)
    total = lambda pred, d: pred[d][VALID[d]].sum() / ACTUAL[d][VALID[d]].sum()
    table = pd.DataFrame({
        "颱風": {d: EVENT[d] for d in TYPHOON_DATES},
        "原本 前一天": {d: M.wape([d], original["loto"]) for d in TYPHOON_DATES},
        "整合版 前一天": {d: M.wape([d], integrated["loto"]) for d in TYPHOON_DATES},
        "整合版 前一天 預測÷實際": {d: total(integrated["loto"], d) for d in TYPHOON_DATES},
        "整合版 當天修正": {d: M.wape([d], updated) for d in TYPHOON_DATES},
        "整合版 當天修正（儀表板）": {d: M.wape([d], by_dashboard) for d in dashboard},
    })
    table.index.name = "日期"
    return table


def horizon_table(result, od):
    """在 u 時修正一次後，往後看不同距離的 WAPE（留一場 9 天）。"""
    update = lab.updater(result, "loto", od)
    base = result["loto"]
    M.prepare(result["spec"])
    rows = []
    for u in (8, 10, 12, 14, 16, 18, 20):
        for horizon, label in HORIZONS:
            error = {"不修正": 0.0, "修正": 0.0}
            total = 0.0
            for d in TYPHOON_DATES:
                future = VALID[d] & (CELL_HOUR >= u) & (CELL_HOUR < u + horizon)
                total += ACTUAL[d][future].sum()
                error["不修正"] += np.abs(ACTUAL[d] - base[d])[future].sum()
                error["修正"] += np.abs(ACTUAL[d] - update(d, u))[future].sum()
            rows.append({"現在幾時": u, "看多遠": label, **{k: v / total for k, v in error.items()}})
    return pd.DataFrame(rows)


def dashboard_table(result, od, dashboard):
    days = list(dashboard)
    days_2026 = [d for d in DAYS_2026 if d in dashboard]
    rows = {}
    for source, network in (("城市儀表板", dashboard), ("每月公布的 OD", od)):
        update = {which: lab.updater(result, which, network) for which in ("loto", "to2026")}
        for label, hours in (("7 時起每小時", HOURLY), ("10、14、18 時", THREE_TIMES)):
            rows[(source, label)] = {
                f"留一場（儀表板有資料的 {len(days)} 天）": M.wape(days, lab.intraday(result, "loto", update["loto"], hours, days)),
                f"2024 → 2026（{len(days_2026)} 天）": M.wape(days_2026, lab.intraday(result, "to2026", update["to2026"], hours, days_2026))}
    return pd.DataFrame(rows).T


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 300)
    pd.set_option("display.unicode.east_asian_width", True)
    results = {"原本的做法": lab.run(ORIGINAL), "整合版": lab.run(INTEGRATED), "整合版（late）": lab.run(INTEGRATED_LATE)}
    M.prepare(INTEGRATED)
    od = {d: U.od_network(d) for d in TYPHOON_DATES}
    dashboard, _ = estimate_network(TYPHOON_DATES)

    summary = summary_table(results, od)
    summary.to_csv(RESULTS_DIR / "wape_summary.csv", encoding="utf-8-sig")
    print(f"## 逐站逐時 WAPE（%，{N_STATIONS} 站 × 6 時到隔天 1 時）")
    print((summary * 100).round(1).to_string())

    per_day = per_day_table(results, od, dashboard)
    per_day.to_csv(RESULTS_DIR / "wape_per_day.csv", encoding="utf-8-sig")
    print("\n## 每一天（留一場颱風；當天修正是 7 時起每小時）")
    print(per_day.round(3).to_string())

    horizon = horizon_table(results["整合版"], od)
    horizon.to_csv(RESULTS_DIR / "wape_by_horizon.csv", index=False, encoding="utf-8-sig")
    print("\n## 整合版在某個時間點修正一次，往後看不同距離（留一場 9 天）")
    print(horizon.pivot(index="現在幾時", columns="看多遠", values=["不修正", "修正"]).round(3).to_string())

    check = dashboard_table(results["整合版"], od, dashboard)
    check.to_csv(RESULTS_DIR / "dashboard_vs_od.csv", encoding="utf-8-sig")
    print("\n## 全網人數用城市儀表板或每月公布的 OD（整合版）")
    print((check * 100).round(1).to_string())


if __name__ == "__main__":
    main()

"""當天修正的回測：前一天的預測（留一場颱風），當天用實際停駛和城市儀表板的全網人數修正。

儀表板的歷史從 2024-09-23 起，主要結果是 2024-10 以後的 7 天。9 天的結果用每月公布的 OD 算全網人數
（兩者在 7 天上的結果相同），才能包含凱米。

輸出 results/dashboard_vs_od.csv、wape_summary.csv、wape_per_day.csv、wape_by_horizon.csv
用法：.venv/bin/python -I methods/intraday_update/backtest.py [--forecast-dir data/raw/forecast_previous_runs]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I 不會把程式所在的資料夾放進搜尋路徑
from config import CLOSURE_DAYS, DAYS_2026, FORECAST_DIR, FULL_SERVICE_DAYS, RESULTS_DIR, TYPHOON_DATES
from dashboard import N_DASHBOARD, conversion_ratio, dashboard_hourly, estimate_network, od_hourly_total
from data import ACTUAL, CELL_HOUR, TYPHOON_ROW, VALID
from model import day_ahead, leave_one_typhoon_out, prepare, train_on_2024, wape
from update import make_updater, od_network

SCHEDULES = (("10、14、18 時", (10, 14, 18)), ("8 時起每 2 小時", range(8, 24, 2)), ("9 時起每小時", range(9, 24)))
HORIZONS = ((99, "剩下整天"), (3, "未來 3 小時"), (1, "下一小時"))


def apply_updates(d, base, update, hours):
    """在 hours 各修正一次，每個時段用最近一次修正的結果。"""
    q = base.copy()
    for u in hours:
        q = np.where(CELL_HOUR >= u, update(d, u), q)
    return q


def whole_day_wape(days, base, update, hours):
    """回傳 (整天的 WAPE, {日期: 整天的 WAPE})。"""
    error = total = 0.0
    per_day = {}
    for d in days:
        q = apply_updates(d, base[d], update, hours)
        valid = VALID[d]
        day_error = np.abs(ACTUAL[d] - q)[valid].sum()
        per_day[d] = day_error / ACTUAL[d][valid].sum()
        error += day_error
        total += ACTUAL[d][valid].sum()
    return error / total, per_day


def wape_summary(cases):
    """cases：[(全網人數來源, 哪幾天, 日期, 前一天的預測, 修正函式)]。每個修正時間一列。"""
    rows = []
    for source, label, days, base, update in cases:
        for schedule, hours in SCHEDULES:
            rows.append({"全網人數來源": source, "哪幾天": label, "修正時間": schedule,
                         "不修正": wape(days, base), "修正後": whole_day_wape(days, base, update, hours)[0]})
    return pd.DataFrame(rows)


def wape_per_day(base, columns):
    """columns：{欄名: (日期, 修正函式, 修正時間)}。第一欄是不修正。"""
    table = {"不修正": {d: wape([d], base) for d in base}}
    for name, (days, update, hours) in columns.items():
        table[name] = whole_day_wape(days, base, update, hours)[1]
    table = pd.DataFrame(table)
    table.index.name = "日期"
    return table


def wape_by_horizon(methods, days):
    """在 u 時修正一次後，往後看不同距離的 WAPE。methods：{名稱: fn(d, u)}。"""
    rows = []
    for u in (8, 9, 10, 12, 14, 16, 18, 20):
        for horizon, label in HORIZONS:
            errors = {}
            total = 0.0
            for d in days:
                future = VALID[d] & (CELL_HOUR >= u) & (CELL_HOUR < u + horizon)
                total += ACTUAL[d][future].sum()
                for name, fn in methods.items():
                    errors[name] = errors.get(name, 0.0) + np.abs(ACTUAL[d] - fn(d, u))[future].sum()
            rows.append({"現在幾時": u, "看多遠": label, **{k: v / total for k, v in errors.items()}})
    return pd.DataFrame(rows)


def check_dashboard(estimate, checks):
    """儀表板換算後的每小時全網人數對上每月公布的 OD。"""
    days = list(estimate)
    checks.to_csv(RESULTS_DIR / "dashboard_vs_od.csv", index=False, encoding="utf-8-sig")
    print("## 儀表板「出站」換算的每小時全網人數 vs 每月公布的 OD")
    print(checks.round(3).to_string(index=False))

    def error(name, shift):
        err = tot = 0.0
        for d in days:
            actual = od_hourly_total(TYPHOON_ROW[d])
            err += np.abs(actual - dashboard_hourly(d, name, shift) * conversion_ratio(d, name, shift)[0]).sum()
            tot += actual.sum()
        return err / tot

    actual_total = sum(od_hourly_total(TYPHOON_ROW[d]).sum() for d in days)
    exit_error = sum(np.abs(od_hourly_total(TYPHOON_ROW[d]) - estimate[d][:N_DASHBOARD]).sum() for d in days) / actual_total
    print(f"  {len(days)} 天合計的每小時誤差：出站 {exit_error:.3f}；進站往後移半小時 {error('進站', 1):.3f}、不移 {error('進站', -29):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--forecast-dir", default=FORECAST_DIR)
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    old_days = prepare(args.forecast_dir)
    params = leave_one_typhoon_out(old_days)
    params_2026 = train_on_2024(old_days)
    base = day_ahead(params)
    base_2026 = day_ahead(params_2026)
    estimate, checks = estimate_network(TYPHOON_DATES)
    od = {d: od_network(d) for d in TYPHOON_DATES}
    dashboard_days = list(estimate)
    dashboard_2026 = [d for d in DAYS_2026 if d in estimate]
    print("儀表板沒有資料：", [d for d in TYPHOON_DATES if d not in estimate])
    check_dashboard(estimate, checks)

    by_dashboard = make_updater(params, estimate)
    by_od = make_updater(params, od)
    by_dashboard_2026 = make_updater(params_2026, estimate)

    n = len(dashboard_days)
    summary = wape_summary([
        ("儀表板", f"儀表板有資料的 {n} 天", dashboard_days, base, by_dashboard),
        ("每月公布的 OD", f"儀表板有資料的 {n} 天", dashboard_days, base, by_od),
        ("每月公布的 OD", "全部 9 天", TYPHOON_DATES, base, by_od),
        ("每月公布的 OD", "有停駛 4 天", CLOSURE_DAYS, base, by_od),
        ("每月公布的 OD", "整天有車 5 天", FULL_SERVICE_DAYS, base, by_od),
        ("儀表板", f"2024 → 2026（{len(dashboard_2026)} 天）", dashboard_2026, base_2026, by_dashboard_2026),
    ])
    summary.to_csv(RESULTS_DIR / "wape_summary.csv", index=False, encoding="utf-8-sig")
    print("\n## 整天的 WAPE（留一場颱風，逐站逐時）")
    print(summary.round(3).to_string(index=False))

    per_day = wape_per_day(base, {
        "儀表板 10、14、18 時": (dashboard_days, by_dashboard, (10, 14, 18)),
        "儀表板 9 時起每小時": (dashboard_days, by_dashboard, range(9, 24)),
        "每月公布的 OD 9 時起每小時": (TYPHOON_DATES, by_od, range(9, 24)),
    })
    per_day.to_csv(RESULTS_DIR / "wape_per_day.csv", encoding="utf-8-sig")
    print("\n## 每一天")
    print(per_day.round(3).to_string())

    horizon = wape_by_horizon({"不修正": lambda d, u: base[d], "儀表板": by_dashboard, "每月公布的 OD": by_od}, dashboard_days)
    horizon.to_csv(RESULTS_DIR / "wape_by_horizon.csv", index=False, encoding="utf-8-sig")
    print(f"\n## 在某個時間點修正一次，往後看不同距離（{n} 天）")
    for _, label in HORIZONS:
        print(label)
        print(horizon[horizon["看多遠"] == label].drop(columns="看多遠").round(3).to_string(index=False))


if __name__ == "__main__":
    main()

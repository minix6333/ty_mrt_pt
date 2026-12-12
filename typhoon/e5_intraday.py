"""實驗 5：當天修正。兩種修正方法 × 兩種前一天預測，再看修正時間和全網人數的來源。

- e5_methods.csv      前一天預測（原本、整合版）× 修正方法（最近兩小時的比例、卡爾曼濾波）× 修正時間
- e5_dashboard.csv    全網人數用城市儀表板或每月公布的 OD（儀表板有資料的 7 天）
- e5_kalman.csv       各回測估出來的卡爾曼參數

全網人數除了 e5_dashboard.csv 以外都用每月公布的 OD（9 天都有）。
用法：.venv/bin/python -I typhoon/e5_intraday.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab
import model as M
import update as U
from config import CLOSURE_DAYS, DAYS_2026, FULL_SERVICE_DAYS, RESULTS_DIR, TYPHOON_DATES
from dashboard import estimate_network
from model import INTEGRATED, INTEGRATED_LATE, ORIGINAL

SCHEDULES = {"7 時起每小時": range(7, 24), "9 時起每小時": range(9, 24), "10、14、18 時": (10, 14, 18)}
DAY_AHEAD = {"原本的前一天預測": ORIGINAL, "整合版": INTEGRATED, "整合版（late）": INTEGRATED_LATE}
METHODS = {"最近兩小時的比例": "ratio", "卡爾曼濾波": "kalman"}


def methods_table(results, od):
    rows = {}
    for name, result in results.items():
        rows[(name, "不修正", "")] = {"留一 9 天": M.wape(TYPHOON_DATES, result["loto"]),
                                      "留一 停駛 4 天": M.wape(CLOSURE_DAYS, result["loto"]),
                                      "留一 有車 5 天": M.wape(FULL_SERVICE_DAYS, result["loto"]),
                                      "2024→2026": M.wape(DAYS_2026, result["to2026"])}
        for method_name, method in METHODS.items():
            update = {which: lab.updater(result, which, od, method) for which in ("loto", "to2026")}
            for schedule, hours in SCHEDULES.items():
                loto = lab.intraday(result, "loto", update["loto"], hours)
                to2026 = lab.intraday(result, "to2026", update["to2026"], hours)
                rows[(name, method_name, schedule)] = {
                    "留一 9 天": M.wape(TYPHOON_DATES, loto), "留一 停駛 4 天": M.wape(CLOSURE_DAYS, loto),
                    "留一 有車 5 天": M.wape(FULL_SERVICE_DAYS, loto), "2024→2026": M.wape(DAYS_2026, to2026)}
    return pd.DataFrame(rows).T


def dashboard_table(result, od):
    M.prepare(result["spec"])
    estimate, _ = estimate_network(TYPHOON_DATES)
    days = list(estimate)
    days_2026 = [d for d in DAYS_2026 if d in estimate]
    rows = {}
    for source, network in (("城市儀表板", estimate), ("每月公布的 OD", od)):
        update = {which: lab.updater(result, which, network) for which in ("loto", "to2026")}
        for schedule, hours in SCHEDULES.items():
            rows[(source, schedule)] = {
                f"留一場（儀表板有資料的 {len(days)} 天）": M.wape(days, lab.intraday(result, "loto", update["loto"], hours, days)),
                f"2024→2026（{len(days_2026)} 天）": M.wape(days_2026, lab.intraday(result, "to2026", update["to2026"], hours, days_2026))}
    return pd.DataFrame(rows).T


def kalman_table(results):
    rows = {}
    for name, result in results.items():
        for which, label in (("loto", "留一場，考題是"), ("to2026", "2024→2026")):
            seen = {}
            for d, k in lab.kalman_params(result, which).items():
                seen.setdefault(k, M.EVENT[d] if which == "loto" else "")
            for k, event in seen.items():
                rows[(name, f"{label}{event}")] = k._asdict()
    return pd.DataFrame(rows).T


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 300)
    pd.set_option("display.unicode.east_asian_width", True)
    results = {name: lab.run(spec) for name, spec in DAY_AHEAD.items()}
    M.prepare(ORIGINAL)
    od = {d: U.od_network(d) for d in TYPHOON_DATES}

    table = methods_table(results, od)
    table.to_csv(RESULTS_DIR / "e5_methods.csv", encoding="utf-8-sig")
    print("## 前一天預測 × 修正方法 × 修正時間（整天的逐站逐時 WAPE，%）")
    print((table * 100).round(1).to_string())

    table = dashboard_table(results["整合版"], od)
    table.to_csv(RESULTS_DIR / "e5_dashboard.csv", encoding="utf-8-sig")
    print("\n## 全網人數的來源（整合版＋卡爾曼濾波，%）")
    print((table * 100).round(1).to_string())

    table = kalman_table(results)
    table.to_csv(RESULTS_DIR / "e5_kalman.csv", encoding="utf-8-sig")
    print("\n## 卡爾曼參數")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()

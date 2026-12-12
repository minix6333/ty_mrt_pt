"""實驗 6：環狀線和廣慈/奉天宮加進來之後。

環狀線 11 站由新北捷運營運，北捷的資料只有「從環狀線進站、在北捷的站出站」的旅次。這邊看三件事：

- e6_closure_hours.csv     北捷高架段停駛的日子，環狀線實際有沒有跟著停（從人數看）
- e6_closure_rule.csv      預報判斷停駛時，環狀線要不要跟著北捷的高架段一起停（typhoon_patch 的做法是一起停）
- e6_station_groups.csv    北捷 108 站、環狀線 11 站、廣慈/奉天宮各自的誤差

用法：.venv/bin/python -I typhoon/e6_circular_line.py（要在 120 站的範圍下跑）
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab
import model as M
import update as U
from config import CIRCULAR_LINE, CLOSURE_DAYS, DAYS_2026, NEW_STATIONS, RESULTS_DIR, STATION_COUNT, TYPHOON_DATES
from data import (ACTUAL, BASELINE, CELL_STATION, CIRCULAR_INDEX, CLOSED, ELEVATED_INDEX, HOURS, METRO_STATIONS, N_HOURS,
                  N_STATIONS, STATION_INDEX, VALID)
from model import INTEGRATED, ORIGINAL

GROUPS = {"北捷 108 站": [STATION_INDEX[s] for s in METRO_STATIONS], "環狀線 11 站": list(CIRCULAR_INDEX),
          "廣慈/奉天宮": [STATION_INDEX[s] for s in NEW_STATIONS], f"全部 {STATION_COUNT} 站": list(range(N_STATIONS))}
HOURLY = range(7, 24)
NEW_STATION_DAYS = ("2026-10-23", "2026-10-24")     # 廣慈/奉天宮通車後的颱風日


def hour_span(flags):
    """停駛的時段寫成「幾時–幾時」（出站時間；24、25 是隔天 0、1 時）。"""
    hours = HOURS[flags]
    return f"{hours.min()}–{hours.max()} 時" if len(hours) else "沒有停"


def closure_hours_table():
    """有停駛的日子：北捷高架段和環狀線各自停駛的時段，以及北捷高架段停駛的那幾個小時，環狀線的人數剩平常週日的幾成。"""
    rows = {}
    for d in CLOSURE_DAYS:
        closed = CLOSED[d].reshape(N_STATIONS, N_HOURS)
        actual = np.where(VALID[d], ACTUAL[d], 0).reshape(N_STATIONS, N_HOURS)
        base = np.where(VALID[d], BASELINE[d], 0).reshape(N_STATIONS, N_HOURS)
        metro_stop = closed[ELEVATED_INDEX].mean(0) >= 0.5
        circular_stop = closed[CIRCULAR_INDEX].mean(0) >= 0.5
        others = np.setdiff1d(GROUPS["北捷 108 站"], ELEVATED_INDEX)
        during = metro_stop & (HOURS <= 23)
        rows[d] = {"北捷高架段停駛": hour_span(metro_stop), "環狀線停駛": hour_span(circular_stop),
                   "北捷高架段停駛時，環狀線剩幾成": actual[CIRCULAR_INDEX][:, during].sum() / base[CIRCULAR_INDEX][:, during].sum(),
                   "同時段北捷其他站剩幾成": actual[others][:, during].sum() / base[others][:, during].sum()}
    table = pd.DataFrame(rows).T
    table.index.name = "日期"
    return table


def group_mask(stations, days):
    inside = np.isin(CELL_STATION, stations)
    return {d: VALID[d] & inside for d in days}


def closure_rule_table():
    """預報陣風達門檻時，環狀線跟不跟著停。看全部車站和只看環狀線的 WAPE。"""
    specs = {"環狀線不跟著停（整合版）": INTEGRATED, "環狀線跟北捷高架段一起停": replace(INTEGRATED, closure_circular=True)}
    rows = {}
    for name, spec in specs.items():
        result = lab.run(spec)
        circular = group_mask(GROUPS["環狀線 11 站"], TYPHOON_DATES)
        row = {"全部車站：留一 9 天": M.wape(TYPHOON_DATES, result["loto"]), "全部車站：2024→2026": M.wape(DAYS_2026, result["to2026"]),
               "環狀線：留一 9 天": M.wape(TYPHOON_DATES, result["loto"], circular),
               "環狀線：2024→2026": M.wape(DAYS_2026, result["to2026"], circular)}
        for d in CLOSURE_DAYS:
            row[f"環狀線：{d}"] = M.wape([d], result["loto"], circular)
        rows[name] = row
    return pd.DataFrame(rows).T


def station_group_table():
    """各組車站的 WAPE：原本的做法和整合版的前一天預測、整合版的當天修正（7 時起每小時）。"""
    results = {"原本的做法": lab.run(ORIGINAL), "整合版": lab.run(INTEGRATED)}
    M.prepare(INTEGRATED)
    od = {d: U.od_network(d) for d in TYPHOON_DATES}
    integrated = results["整合版"]
    updated = {which: lab.intraday(integrated, which, lab.updater(integrated, which, od), HOURLY) for which in ("loto", "to2026")}
    rows = {}
    for group, stations in GROUPS.items():
        mask = group_mask(stations, TYPHOON_DATES)
        share = sum(ACTUAL[d][mask[d]].sum() for d in TYPHOON_DATES) / sum(ACTUAL[d][VALID[d]].sum() for d in TYPHOON_DATES)
        rows[group] = {
            "占颱風日人數": share,
            "薔琵 2 天：實際 ÷ 平常週日": sum(ACTUAL[d][mask[d]].sum() for d in NEW_STATION_DAYS)
            / sum(BASELINE[d][mask[d]].sum() for d in NEW_STATION_DAYS),
            "原本 前一天：留一 9 天": M.wape(TYPHOON_DATES, results["原本的做法"]["loto"], mask),
            "原本 前一天：2024→2026": M.wape(DAYS_2026, results["原本的做法"]["to2026"], mask),
            "整合版 前一天：留一 9 天": M.wape(TYPHOON_DATES, integrated["loto"], mask),
            "整合版 前一天：2024→2026": M.wape(DAYS_2026, integrated["to2026"], mask),
            "整合版 當天修正：留一 9 天": M.wape(TYPHOON_DATES, updated["loto"], mask),
            "整合版 當天修正：2024→2026": M.wape(DAYS_2026, updated["to2026"], mask)}
    return pd.DataFrame(rows).T


def main():
    assert STATION_COUNT == 120, "這個實驗要在 120 站的範圍下跑"
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 300)
    pd.set_option("display.unicode.east_asian_width", True)
    M.prepare(INTEGRATED)

    table = closure_hours_table()
    table.to_csv(RESULTS_DIR / "e6_closure_hours.csv", encoding="utf-8-sig")
    print("## 有停駛的日子：北捷高架段和環狀線實際停駛的時段")
    print(table.to_string(float_format=lambda v: f"{v:.2f}"))

    table = closure_rule_table()
    table.to_csv(RESULTS_DIR / "e6_closure_rule.csv", encoding="utf-8-sig")
    print("\n## 預報判斷停駛時，環狀線跟不跟著停（前一天預測的 WAPE，%）")
    print((table * 100).round(1).T.to_string())

    table = station_group_table()
    table.to_csv(RESULTS_DIR / "e6_station_groups.csv", encoding="utf-8-sig")
    print("\n## 各組車站的 WAPE（%）")
    print((table * 100).round(1).T.to_string())


if __name__ == "__main__":
    main()

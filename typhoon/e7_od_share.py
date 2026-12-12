"""實驗 7：停駛時要不要調整還開著的站（OD 的停駛調整）。

原本的做法在某些站停駛的小時，讓還開著的站乘上 φ：平常週日從這一站出發的旅次裡，目的地沒停駛的比例。
整合版拿掉了這一項。這邊看它為什麼幾乎沒作用：

- e7_od_effect.csv     用不用 OD × 四種情況（前一天、停駛已知、停駛和每小時全網人數都已知、當天修正）。
                       「受影響的格子」是有站停駛的小時裡、還開著的站，OD 只會改到這些格子。
- e7_od_per_day.csv    每一天的前一天預測（留一場）：WAPE、預測總數 ÷ 實際總數，以及預報判斷和實際的停駛時段。
- e7_od_stations.csv   同一小時內比較各站：比預期少了多少，和 φ 有沒有關係（加權斜率、R²）。
                       只看當天整天都沒停駛的站。斜率 1 代表 φ 完全說對，0 代表沒關係。
- e7_od_examples.csv   長時間停駛的兩天：φ 最低的站和比預期多最多的站（都和同一小時的其他站比）。

用法：.venv/bin/python -I typhoon/e7_od_share.py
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
from config import CLOSURE_DAYS, DAYS_2026, RESULTS_DIR, TYPHOON_DATES
from data import ACTUAL, BASELINE, CELL_STATION, CLOSED, HOURS, N_HOURS, N_STATIONS, STATIONS, VALID
from model import HOUR_INDEX, INTEGRATED, ORIGINAL

SPECS = {"整合版（不用 OD）": INTEGRATED, "整合版加回 OD": replace(INTEGRATED, od_share=True),
         "原本的做法（用 OD）": ORIGINAL, "原本的做法不用 OD": replace(ORIGINAL, od_share=False)}
LONG_CLOSURE_DAYS = ("2024-10-31", "2026-07-11")
HOURLY = range(7, 24)


def hour_span(flags):
    """有停駛的時段寫成「幾時–幾時」（出站時間；24、25 是隔天 0、1 時）。"""
    hours = HOURS[flags]
    return f"{hours.min()}–{hours.max()} 時" if len(hours) else "沒有"


def affected_cells(d):
    """有站停駛的小時裡、還開著的站。"""
    hour_has_closure = M.closed_actual(d).any(axis=1)[HOUR_INDEX]
    return VALID[d] & ~CLOSED[d] & hour_has_closure


def effect_table():
    results = {name: lab.run(spec) for name, spec in SPECS.items()}
    M.prepare(INTEGRATED)
    od = {d: U.od_network(d) for d in TYPHOON_DATES}
    affected = {d: affected_cells(d) for d in TYPHOON_DATES}
    others = {d: VALID[d] & ~affected[d] for d in TYPHOON_DATES}
    total = sum(ACTUAL[d][VALID[d]].sum() for d in TYPHOON_DATES)
    share = sum(ACTUAL[d][affected[d]].sum() for d in TYPHOON_DATES) / total
    rows = {}
    per_day = {"預報判斷停駛（整合版）": {d: hour_span(M.closed_from_gust(d, INTEGRATED, M.source_of(d, INTEGRATED, True)).any(axis=1))
                                       for d in TYPHOON_DATES},
               "實際有站停駛": {d: hour_span(M.closed_actual(d).any(axis=1)) for d in TYPHOON_DATES}}
    for name, result in results.items():
        spec = result["spec"]
        M.prepare(spec)
        per_day[name] = {d: M.wape([d], result["loto"]) for d in TYPHOON_DATES}
        if spec.day_features is not None:
            per_day[f"{name}：預測÷實際"] = {d: result["loto"][d][VALID[d]].sum() / ACTUAL[d][VALID[d]].sum()
                                             for d in TYPHOON_DATES}
        cases = {"前一天": (result["loto"], result["to2026"])}
        closure = {which: lab.known_closure(result, which) for which in ("loto", "to2026")}
        cases["停駛已知"] = (closure["loto"], closure["to2026"])
        M.prepare(spec)
        cases["停駛、每小時全網人數已知"] = tuple({d: M.with_known_level(d, p) for d, p in closure[w].items()}
                                                   for w in ("loto", "to2026"))
        cases["當天修正（7 時起每小時）"] = tuple(lab.intraday(result, w, lab.updater(result, w, od), HOURLY)
                                                  for w in ("loto", "to2026"))
        M.prepare(spec)
        for case, (loto, to2026) in cases.items():
            error = lambda mask: sum(np.abs(ACTUAL[d] - loto[d])[mask[d]].sum() for d in TYPHOON_DATES)
            rows[(name, case)] = {
                "留一 9 天": M.wape(TYPHOON_DATES, loto), "留一 停駛 4 天": M.wape(CLOSURE_DAYS, loto),
                "2024→2026": M.wape(DAYS_2026, to2026),
                "受影響的格子：錯的人數（萬）": error(affected) / 1e4, "其他格子：錯的人數（萬）": error(others) / 1e4,
                "受影響的格子：預測÷實際": sum(loto[d][affected[d]].sum() for d in TYPHOON_DATES)
                / sum(ACTUAL[d][affected[d]].sum() for d in TYPHOON_DATES),
                "受影響的格子占實際人數": share}
    per_day = pd.DataFrame(per_day)
    per_day.index.name = "日期"
    return pd.DataFrame(rows).T, per_day


def within_hour(d, expected, mask):
    """同一小時內，各格的 log(實際 ÷ 預期) 和 log φ 都減掉該小時的加權平均。回傳 (log φ, log 實際÷預期, 權重)。"""
    phi = M.open_share(d, M.closed_actual(d), True)
    x = np.log(np.clip(phi[mask], 1e-3, None))
    y = np.log((ACTUAL[d][mask] + 1) / (expected[mask] + 1))
    w = expected[mask]
    hour = HOUR_INDEX[mask]
    for k in np.unique(hour):
        i = hour == k
        x[i] -= np.average(x[i], weights=w[i])
        y[i] -= np.average(y[i], weights=w[i])
    return x, y, w


def slope_r2(x, y, w):
    slope = (w * x * y).sum() / (w * x * x).sum()
    return slope, 1 - (w * (y - slope * x) ** 2).sum() / (w * y * y).sum()


def station_tables():
    M.prepare(INTEGRATED)
    params = M.leave_one_typhoon_out(INTEGRATED)
    rows, examples = {}, []
    for d in CLOSURE_DAYS:
        never_closed = ~CLOSED[d].reshape(N_STATIONS, N_HOURS).any(axis=1)[CELL_STATION]
        mask = affected_cells(d) & never_closed & (BASELINE[d] > 5)
        phi = M.open_share(d, M.closed_actual(d), True)
        row = {"格子數": int(mask.sum()), "φ 的加權平均": np.average(phi[mask], weights=BASELINE[d][mask])}
        for label, expected in (("預期 = 基準", BASELINE[d]), ("預期 = 基準 × 各站係數", BASELINE[d] * params[d].station)):
            slope, r2 = slope_r2(*within_hour(d, expected, mask))
            row[f"{label}：斜率"], row[f"{label}：R²"] = slope, r2
        rows[d] = row
        if d in LONG_CLOSURE_DAYS:
            x, y, w = within_hour(d, BASELINE[d] * params[d].station, mask)
            frame = pd.DataFrame({"站": [STATIONS[s] for s in CELL_STATION[mask]], "x": x, "y": y, "w": w})
            by_station = frame.groupby("站").apply(lambda t: pd.Series({
                "φ（和同小時其他站比）": np.exp(np.average(t.x, weights=t.w)),
                "實際÷預期（和同小時其他站比）": np.exp(np.average(t.y, weights=t.w)),
                "預期人數": t.w.sum()}), include_groups=False)
            by_station = by_station[by_station["預期人數"] >= 1000]
            for kind, picked in (("φ 最低", by_station.nsmallest(6, "φ（和同小時其他站比）")),
                                 ("比預期多最多", by_station.nlargest(6, "實際÷預期（和同小時其他站比）"))):
                examples.append(picked.assign(日期=d, 哪一種=kind).reset_index())
    table = pd.DataFrame(rows).T
    table.index.name = "日期"
    examples = pd.concat(examples)[["日期", "哪一種", "站", "φ（和同小時其他站比）", "實際÷預期（和同小時其他站比）", "預期人數"]]
    return table, examples


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 300)
    pd.set_option("display.unicode.east_asian_width", True)

    table, per_day = effect_table()
    table.to_csv(RESULTS_DIR / "e7_od_effect.csv", encoding="utf-8-sig")
    per_day.to_csv(RESULTS_DIR / "e7_od_per_day.csv", encoding="utf-8-sig")
    print(f"## 用不用 OD（受影響的格子占 9 天實際人數 {table.iloc[0, -1]:.1%}）")
    print(table.iloc[:, :-1].round(3).to_string())
    print("\n## 每一天的前一天預測（留一場）")
    print(per_day.round(3).to_string())

    table, examples = station_tables()
    table.to_csv(RESULTS_DIR / "e7_od_stations.csv", encoding="utf-8-sig")
    examples.to_csv(RESULTS_DIR / "e7_od_examples.csv", index=False, encoding="utf-8-sig")
    print("\n## 同一小時內，各站比預期少多少和 φ 的關係（整天沒停駛的站）")
    print(table.round(3).to_string())
    print("\n## 長時間停駛的兩天：φ 最低的站、比預期多最多的站")
    print(examples.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

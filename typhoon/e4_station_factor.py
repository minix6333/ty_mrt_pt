"""實驗 4：各站係數怎麼估。把停駛和每小時的全網人數都當成已知，只看各站之間怎麼分。

這樣量到的是「全網水準完全猜對時還剩多少誤差」，也就是當天修正再怎麼準也降不下去的部分。

- 一站一個                 原本的做法
- 一站每小時一個           (這一格的實際 + m × 整天的係數) ÷ (這一格的分母 + m)
- 再加各站的彈性           颱風越嚴重（整天剩幾成越低），這一站比別站多掉或少掉多少；考題日的整天剩幾成用實際值

輸出 results/e4_station_factor.csv
用法：.venv/bin/python -I typhoon/e4_station_factor.py
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model as M
from config import DAYS_2024, DAYS_2026, RESULTS_DIR, TYPHOON_DATES
from data import ACTUAL, BASELINE, CELL_STATION, CLOSED, N_STATIONS, OLD_DAYS, OPEN_SHARE, VALID
from model import HOUR_INDEX, INTEGRATED


def station_day_ratio(d, factor):
    """這一天各站的 (實際合計, 照全網水準和各站係數算的合計)。"""
    running = VALID[d] & ~CLOSED[d]
    ratio = M.network_ratio(d)[HOUR_INDEX]
    num = np.bincount(CELL_STATION, np.where(running, ACTUAL[d], 0), N_STATIONS)
    den = np.bincount(CELL_STATION, np.where(running, BASELINE[d] * OPEN_SHARE[d] * ratio * factor, 0), N_STATIONS)
    return num, den


def elasticity(days, factor, ridge):
    """各站：log(實際 ÷ 預期) 對 log(整天剩幾成) 的加權斜率（往 0 收縮）。回傳 (斜率, 各站的加權平均 log 剩幾成)。
    訓練日沒有資料的站（剛通車的站）斜率是 0。"""
    x = np.array([np.log(M.day_ratio(d)) for d in days])[:, None]
    pairs = [station_day_ratio(d, factor) for d in days]
    num, den = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    usable = (num > 0) & (den > 0)
    y = np.where(usable, np.log(np.where(usable, num, 1) / np.where(usable, den, 1)), 0.0)
    w = np.where(usable, den, 0.0)
    total = np.maximum(w.sum(0), 1e-9)
    x_mean, y_mean = (w * x).sum(0) / total, (w * y).sum(0) / total
    spread = (w * (x - x_mean) ** 2).sum(0) + ridge * total / len(days)
    slope = np.where(spread > 0, (w * (x - x_mean) * (y - y_mean)).sum(0) / np.where(spread > 0, spread, 1), 0.0)
    return slope, x_mean


def floor_wape(days, train_of, spec, elastic_ridge=None):
    """停駛、每小時全網人數都已知時的 WAPE。"""
    error = total = 0.0
    for d in days:
        train = train_of(d) + (OLD_DAYS if spec.use_old else [])
        factor = M.station_factor(train, spec)
        pred = BASELINE[d] * factor * OPEN_SHARE[d]
        if elastic_ridge is not None:
            slope, x_mean = elasticity(train, factor, elastic_ridge)
            pred = pred * np.exp(slope * (np.log(M.day_ratio(d)) - x_mean))[CELL_STATION]
        pred = M.with_known_level(d, pred)
        error += np.abs(ACTUAL[d] - pred)[VALID[d]].sum()
        total += ACTUAL[d][VALID[d]].sum()
    return error / total


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    M.prepare(INTEGRATED)
    cases = {"一站一個": (replace(INTEGRATED, station_hours=None), None)}
    for m in (50.0, 200.0, 800.0, 5000.0):
        cases[f"一站每小時一個，m = {m:.0f}"] = (replace(INTEGRATED, station_hours=m), None)
    cases["一站每小時一個，不加舊颱風"] = (replace(INTEGRATED, use_old=False), None)
    for ridge in (0.0, 0.2, 1.0):
        cases[f"一站每小時一個＋各站彈性（收縮 {ridge}）"] = (INTEGRATED, ridge)
    rows = {}
    for name, (spec, ridge) in cases.items():
        rows[name] = {"留一 9 天": floor_wape(TYPHOON_DATES, lambda d: M.other_typhoons(d, TYPHOON_DATES), spec, ridge),
                      "2024→2026": floor_wape(DAYS_2026, lambda d: DAYS_2024, spec, ridge)}
    table = pd.DataFrame(rows).T
    table.to_csv(RESULTS_DIR / "e4_station_factor.csv", encoding="utf-8-sig")
    pd.set_option("display.unicode.east_asian_width", True)
    print("## 停駛、每小時全網人數都已知時的 WAPE（%）")
    print((table * 100).round(2).to_string())


if __name__ == "__main__":
    main()

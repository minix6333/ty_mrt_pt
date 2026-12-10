"""臺北城市儀表板的捷運全系統人次，換算成 108 站每小時的全網人數。

儀表板每 30 分鐘一格，標示的是那 30 分鐘的結尾（h:29、h:59），當天幾分鐘內更新，歷史從 2024-09-23 起。
OD 的時段是出站時間，所以用「出站」序列：同一小時的兩格相加，再乘上換算比例
（平常週日的 108 站合計 ÷ 儀表板全系統，各小時取中位數）。
"""
import json

import numpy as np
import pandas as pd

from config import RAW_DIR
from data import CELL_HOUR, COUNTS, DAY_ROW, N_HOURS, TYPHOON_ROW, sunday_ref_dates

DASHBOARD_DIR = RAW_DIR / "citydashboard"
API_URL = "https://citydashboard.taipei/api/v1/component/73/chart"
HISTORY_START = pd.Timestamp("2024-09-23")
DASHBOARD_HOURS = np.arange(6, 24)      # 0、1 時在隔天的檔裡，不用
N_DASHBOARD = len(DASHBOARD_HOURS)


def dashboard_hourly(day, name="出站", shift=-29):
    """6–23 時每小時的全系統人次。時間標示往前移 shift 分鐘後，同一小時的兩格相加；
    不是剛好兩格的小時記成 NaN。沒有檔案或沒有這個序列就回傳 None。"""
    f = DASHBOARD_DIR / f"{pd.Timestamp(day).date()}.json"
    if not f.exists():
        return None
    series = [x for x in json.loads(f.read_text())["data"] if x["name"] == name]
    if not series:
        return None
    v = pd.Series({pd.Timestamp(p["x"]).tz_localize(None): p["y"] for p in series[0]["data"]})
    v.index = v.index + pd.Timedelta(shift, "min")
    by_hour = v.groupby(v.index.hour)
    total = by_hour.sum().reindex(DASHBOARD_HOURS).values.astype(float)
    cells = by_hour.size().reindex(DASHBOARD_HOURS).fillna(0).values
    return np.where(cells == 2, total, np.nan)


def od_hourly_total(row):
    """108 站 6–23 時每小時的合計（每月公布的 OD）。row 是 CALENDAR 的列號。"""
    return np.array([np.nansum(COUNTS[row][CELL_HOUR == h]) for h in DASHBOARD_HOURS])


def conversion_ratio(d, name="出站", shift=-29):
    """回傳 (各小時的換算比例, 可用的平常週日數)；沒有可用的週日回傳 None。"""
    usable = [r for r in sunday_ref_dates(d) if dashboard_hourly(r, name, shift) is not None]
    if not usable:
        return None
    ratios = [od_hourly_total(DAY_ROW[r]) / dashboard_hourly(r, name, shift) for r in usable]
    return np.median(ratios, axis=0), len(usable)


def estimate_network(days):
    """每個颱風日 108 站每小時的全網人數估計，排成 20 個時段（0、1 時是 0）。
    回傳 ({日期: 估計}, 和 OD 的核對表)；儀表板沒有資料的日子不在裡面。"""
    estimate = {}
    checks = []
    for d in days:
        today = dashboard_hourly(d)
        conversion = conversion_ratio(d)
        if today is None or conversion is None:
            continue
        ratio, n_refs = conversion
        estimate[d] = np.zeros(N_HOURS)
        estimate[d][:N_DASHBOARD] = today * ratio
        actual = od_hourly_total(TYPHOON_ROW[d])
        checks.append({"日期": d, "可用的基準週日": n_refs, "108 站 ÷ 儀表板（平常週日，各小時中位數）": np.median(ratio),
                       "颱風日 108 站 ÷ 儀表板": actual.sum() / today.sum(), "每小時相關": np.corrcoef(actual, today)[0, 1],
                       "每小時估計誤差": np.abs(actual - today * ratio).sum() / actual.sum()})
    return estimate, pd.DataFrame(checks)

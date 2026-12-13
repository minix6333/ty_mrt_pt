"""把一個颱風日需要的人數資料整理成一個 Day。

人數都排成「車站 × 時段」的表（120 × 20），車站照 STATIONS 的順序，時段照 config.HOURS。
OD 資料的時段是出站時間，所以一格的人數是「從這一站進站、在這個小時出站」的旅次。
"""
import functools
import io
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import (CALENDAR_FILE, CIRCULAR_LINE, CLOSURE_FILE, COUNTS_FILE, ELEVATED, HOURS, KHANUN, NEW_STATIONS,
                    OLD_CALENDAR_DIR, OLD_COUNTS_DIR, OLD_TYPHOONS, STATION_ALIASES, STATION_FILE, SUNDAY_OD_DIR,
                    TYPHOONS)

METRO_STATIONS = [s for s in pd.read_csv(STATION_FILE, index_col=0).index if s not in NEW_STATIONS]
STATIONS = METRO_STATIONS + CIRCULAR_LINE + NEW_STATIONS
N_STATIONS, N_HOURS = len(STATIONS), len(HOURS)
IS_METRO = np.isin(STATIONS, METRO_STATIONS)          # 北捷 108 站
IS_ELEVATED = np.isin(STATIONS, ELEVATED)
IS_CIRCULAR = np.isin(STATIONS, CIRCULAR_LINE)

MIN_SUNDAYS = 4             # 一格至少要有幾個平常週日的紀錄才有基準


@dataclass(frozen=True)
class Day:
    """一個颱風日。valid 以下的欄位都是 車站 × 時段。"""
    date: str
    typhoon: str
    sunday_od: np.ndarray   # 平常週日的旅次：時段 × 進站 × 出站；出站的最後一欄是 STATIONS 以外的站
    valid: np.ndarray       # 實際人數和基準都有值，評分只算這些格子
    actual: np.ndarray      # 實際進站人數（沒有值的格子是 0）
    baseline: np.ndarray    # 平常週日的基準人數（沒有值的格子是 0）
    closed: np.ndarray      # 實際停駛


# ---------- 人數與日曆 ----------

def pivot_counts(table):
    """長表轉成 日期 × (車站, 時段)。颱風日沒有人進站的格子在原始資料裡可能沒有紀錄，有營運的站補成 0。"""
    table = table.assign(date=pd.to_datetime(table.date), station=table.station.replace(STATION_ALIASES),
                         hour=table.hour.replace({0: 24, 1: 25}))
    table = table[table.station.isin(STATIONS) & table.hour.isin(HOURS)]
    wide = table.pivot_table(index="date", columns=["station", "hour"], values="n_in", aggfunc="sum")
    wide = wide.reindex(columns=pd.MultiIndex.from_product([STATIONS, HOURS]))
    counts = np.nan_to_num(wide.values).reshape(-1, N_STATIONS, N_HOURS)
    operating = counts.sum(axis=2, keepdims=True) > 0       # 整天 0 人：還沒通車或長期封站
    return pd.DataFrame(np.where(operating, counts, np.nan).reshape(len(wide), -1), index=wide.index)


@functools.lru_cache(maxsize=None)
def load_counts():
    """2017–2026 的進站人數，日期 × (車站 × 時段)。2023 以前只有颱風前後的月份。"""
    old = pd.concat([pd.read_parquet(f) for f in sorted(OLD_COUNTS_DIR.glob("*.parquet"))])
    return pd.concat([pivot_counts(old), pivot_counts(pd.read_parquet(COUNTS_FILE))]).astype(float)


def read_old_calendar(path):
    """政府辦公日曆表，回傳 {日期: 0 上班、2 放假}。各年的編碼不同。"""
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp950", "big5hkscs"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    table = pd.read_csv(io.StringIO(text))
    return dict(zip(pd.to_datetime(table.iloc[:, 0].astype(str), format="%Y%m%d"), table.iloc[:, 2]))


@functools.lru_cache(maxsize=None)
def normal_sundays():
    """平常週日：不是國定假日、連假、補班、停班停課的週日，由近到遠排。"""
    calendar = pd.read_csv(CALENDAR_FILE, parse_dates=["date"], index_col="date")
    recent = set(calendar.index[calendar.normal & (calendar.dow == 6)])

    off = {}
    for path in OLD_CALENDAR_DIR.glob("*.csv"):
        off.update(read_old_calendar(path))
    closure = pd.read_csv(CLOSURE_FILE)
    closure_days = set(pd.to_datetime(dict(year=closure["民國年"] + 1911, month=closure["月"], day=closure["日"])))
    one_day = pd.Timedelta(1, "D")
    old = {x for x in off if x.day_of_week == 6 and x not in closure_days
           and off.get(x - 2 * one_day) == 0 and off.get(x - one_day) == 2 and off.get(x + one_day) == 0}
    return sorted(recent | old, reverse=True)


# ---------- 一個颱風日 ----------

def sunday_baseline(date, n_sundays):
    """往前 n_sundays 個平常週日，同一格的中位數。舊資料找不到這麼多個時，有幾個用幾個。"""
    counts = load_counts()
    # 舊資料只有颱風前後的月份，往前最多找半年，避免用到上一場颱風的週日
    earliest = pd.Timestamp(date) - pd.Timedelta(180, "D")
    sundays = [x for x in normal_sundays() if earliest <= x < pd.Timestamp(date) and x in counts.index][:n_sundays]
    values = counts.loc[sundays].values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # 整欄都是 NaN 的站
        median = np.nanmedian(values, axis=0)
    enough = np.isfinite(values).sum(axis=0) >= MIN_SUNDAYS
    return np.where(enough, median, np.nan).reshape(N_STATIONS, N_HOURS)


def closed_hours(actual, baseline):
    """從人數找停駛的時段。平常至少 50 人、當天剩不到 2%（或不到 1 人），連續兩小時以上就算停駛，
    再往前後延伸到同樣幾乎沒人的時段。"""
    empty = actual <= np.maximum(1, 0.02 * baseline)
    sure = empty & (baseline >= 50)
    closed = np.zeros(N_HOURS, bool)
    for k in range(N_HOURS - 1):
        if sure[k] and sure[k + 1]:
            first, last = k, k + 1
            while first > 0 and empty[first - 1]:
                first -= 1
            while last < N_HOURS - 1 and empty[last + 1]:
                last += 1
            closed[first:last + 1] = True
    return closed


def find_closed(actual, baseline):
    """每一站實際停駛的時段。環狀線各站人少，一站一站看不準，所以整條線合起來判斷。"""
    closed = np.array([closed_hours(a, b) for a, b in zip(actual, baseline)])
    closed[IS_CIRCULAR] = closed_hours(actual[IS_CIRCULAR].sum(axis=0), baseline[IS_CIRCULAR].sum(axis=0))
    return closed


def load_day(date, typhoon, n_sundays):
    actual = load_counts().loc[pd.Timestamp(date)].values.reshape(N_STATIONS, N_HOURS)
    baseline = sunday_baseline(date, n_sundays)
    valid = np.isfinite(actual) & np.isfinite(baseline)
    actual, baseline = np.where(valid, actual, 0), np.where(valid, baseline, 0)
    return Day(date, typhoon, np.load(SUNDAY_OD_DIR / f"{date}.npy"), valid, actual, baseline, find_closed(actual, baseline))


@functools.lru_cache(maxsize=None)
def load_days(n_sundays):
    """全部颱風日，{日期: Day}。"""
    return {date: load_day(date, name, n_sundays) for date, name in {**OLD_TYPHOONS, **KHANUN, **TYPHOONS}.items()}

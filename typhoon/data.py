"""颱風日的資料：每站每小時的進站人數、平常週日基準、停駛標記、平常週日的 OD。

一天排成長度 車站數 × 20 的向量，一格是一站的一個時段。車站照 STATIONS 的順序，每站 6 時到隔天 1 時共 20 個時段，
0、1 時記成 24、25 時；CELL_HOUR、CELL_STATION 是每一格的時段和車站編號。
OD 的時段是出站時間，所以一格的人數是「從這一站進站、在這個小時出站」的旅次。

車站範圍看 config.STATION_COUNT：108 站是北捷自己的站；120 站再加上環狀線 11 站和廣慈/奉天宮，排在最後面。
環狀線由新北捷運營運，北捷的資料只有「從環狀線進站、在北捷的站出站」的旅次，所以它的人數只是這一部分。
"""
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from config import (CIRCULAR_LINE, INTERIM_DIR, N_SUNDAYS, NEW_STATIONS, PROCESSED_DIR, STATION_ALIASES, STATION_COUNT,
                    SUNDAY_OD_DIR, TYPHOONS)

HOURS = np.arange(6, 26)
N_HOURS = len(HOURS)

# 每天一列：dow 是星期（0 = 週一）；normal 是平常日（不是國定假日、補假、停班停課、補班、連假中的週末、跨年夜）
CALENDAR = pd.read_csv(PROCESSED_DIR / "day.csv", parse_dates=["date"], index_col="date")
DAY_ROW = {date: row for row, date in enumerate(CALENDAR.index)}
TYPHOON_ROW = {d: DAY_ROW[pd.Timestamp(d)] for d in TYPHOONS}

METRO_STATIONS = [s for s in pd.read_csv(PROCESSED_DIR / "station_type.csv", index_col=0).index if s not in NEW_STATIONS]
STATIONS = METRO_STATIONS + (CIRCULAR_LINE + NEW_STATIONS if STATION_COUNT == 120 else [])
N_STATIONS = len(STATIONS)
assert N_STATIONS == STATION_COUNT, N_STATIONS
STATION_INDEX = {s: k for k, s in enumerate(STATIONS)}
CIRCULAR_INDEX = np.array([STATION_INDEX[s] for s in CIRCULAR_LINE if s in STATION_INDEX], dtype=int)

CELL_HOUR = np.tile(HOURS, N_STATIONS)
CELL_STATION = np.repeat(np.arange(N_STATIONS), N_HOURS)
N_CELLS = N_STATIONS * N_HOURS

# 停駛表：日期、車站、第一個和最後一個停駛的小時。只涵蓋 7–22 時、平常至少 100 人的格子，complete_closures 會補完整
SUSPENSION_TABLE = pd.read_csv(PROCESSED_DIR / "station_suspension.csv")
# 北捷的高架與平面段：2024-10-31、2026-07-11 長時間停駛時停掉的 37 站（停駛表沒有環狀線）
ELEVATED = sorted(set(SUSPENSION_TABLE[SUSPENSION_TABLE.date.isin(["2024-10-31", "2026-07-11"])].station) & set(STATIONS))
ELEVATED_INDEX = np.array([STATION_INDEX[s] for s in ELEVATED])

# 每個颱風日的資料，以日期為鍵；2017–2023 的颱風日由 old_typhoons.py 加進來
ACTUAL = {}      # 實際人數
BASELINE = {}    # 平常週日基準
VALID = {}       # 實際和基準都有值的格子
CLOSED = {}      # 停駛的格子
SUNDAY_OD = {}   # 平常週日的 OD：時段 × 出發站 × 目的站，最後一欄是 STATIONS 以外的目的地
EVENT = {}       # 颱風名
OPEN_SHARE = {}  # 用實際停駛算的停駛結構（model.prepare 填）
OLD_DAYS = []    # 2017–2023 的颱風日（model.prepare 填）
PREPARED = {}    # 基準用幾個週日 → 上面各字典的內容（model.prepare 的快取）


def load_counts():
    """每天一列、每格一欄的進站人數（CALENDAR 的每一天都有一列，沒有紀錄的格子是 NaN）。"""
    sh = pd.read_parquet(PROCESSED_DIR / "station_hour.parquet")
    sh = sh[sh.station.isin(STATIONS) & sh.hour.isin(list(range(6, 24)) + [0, 1])].copy()
    sh["h"] = sh.hour.replace({0: 24, 1: 25})
    wide = sh.pivot(index="date", columns=["station", "h"], values="n_in").reindex(CALENDAR.index)
    wide = wide[[(s, h) for s in STATIONS for h in HOURS]]
    return wide.values.astype("float64")


COUNTS = load_counts()
# 當基準用的人數：整天沒有人進站的站日（通車前、長期封站）不算，記成 NaN
OPERATING = np.nansum(COUNTS.reshape(len(COUNTS), N_STATIONS, N_HOURS), axis=2) > 0
REFERENCE = np.where(np.repeat(OPERATING, N_HOURS, axis=1), COUNTS, np.nan)


def sunday_refs(row, k=4):
    """往前最近的 k 個平常週日，回傳它們在 CALENDAR 的列號。"""
    normal = CALENDAR.normal.values
    dow = CALENDAR.dow.values
    return [j for j in range(row - 1, -1, -1) if normal[j] and dow[j] == 6][:k]


def sunday_ref_dates(d):
    """停駛修正比例和儀表板換算用的 4 個平常週日。"""
    return [CALENDAR.index[j] for j in sunday_refs(TYPHOON_ROW[d])]


def nanmedian(values):
    """各欄的中位數，不看 NaN；整欄都是 NaN 的結果是 NaN。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(values, axis=0)


def sunday_baseline(row, k=N_SUNDAYS):
    """平常週日基準：往前 k 個平常週日同一格的中位數（這一站沒有營運的週日不算）。
    最近 4 個週日有任何一個沒有紀錄的格子是 NaN（k 不同時，有值的格子都一樣）。找不到 4 個週日就整列是 NaN。"""
    refs = sunday_refs(row, k)
    if len(refs) < 4:
        return np.full(N_CELLS, np.nan)
    complete = np.isfinite(REFERENCE[refs[:4]]).all(0)
    return np.where(complete, nanmedian(REFERENCE[refs]), np.nan)


def suspension_cells(d):
    """停駛表裡這一天停駛的格子。"""
    closed = np.zeros(N_CELLS, bool)
    for r in SUSPENSION_TABLE[SUSPENSION_TABLE.date == d].itertuples():
        if r.station not in STATION_INDEX:
            continue
        first = r.first_hour + 24 if r.first_hour <= 1 else r.first_hour
        last = r.last_hour + 24 if r.last_hour <= 1 else r.last_hour
        closed |= (CELL_STATION == STATION_INDEX[r.station]) & (CELL_HOUR >= first) & (CELL_HOUR <= last)
    return closed


def od_tensor(files, dates):
    """幾個日子合計的 OD，排成 時段 × 出發站 × 目的站。"""
    paths = [str(f) for f in files]
    date_list = ",".join(repr(str(x)) for x in dates)
    q = duckdb.sql(f"select hour, o, d, sum(n) n from read_parquet({paths}) where date in ({date_list}) group by 1,2,3").df()
    q["o"] = q.o.replace(STATION_ALIASES)
    q["d"] = q.d.replace(STATION_ALIASES)
    q = q[q.o.isin(STATIONS)]
    q["h"] = q.hour.replace({0: 24, 1: 25})
    q = q[q.h.between(6, 25)]
    tensor = np.zeros((N_HOURS, N_STATIONS, N_STATIONS + 1))
    destination = q.d.map(STATION_INDEX).fillna(N_STATIONS).astype(int).values
    np.add.at(tensor, (q.h.values - 6, q.o.map(STATION_INDEX).values, destination), q.n.values)
    return tensor


def load_sunday_od(d, ref_dates, od_dir):
    """平常週日的 OD 合計，快取在 SUNDAY_OD_DIR/{日期}.npy（108 站和 120 站各一個資料夾）；
    沒有快取時從 od_dir 的月檔算。"""
    cache = SUNDAY_OD_DIR / f"{d}.npy"
    if not cache.exists():
        SUNDAY_OD_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted({Path(od_dir) / f"{x:%Y%m}.parquet" for x in ref_dates})
        np.save(cache, od_tensor(files, [x.date() for x in ref_dates]))
    tensor = np.load(cache)
    assert tensor.shape == (N_HOURS, N_STATIONS, N_STATIONS + 1), (cache, tensor.shape)
    return tensor


def add_typhoon_days(k=N_SUNDAYS):
    """把 2024–2026 的颱風日加進上面的字典。k 是基準用幾個平常週日。"""
    for d, name in TYPHOONS.items():
        row = TYPHOON_ROW[d]
        ACTUAL[d] = COUNTS[row]
        BASELINE[d] = sunday_baseline(row, k)
        VALID[d] = np.isfinite(ACTUAL[d]) & np.isfinite(BASELINE[d])
        CLOSED[d] = suspension_cells(d)
        EVENT[d] = name
        SUNDAY_OD[d] = load_sunday_od(d, sunday_ref_dates(d), INTERIM_DIR / "od")


def closed_hours(actual, base):
    """一站（或一條線合計）20 個時段裡停駛的時段：平常週日至少 50 人、當天不到 2%（或不到 1 人）、
    連續兩小時以上，再往前後延伸到同樣幾乎沒人的相鄰時段。"""
    low = actual <= np.maximum(1.0, 0.02 * base)
    core = low & (base >= 50)
    closed = np.zeros(N_HOURS, bool)
    k = 0
    while k < N_HOURS:
        if not core[k]:
            k += 1
            continue
        j = k
        while j + 1 < N_HOURS and core[j + 1]:
            j += 1
        if j - k + 1 >= 2:
            lo, hi = k, j
            while lo - 1 >= 0 and low[lo - 1]:
                lo -= 1
            while hi + 1 < N_HOURS and low[hi + 1]:
                hi += 1
            closed[lo:hi + 1] = True
        k = j + 1
    return closed


def find_closed_cells(d):
    """從人數找停駛，一站一站看。環狀線各站人少，一站一站看不準（小站會漏掉，晚上剛好沒人的站會被當成停駛），
    所以改成整條線合起來看，停駛的時段 11 站一起記。"""
    actual = np.nan_to_num(ACTUAL[d]).reshape(N_STATIONS, N_HOURS)
    base = np.nan_to_num(BASELINE[d]).reshape(N_STATIONS, N_HOURS)
    closed = np.array([closed_hours(actual[s], base[s]) for s in range(N_STATIONS)])
    if len(CIRCULAR_INDEX):
        closed[CIRCULAR_INDEX] = closed_hours(actual[CIRCULAR_INDEX].sum(0), base[CIRCULAR_INDEX].sum(0))
    return closed.reshape(-1)


def complete_closures():
    """停駛表只涵蓋 7–22 時、平常至少 100 人的格子，用 find_closed_cells 補上 23 時以後和人少的站。"""
    for d in ACTUAL:
        CLOSED[d] = find_closed_cells(d) | CLOSED[d]

"""颱風日的資料：每站每小時的進站人數、平常週日基準、停駛標記、平常週日的 OD、陣風預報。

一天排成長度 108 × 20 的向量，一格是一站的一個時段。車站照 STATIONS 的順序，每站 6 時到隔天 1 時共 20 個時段，
0、1 時記成 24、25 時；CELL_HOUR、CELL_STATION 是每一格的時段和車站編號。
OD 的時段是出站時間，所以一格的人數是「從這一站進站、在這個小時出站」的旅次。
"""
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from config import INTERIM_DIR, PROCESSED_DIR, STATION_ALIASES, SUNDAY_OD_DIR, TYPHOONS

HOURS = np.arange(6, 26)
N_HOURS = len(HOURS)

# 每天一列：dow 是星期（0 = 週一）；normal 是平常日（不是國定假日、補假、停班停課、補班、連假中的週末、跨年夜）
CALENDAR = pd.read_csv(PROCESSED_DIR / "day.csv", parse_dates=["date"], index_col="date")
DAY_ROW = {date: row for row, date in enumerate(CALENDAR.index)}
TYPHOON_ROW = {d: DAY_ROW[pd.Timestamp(d)] for d in TYPHOONS}

# 廣慈/奉天宮 2026-08-30 才通車，不放進來
STATIONS = [s for s in pd.read_csv(PROCESSED_DIR / "station_type.csv", index_col=0).index if s != "廣慈/奉天宮"]
N_STATIONS = len(STATIONS)
STATION_INDEX = {s: k for k, s in enumerate(STATIONS)}

CELL_HOUR = np.tile(HOURS, N_STATIONS)
CELL_STATION = np.repeat(np.arange(N_STATIONS), N_HOURS)
N_CELLS = N_STATIONS * N_HOURS

# 停駛表：日期、車站、第一個和最後一個停駛的小時。只涵蓋 7–22 時、平常至少 100 人的格子，complete_closures 會補完整
SUSPENSION_TABLE = pd.read_csv(PROCESSED_DIR / "station_suspension.csv")
# 高架與平面段：2024-10-31、2026-07-11 長時間停駛時停掉的 37 站
ELEVATED = sorted(set(SUSPENSION_TABLE[SUSPENSION_TABLE.date.isin(["2024-10-31", "2026-07-11"])].station) & set(STATIONS))
ELEVATED_INDEX = np.array([STATION_INDEX[s] for s in ELEVATED])

# 每個颱風日的資料，以日期為鍵；2017–2023 的颱風日由 old_typhoons.py 加進來
ACTUAL = {}      # 實際人數
BASELINE = {}    # 平常週日基準
VALID = {}       # 實際和基準都有值的格子
CLOSED = {}      # 停駛的格子
SUNDAY_OD = {}   # 平常週日的 OD：時段 × 出發站 × 目的站，最後一欄是 108 站以外的目的地
EVENT = {}       # 颱風名


def load_counts():
    """每天一列、每格一欄的進站人數（CALENDAR 的每一天都有一列，沒有紀錄的格子是 NaN）。"""
    sh = pd.read_parquet(PROCESSED_DIR / "station_hour.parquet")
    sh = sh[sh.station.isin(STATIONS) & sh.hour.isin(list(range(6, 24)) + [0, 1])].copy()
    sh["h"] = sh.hour.replace({0: 24, 1: 25})
    wide = sh.pivot(index="date", columns=["station", "h"], values="n_in").reindex(CALENDAR.index)
    wide = wide[[(s, h) for s in STATIONS for h in HOURS]]
    return wide.values.astype("float64")


COUNTS = load_counts()


def sunday_refs(row):
    """往前最近的 4 個平常週日，回傳它們在 CALENDAR 的列號。"""
    normal = CALENDAR.normal.values
    dow = CALENDAR.dow.values
    return [j for j in range(row - 1, -1, -1) if normal[j] and dow[j] == 6][:4]


def sunday_ref_dates(d):
    return [CALENDAR.index[j] for j in sunday_refs(TYPHOON_ROW[d])]


def sunday_baseline(row):
    """平常週日基準：4 個平常週日同一格的中位數。找不到 4 個就整列是 NaN。"""
    refs = sunday_refs(row)
    if len(refs) < 4:
        return np.full(N_CELLS, np.nan)
    return np.median(COUNTS[refs], axis=0)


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
    """平常週日的 OD 合計，快取在 data/interim/sunday_od/{日期}.npy；沒有快取時從 od_dir 的月檔算。"""
    cache = SUNDAY_OD_DIR / f"{d}.npy"
    if not cache.exists():
        SUNDAY_OD_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted({Path(od_dir) / f"{x:%Y%m}.parquet" for x in ref_dates})
        np.save(cache, od_tensor(files, [x.date() for x in ref_dates]))
    return np.load(cache)


def add_typhoon_days():
    """把 2024–2026 的颱風日加進上面的字典。"""
    for d, name in TYPHOONS.items():
        row = TYPHOON_ROW[d]
        ACTUAL[d] = COUNTS[row]
        BASELINE[d] = sunday_baseline(row)
        VALID[d] = np.isfinite(ACTUAL[d]) & np.isfinite(BASELINE[d])
        CLOSED[d] = suspension_cells(d)
        EVENT[d] = name
        SUNDAY_OD[d] = load_sunday_od(d, sunday_ref_dates(d), INTERIM_DIR / "od")


def find_closed_cells(d):
    """從人數找停駛：平常週日至少 50 人、當天不到 2%（或不到 1 人）、連續兩小時以上的格子，
    再往前後延伸到同樣幾乎沒人的相鄰時段。"""
    actual = np.nan_to_num(ACTUAL[d]).reshape(N_STATIONS, N_HOURS)
    base = np.nan_to_num(BASELINE[d]).reshape(N_STATIONS, N_HOURS)
    low = actual <= np.maximum(1.0, 0.02 * base)
    closed = np.zeros((N_STATIONS, N_HOURS), bool)
    for s in range(N_STATIONS):
        core = low[s] & (base[s] >= 50)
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
                while lo - 1 >= 0 and low[s, lo - 1]:
                    lo -= 1
                while hi + 1 < N_HOURS and low[s, hi + 1]:
                    hi += 1
                closed[s, lo:hi + 1] = True
            k = j + 1
    return closed.reshape(-1)


def complete_closures():
    """停駛表只涵蓋 7–22 時、平常至少 100 人的格子，用 find_closed_cells 補上 23 時以後和人少的站。"""
    for d in ACTUAL:
        CLOSED[d] = find_closed_cells(d) | CLOSED[d]


def load_gust_forecast(forecast_dir, lead_days):
    """Open-Meteo Previous Runs 的逐時陣風預報（km/h），各地點平均。lead_days 是幾天前發的預報。"""
    frames = [pd.DataFrame(json.loads(f.read_text())["hourly"]) for f in sorted(Path(forecast_dir).glob("*.json"))]
    w = pd.concat(frames)
    w["time"] = pd.to_datetime(w.time)
    return w.groupby("time")[f"wind_gusts_10m_previous_day{lead_days}"].mean()

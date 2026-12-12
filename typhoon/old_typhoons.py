"""2017–2023 年的颱風停班日（全天），整理成和 2024–2026 一樣的格式，加進 data.py 的字典。只用來估各站係數。

- 平常週日：辦公日曆表裡前一個週五和後一個週一上班、週六放假，而且不在臺北市停班紀錄裡的週日。
- 停駛：7–22 時、平常週日至少 50 人、當天進出站都是 0 的格子；同一站有兩小時以上，就把頭尾之間都算停駛。
"""
import io

import numpy as np
import pandas as pd

from config import INTERIM_DIR, N_SUNDAYS, OLD_TYPHOONS, RAW_DIR, STATION_ALIASES
from data import (ACTUAL, BASELINE, CELL_HOUR, CELL_STATION, CLOSED, EVENT, HOURS, N_CELLS, N_STATIONS, STATIONS,
                  SUNDAY_OD, VALID, load_sunday_od, nanmedian)


def load_calendar():
    """辦公日曆表：off = 0 上班、2 放假。檔案的編碼各年不同。"""
    frames = []
    for f in sorted((RAW_DIR / "calendar_hist").glob("*.csv")):
        raw = f.read_bytes()
        for encoding in ("utf-8-sig", "cp950", "big5hkscs"):
            try:
                text = raw.decode(encoding)
                break
            except UnicodeDecodeError:
                pass
        x = pd.read_csv(io.StringIO(text)).iloc[:, :4]
        x.columns = ["date", "wd", "off", "note"]
        frames.append(x)
    cal = pd.concat(frames)
    cal["date"] = pd.to_datetime(cal.date.astype(str), format="%Y%m%d")
    return cal.set_index("date")


def load_old_counts():
    """舊月份的進站、出站人數，每天一列、每格一欄（欄的順序和 data.py 相同）。"""
    sh = pd.concat([pd.read_parquet(f) for f in sorted((INTERIM_DIR / "station_hour_hist").glob("*.parquet"))])
    sh["date"] = pd.to_datetime(sh.date)
    sh["station"] = sh.station.replace(STATION_ALIASES)
    sh = sh[sh.station.isin(STATIONS) & sh.hour.isin(list(range(6, 24)) + [0, 1])].copy()
    sh["h"] = sh.hour.replace({0: 24, 1: 25})
    sh = sh.groupby(["date", "h", "station"], as_index=False)[["n_in", "n_out"]].sum(min_count=1)
    columns = [(s, h) for s in STATIONS for h in HOURS]
    entries = sh.pivot(index="date", columns=["station", "h"], values="n_in")
    exits = sh.pivot(index="date", columns=["station", "h"], values="n_out")
    return entries.reindex(columns=columns), exits.reindex(columns=columns)


def old_closed_cells(actual_in, actual_out, base):
    zero = ((np.nan_to_num(actual_in) == 0) & (np.nan_to_num(actual_out) == 0) & (base >= 50)
            & (CELL_HOUR >= 7) & (CELL_HOUR <= 22))
    closed = np.zeros(N_CELLS, bool)
    for s in range(N_STATIONS):
        hours = CELL_HOUR[(CELL_STATION == s) & zero]
        if len(hours) >= 2:
            closed |= (CELL_STATION == s) & (CELL_HOUR >= hours.min()) & (CELL_HOUR <= hours.max())
    return closed


def add_old_typhoon_days(k=N_SUNDAYS):
    """把舊颱風日加進 data.py 的字典，回傳它們的日期。k 是基準用幾個平常週日。"""
    cal = load_calendar()
    closure = pd.read_csv(RAW_DIR / "closure_taipei/closure_taipei.csv")
    closure_dates = set(pd.to_datetime(dict(year=closure["民國年"] + 1911, month=closure["月"], day=closure["日"])))
    entries, exits = load_old_counts()

    def normal_sunday(x):
        friday, saturday, monday = x - pd.Timedelta(2, "D"), x - pd.Timedelta(1, "D"), x + pd.Timedelta(1, "D")
        if x in closure_dates or x not in entries.index:
            return False
        try:
            return cal.off[friday] == 0 and cal.off[monday] == 0 and cal.off[saturday] == 2
        except KeyError:
            return False

    for d, name in OLD_TYPHOONS.items():
        day = pd.Timestamp(d)
        x = day - pd.Timedelta((day.day_of_week - 6) % 7 or 7, "D")      # 前一個週日
        refs = []
        while len(refs) < max(k, 4) and x >= entries.index.min():
            if normal_sunday(x):
                refs.append(x)
            x -= pd.Timedelta(7, "D")
        assert len(refs) >= 4, (d, refs)

        # 有值的格子照最近 4 個週日決定，和 data.sunday_baseline 一樣；舊月份只下載到颱風前幾週，週日可能不到 k 個
        recent = entries.loc[refs[:4]].values.astype(float)
        base = np.where(np.isfinite(recent).any(0), nanmedian(entries.loc[refs].values.astype(float)), np.nan)
        actual = entries.loc[day].values.astype(float)
        closed = old_closed_cells(actual, exits.loc[day].values.astype(float), base)
        # 颱風日沒有紀錄的格子是 0 人：OD 檔裡當天有這個時段，只是這一站沒有人
        actual = np.where(np.isfinite(actual), actual, np.where(np.isfinite(base), 0.0, np.nan))

        ACTUAL[d] = actual
        BASELINE[d] = base
        VALID[d] = np.isfinite(actual) & np.isfinite(base)
        CLOSED[d] = closed
        EVENT[d] = name
        SUNDAY_OD[d] = load_sunday_od(d, refs[:4], INTERIM_DIR / "od_hist")
    return list(OLD_TYPHOONS)

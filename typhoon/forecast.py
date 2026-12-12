"""讀 fetch_forecast.py 下載的預報，組成「颱風前一天 20 時拿得到的預報」。

Open-Meteo 的 previous_day1 是每個小時往前 24 小時的預報。用 2026 的 Single Runs 核對過
（e1_forecast_timing.py）：它取的是初始時間在「那個小時往前 24 小時」以前的最新一次 run。
模式算完到公開要 4–6 小時，所以前一天 20 時拿得到的，是前一天臺北 8 時（UTC 0 時）以前開始的 run；
臺北 14 時（UTC 6 時）開始的 run 大約 18–20 時公開，GFS、ICON 通常趕得上。各模式的 previous_day1：

    模式            換 run 的時間          目標日幾時以前用的是「前一天 8 時以前的 run」
    GFS、ICON       每 6 小時              14 時（14–19 時用前一天 14 時的 run）
    ECMWF           每 6 小時、早 2 小時   12 時
    JMA             每 12 小時             20 時

時間來源（source）：

    "pd1"、"pd2"   整天都用 previous_day1 或 previous_day2
    "safe"         上表的時間以前用 previous_day1，之後用 previous_day2（一定拿得到）
    "late"         同 safe，但 GFS、ICON 放寬到 20 時（假設前一天 14 時的 run 趕得上）
    "run_safe"     前一天臺北 8 時那次 run 的完整預報（一定拿得到；只有 2026 有存檔）
    "run_late"     同 run_safe，但 GFS、ICON 用前一天臺北 14 時那次 run（只有 2026）
"""
import functools
import json

import numpy as np
import pandas as pd

from config import MULTIMODEL_DIR, WEATHER_MODELS, ZONES

VARIABLES = {"rain": "precipitation", "gust": "wind_gusts_10m"}


@functools.lru_cache(maxsize=None)
def previous_runs():
    """長表：time（臺北時間）、zone、model、lead（1、2）、rain、gust。"""
    frames = []
    for f in sorted(MULTIMODEL_DIR.glob("previous_runs_*.json")):
        zone = next(z for z in ZONES if f.name.startswith(f"previous_runs_{z}_"))
        hourly = json.loads(f.read_text())["hourly"]
        for model in WEATHER_MODELS:
            for lead in (1, 2):
                frames.append(pd.DataFrame({
                    "time": pd.to_datetime(hourly["time"]), "zone": zone, "model": model, "lead": lead,
                    **{k: hourly.get(f"{v}_previous_day{lead}_{model}") for k, v in VARIABLES.items()}}))
    return pd.concat(frames, ignore_index=True).astype({"rain": float, "gust": float})


@functools.lru_cache(maxsize=None)
def single_runs():
    """長表：run（UTC 初始時間）、time（臺北時間）、zone、model、rain、gust。"""
    frames = []
    for f in sorted(MULTIMODEL_DIR.glob("single_run_*.json")):
        run = pd.Timestamp(f.stem.removeprefix("single_run_") + ":00")
        for zone, data in json.loads(f.read_text()).items():
            hourly = data["hourly"]
            for model in WEATHER_MODELS:
                frames.append(pd.DataFrame({
                    "run": run, "time": pd.to_datetime(hourly["time"]), "zone": zone, "model": model,
                    **{k: hourly.get(f"{v}_{model}") for k, v in VARIABLES.items()}}))
    return pd.concat(frames, ignore_index=True).astype({"rain": float, "gust": float})


@functools.lru_cache(maxsize=None)
def zone_mean_previous_runs():
    """previous_runs 各地點平均：index (model, lead, time)。"""
    return previous_runs().groupby(["model", "lead", "time"])[["rain", "gust"]].mean()


@functools.lru_cache(maxsize=None)
def zone_mean_single_runs():
    """single_runs 各地點平均：index (model, run, time)。"""
    return single_runs().groupby(["model", "run", "time"])[["rain", "gust"]].mean()


def day_hours(d):
    """目標日 0 時到隔天 1 時的 26 個小時。"""
    return pd.date_range(pd.Timestamp(d), periods=26, freq="h")


SAFE_CUT = {"gfs_seamless": 14, "icon_seamless": 14, "ecmwf_ifs025": 12, "jma_seamless": 20}
LATE_CUT = {"gfs_seamless": 20, "icon_seamless": 20, "ecmwf_ifs025": 12, "jma_seamless": 20}
LATE_RUN_MODELS = ("gfs_seamless", "icon_seamless")


@functools.lru_cache(maxsize=None)
def available(d, source, model, variable):
    """目標日 d 的逐時預報（0 時到隔天 1 時，各地點平均）。沒有資料回傳全是 NaN 的序列。"""
    hours = day_hours(d)
    day = pd.Timestamp(d)
    if source in ("pd1", "pd2", "safe", "late"):
        table = zone_mean_previous_runs()[variable]
        lead1 = table[model, 1].reindex(hours)
        lead2 = table[model, 2].reindex(hours)
        if source == "pd1":
            return lead1
        if source == "pd2":
            return lead2
        cut = day + pd.Timedelta((SAFE_CUT if source == "safe" else LATE_CUT)[model], "h")
        return lead1.where(hours < cut, lead2)
    init_hour = 6 if source == "run_late" and model in LATE_RUN_MODELS else 0
    run = day - pd.Timedelta(1, "D") + pd.Timedelta(init_hour, "h")
    table = zone_mean_single_runs()[variable]
    if (model, run) not in table.index.droplevel("time"):
        return pd.Series(np.nan, hours)
    return table[model, run].reindex(hours)


def ensemble(d, source, models, variable, how="mean"):
    """幾個模式合起來的逐時預報（跳過沒有這個變數的模式）。"""
    series = pd.concat([available(d, source, m, variable) for m in models], axis=1)
    return series.mean(axis=1) if how == "mean" else series.max(axis=1)

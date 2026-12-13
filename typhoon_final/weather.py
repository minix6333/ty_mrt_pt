"""颱風前一天晚上 8 點拿得到的天氣預報，整理成模型要的幾個數字。

Open-Meteo 的 previous_day1 是「每個小時往前 24 小時」的預報，previous_day2 是往前 48 小時。
目標日下午以後的小時，previous_day1 會用到前一天下午才開始算的預報，晚上 8 點還沒公開。
所以每個模式有一個截止時間（config.SAFE_CUT_HOUR），之前用 previous_day1，之後用 previous_day2。
"""
import functools
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import FORECAST_DIR, HOURS, KHANUN, OBSERVED_WEATHER_DIR, SAFE_CUT_HOUR, STATION_ZONE_FILE, ZONES

N_HOURS_LOADED = 26                     # 一天讀目標日 0 時到隔天 1 時
DAYTIME = slice(6, 24)                  # 其中 6–23 時的位置
# 各地點有幾成的車站，雨量和相對陣風照這個比例加權平均
ZONE_WEIGHT = pd.read_csv(STATION_ZONE_FILE).zone.value_counts(normalize=True)[list(ZONES)].values


@dataclass(frozen=True)
class Weather:
    """一天的天氣。"""
    rain_day: float                     # 6–23 時的雨量合計（mm），4 個模式平均、照車站數加權
    gust_day: float                     # 6–23 時的最大陣風（km/h），GFS、ICON 和 4 個地點平均
    gust: np.ndarray                    # 每個時段的陣風（km/h），算法同上，用來判斷停駛
    relative_gust: np.ndarray           # 每個時段的陣風比當天其他時段大多少，只用 ICON、照車站數加權
    relative_gust_mean: np.ndarray      # 同上，用 GFS、ICON 平均（消融實驗用）


def relative_gust(gust):
    """前後 3 小時平均的陣風取 log，再減掉當天的平均。"""
    smooth = pd.Series(ZONE_WEIGHT @ gust).rolling(3, center=True, min_periods=1).mean().values[HOURS]
    log_gust = np.log1p(smooth)
    return log_gust - log_gust.mean()


def summarize(rain, gust, gust_icon):
    """三個輸入都是 地點 × 26 個小時。"""
    network_gust = gust.mean(axis=0)
    return Weather(rain_day=(ZONE_WEIGHT @ rain)[DAYTIME].sum(), gust_day=network_gust[DAYTIME].max(),
                   gust=network_gust[HOURS], relative_gust=relative_gust(gust_icon), relative_gust_mean=relative_gust(gust))


@functools.lru_cache(maxsize=None)
def previous_runs(zone):
    """一個地點的全部預報存檔，index 是時間。"""
    files = sorted(FORECAST_DIR.glob(f"previous_runs_{zone}_*.json"))
    table = pd.concat([pd.DataFrame(json.loads(f.read_text())["hourly"]) for f in files]).set_index("time").astype(float)
    table.index = pd.to_datetime(table.index)
    return table


def hourly_forecast(date, variable, model, timing):
    """逐時預報，地點 × 26 個小時。timing："safe" 是晚上 8 點拿得到的；"day1"、"day2" 整天用同一種。"""
    hours = pd.date_range(date, periods=N_HOURS_LOADED, freq="h")
    day1, day2 = (np.array([previous_runs(zone).loc[hours, f"{variable}_previous_day{k}_{model}"] for zone in ZONES])
                  for k in (1, 2))
    if timing == "safe":
        return np.where(np.arange(N_HOURS_LOADED) < SAFE_CUT_HOUR[model], day1, day2)
    return {"day1": day1, "day2": day2}[timing]


def observed_weather(date):
    zones = json.loads((OBSERVED_WEATHER_DIR / f"{date}.json").read_text())
    rain, gust = (np.array([zones[z]["hourly"][v][:N_HOURS_LOADED] for z in ZONES]) for v in ("precipitation", "wind_gusts_10m"))
    return summarize(rain, gust, gust)


@functools.lru_cache(maxsize=None)
def load_weather(date, timing="safe"):
    if date in KHANUN:
        return observed_weather(date)
    rain = np.mean([hourly_forecast(date, "precipitation", m, timing) for m in SAFE_CUT_HOUR], axis=0)
    gfs, icon = (hourly_forecast(date, "wind_gusts_10m", m, timing) for m in ("gfs_seamless", "icon_seamless"))
    return summarize(rain, (gfs + icon) / 2, icon)

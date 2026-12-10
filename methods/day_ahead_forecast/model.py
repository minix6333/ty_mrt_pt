"""颱風日的前一天預測。一站一小時的人數拆成四個部分相乘：

    人數(站, 時) = 平常週日(站, 時) × 各站係數(站) × exp(a + b × 陣風(時)) × 停駛結構(站, 時)

- 陣風：h−6 時到 h 時的最大預報陣風（km/h ÷ 100）。
- a、b：其他颱風日每小時「全網實際 ÷ 全網基準」的 Poisson 迴歸，權重是基準人數。
- 各站係數：這一站實際 ÷（基準 × 當時全網剩幾成），2024–2026 和 2017–2023 的颱風日一起估；
  再乘一個常數，讓訓練日的預測總數等於實際總數。
- 停駛結構：停駛的站是 0；其他站乘上平常週日從這一站出發、目的地沒停駛的旅次比例。
  預測時用預報陣風判斷停駛：陣風 ≥ 88 km/h 的小時，高架與平面段 37 站停駛。
"""
import functools
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from config import CLOSURE_GUST_KMH, DAYS_2024, DAYS_2026, FORECAST_LEAD_DAYS, GUST_WINDOW_HOURS, TYPHOON_DATES
from data import (ACTUAL, BASELINE, CELL_HOUR, CELL_STATION, CLOSED, ELEVATED_INDEX, EVENT, HOURS, N_HOURS,
                  N_STATIONS, SUNDAY_OD, VALID, add_typhoon_days, complete_closures, load_gust_forecast)
from old_typhoons import add_old_typhoon_days

GUST = {}         # "forecast" → 逐時預報陣風（km/h）
OPEN_SHARE = {}   # 日期 → 用實際停駛算的停駛結構（訓練時用）


class Params(NamedTuple):
    a: float
    b: float
    station_factor: np.ndarray


def prepare(forecast_dir):
    """讀進颱風日的資料與陣風預報，回傳 2017–2023 颱風日的日期。"""
    GUST["forecast"] = load_gust_forecast(forecast_dir, FORECAST_LEAD_DAYS)
    add_typhoon_days()
    old_days = add_old_typhoon_days()
    complete_closures()
    for d in ACTUAL:
        OPEN_SHARE[d] = open_share(d, closed_actual(d))
    return old_days


def other_typhoons(d, pool):
    """pool 裡和 d 不是同一場颱風的日子。"""
    return [x for x in pool if EVENT[x] != EVENT[d]]


# ---------- 陣風與停駛 ----------

@functools.lru_cache(maxsize=None)
def gust_feature(d):
    gust = GUST["forecast"]
    day = pd.Timestamp(d)
    at = lambda h: day + pd.Timedelta(int(h), "h")
    return np.array([np.nanmax(gust[at(h - GUST_WINDOW_HOURS): at(h)].values) for h in HOURS]) / 100


def closed_from_gust(d):
    """預報陣風 ≥ 88 km/h 的小時高架站停駛，排成 時段 × 車站。"""
    day = pd.Timestamp(d)
    gust = GUST["forecast"].reindex([day + pd.Timedelta(int(h), "h") for h in HOURS]).values.astype(float)
    closed = np.zeros((N_HOURS, N_STATIONS), bool)
    closed[np.ix_(np.where(gust >= CLOSURE_GUST_KMH)[0], ELEVATED_INDEX)] = True
    return closed


def closed_actual(d):
    """實際的停駛，排成 時段 × 車站。"""
    return CLOSED[d].reshape(N_STATIONS, N_HOURS).T.copy()


def open_share(d, closed):
    """停駛結構。closed 是 時段 × 車站。停駛的站是 0，其他站是目的地沒停駛的旅次比例。"""
    od = SUNDAY_OD[d]
    total = od.sum(2)
    share = np.ones((N_STATIONS, N_HOURS))
    for k in range(N_HOURS):
        c = closed[k]
        if not c.any():
            continue
        to_closed = od[k][:, :N_STATIONS][:, c].sum(1)
        share[:, k] = np.where(total[k] > 0, 1 - to_closed / np.where(total[k] > 0, total[k], 1), 1.0)
        share[c, k] = 0.0
    return share.reshape(-1)


# ---------- 全網水準與各站係數 ----------

def hourly_totals(d):
    """每個時段、有車的格子：實際人數合計、基準（乘上停駛結構）合計。"""
    running = VALID[d] & ~CLOSED[d]
    base = BASELINE[d] * OPEN_SHARE[d]
    actual = np.bincount(CELL_HOUR - 6, np.where(running, ACTUAL[d], 0), N_HOURS)
    expected = np.bincount(CELL_HOUR - 6, np.where(running, base, 0), N_HOURS)
    return actual, expected


def network_ratio(d):
    """每個時段全網剩幾成（有車的格子）。"""
    actual, expected = hourly_totals(d)
    return np.where(expected > 0, actual / np.where(expected > 0, expected, 1), np.nan)


def fit_level(train):
    """log(全網剩幾成) = a + b × 陣風。"""
    X, y, w = [], [], []
    for d in train:
        actual, expected = hourly_totals(d)
        k = expected > 0
        X.append(gust_feature(d)[k])
        y += list(actual[k] / expected[k])
        w += list(expected[k])
    model = PoissonRegressor(alpha=0.0, max_iter=5000, tol=1e-10)
    model.fit(np.concatenate(X).reshape(-1, 1), np.array(y), sample_weight=np.array(w))
    return model.intercept_, model.coef_[0]


def station_factor(days):
    """各站相對高低：這一站實際人數 ÷（基準 × 停駛結構 × 當時全網剩幾成），有車的格子合計。不需要天氣。"""
    num = np.zeros(N_STATIONS)
    den = np.zeros(N_STATIONS)
    for d in days:
        running = VALID[d] & ~CLOSED[d]
        ratio = network_ratio(d)[CELL_HOUR - 6]
        num += np.bincount(CELL_STATION, np.where(running, ACTUAL[d], 0), N_STATIONS)
        den += np.bincount(CELL_STATION, np.where(running, BASELINE[d] * OPEN_SHARE[d] * ratio, 0), N_STATIONS)
    return np.where(den > 0, num / np.where(den > 0, den, 1), 1.0)


def fit(train, station_days):
    """a、b 用 train（有預報的颱風日）估；各站係數用 station_days 估，再用 train 把總數對齊。"""
    a, b = fit_level(train)
    factor = station_factor(station_days)
    num = den = 0.0
    for d in train:
        running = VALID[d] & ~CLOSED[d]
        curve = np.exp(a + gust_feature(d) * b)[CELL_HOUR - 6]
        num += ACTUAL[d][running].sum()
        den += (BASELINE[d] * OPEN_SHARE[d] * curve * factor[CELL_STATION])[running].sum()
    return Params(a, b, factor * num / den)


def level(d, params):
    """每個時段的全網剩幾成。"""
    return np.exp(params.a + gust_feature(d) * params.b)


def predict(d, params, closed):
    """整天 108 站 × 20 時段的預測。closed 是 時段 × 車站 的停駛。"""
    return BASELINE[d] * params.station_factor[CELL_STATION] * level(d, params)[CELL_HOUR - 6] * open_share(d, closed)


# ---------- 回測 ----------

def leave_one_typhoon_out(old_days):
    """每一天的參數只用其他場颱風估。回傳 {日期: 參數}。"""
    params = {}
    for d in TYPHOON_DATES:
        others = other_typhoons(d, TYPHOON_DATES)
        params[d] = fit(others, others + old_days)
    return params


def train_on_2024(old_days):
    """只用 2024 的颱風估，套到 2026 的 4 天。回傳 {日期: 參數}。"""
    params = fit(DAYS_2024, DAYS_2024 + old_days)
    return {d: params for d in DAYS_2026}


def day_ahead(params):
    """前一天的預測：停駛用預報陣風判斷。"""
    return {d: predict(d, p, closed_from_gust(d)) for d, p in params.items()}


def wape(days, pred, mask=None):
    """逐站逐時的 WAPE：錯的人數合計 ÷ 實際人數合計。"""
    error = total = 0.0
    for d in days:
        m = VALID[d] if mask is None else mask[d]
        error += np.abs(ACTUAL[d] - pred[d])[m].sum()
        total += ACTUAL[d][m].sum()
    return error / total

"""颱風日的前一天預測（整合版）。一站一小時的人數拆成四個部分相乘：

    人數(站, 時) = 平常週日(站, 時) × 各站係數(站, 時) × 全網剩幾成(時) × 停駛結構(站, 時)

全網剩幾成有兩種算法，由 Spec.day_features 決定：

    None（原本的做法）   全網剩幾成(時) = exp(a + 逐時特徵(時) · b + 時段形狀(時))
    有給（整合版）       全網剩幾成(時) = 整天剩幾成 × 一天之內的分配(時)
                         整天剩幾成 = exp(a + 整天特徵 · b)，其他颱風日的脊迴歸（一天一個點）
                         一天之內的分配 ∝ exp(逐時特徵(時) · β + 時段形狀(時))，調成不改變整天的總數

每個部分怎麼算由 Spec 決定，實驗（e2–e5）就是換 Spec 的欄位比較；最後採用的是檔案最下面的 INTEGRATED。

- 平常週日：往前 n_sundays 個平常週日的中位數。
- 預報特徵：從「前一天 20 時拿得到的預報」（forecast.py）算，見 HOUR_FEATURES、DAY_FEATURES。
- 逐時特徵的係數、時段形狀：其他颱風日每小時全網人數的 Poisson 迴歸；時段形狀往 0 收縮。
- 各站係數：這一站實際 ÷（基準 × 當時全網剩幾成），2024–2026 和 2017–2023 的颱風日一起估。
  可以一站每小時一個，人少的格子往這一站整天的係數收縮。
- 停駛結構：停駛的站是 0。od_share 時（原本的做法）其他站再乘上平常週日從這一站出發、目的地沒停駛的旅次比例；
  整合版不乘，因為它分不出哪些站會掉比較多（e7_od_share.py）。
  預測時用預報陣風判斷停駛：陣風 ≥ 88 km/h 的小時，北捷的高架與平面段 37 站停駛。
  環狀線是另一家公司營運，停駛的時間和北捷不一樣（e6_circular_line.py），預設不跟著停。
"""
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np

import data
from config import CLOSURE_GUST_KMH, DAYS_2024, DAYS_2026, GUST_WINDOW_HOURS, TYPHOON_DATES
from data import (ACTUAL, BASELINE, CELL_HOUR, CELL_STATION, CIRCULAR_INDEX, CLOSED, ELEVATED_INDEX, EVENT, HOURS, N_CELLS,
                  N_HOURS, N_STATIONS, OLD_DAYS, OPEN_SHARE, PREPARED, SUNDAY_OD, VALID)
from forecast import ensemble
from old_typhoons import add_old_typhoon_days

ICON = ("icon_seamless",)
GFS_ICON = ("gfs_seamless", "icon_seamless")
ALL_MODELS = ("ecmwf_ifs025", "gfs_seamless", "jma_seamless", "icon_seamless")

HOUR_INDEX = CELL_HOUR - 6


@dataclass(frozen=True)
class Spec:
    n_sundays: int = 4                    # 平常週日基準用幾個週日
    source: str = "pd2"                   # 預報的時間來源（forecast.py）
    test_source: str | None = None        # 2026 的考題日改用這個來源（run_safe、run_late）
    gust_models: tuple = ICON             # 陣風特徵用哪些模式（平均）
    rain_models: tuple = ALL_MODELS       # 雨量特徵用哪些模式（平均）
    day_features: tuple | None = None     # 整天剩幾成的預報特徵；None 是不分兩階段（原本的做法）
    day_ridge: float = 1.0                # 整天特徵的係數往 0 收縮的強度（特徵先標準化）
    clamp: bool = True                    # 考題日的整天特徵超出訓練日的範圍時，拉回範圍內
    hour_features: tuple = ("gust6",)     # 逐時的預報特徵
    hour_shape: float | None = None       # 時段形狀往 0 收縮的強度（相當於幾天的資料）；None 是不用時段形狀
    station_hours: float | None = None    # 各站係數一站每小時一個，往整天的係數收縮的強度（相當於幾個人）；None 是一站一個
    use_old: bool = True                  # 各站係數加進 2017–2023 的颱風日
    closure_models: tuple = ICON          # 判斷停駛用哪些模式的陣風
    closure_how: str = "mean"             # mean：平均 ≥ 門檻；any：任一個 ≥ 門檻；all：全部 ≥ 門檻
    closure_threshold: float = CLOSURE_GUST_KMH
    closure_circular: bool = False        # 預報判斷停駛時，環狀線 11 站也跟著北捷的高架段停（typhoon_patch 的做法）
    od_share: bool = True                 # 沒停駛的站乘上「目的地沒停駛的旅次比例」（原本的做法；整合版不用）


class DayLevel(NamedTuple):
    intercept: float
    coef: np.ndarray             # 標準化後各整天特徵的係數
    mean: np.ndarray             # 訓練日各特徵的平均、標準差、最小、最大
    scale: np.ndarray
    low: np.ndarray
    high: np.ndarray


class Params(NamedTuple):
    day: DayLevel | None         # 整天剩幾成（原本的做法是 None）
    coef: np.ndarray             # 截距和各逐時特徵的係數
    hour_effect: np.ndarray      # 時段形狀，20 個時段
    station: np.ndarray          # 各站係數，每格一個


# ---------- 資料 ----------

def prepare(spec):
    """把 data.py 的字典換成這個 Spec 要的內容：基準用 n_sundays 個週日，訓練用的停駛結構照 od_share 算。
    實際停駛一律照 4 個週日的基準找，不隨基準改變。"""
    stores = (ACTUAL, BASELINE, VALID, CLOSED, EVENT, SUNDAY_OD, OPEN_SHARE)
    n_sundays, key = spec.n_sundays, (spec.n_sundays, spec.od_share)
    if key not in PREPARED:
        if (4, True) not in PREPARED and key != (4, True):
            prepare(Spec(n_sundays=4, od_share=True))
        closed = dict(CLOSED)
        for store in stores:
            store.clear()
        data.add_typhoon_days(n_sundays)
        old_days = add_old_typhoon_days(n_sundays)
        if closed:
            CLOSED.update(closed)
        else:
            data.complete_closures()
        for d in ACTUAL:
            OPEN_SHARE[d] = open_share(d, closed_actual(d), spec.od_share)
        PREPARED[key] = ([dict(store) for store in stores], old_days)
    contents, old_days = PREPARED[key]
    for store, content in zip(stores, contents):
        store.clear()
        store.update(content)
    OLD_DAYS[:] = old_days


def other_typhoons(d, pool):
    """pool 裡和 d 不是同一場颱風的日子。"""
    return [x for x in pool if EVENT[x] != EVENT[d]]


# ---------- 預報特徵 ----------

def gust_by_hour(d, source, models):
    """0 時到隔天 1 時的預報陣風（km/h），26 個小時。"""
    return ensemble(d, source, models, "gust").values


def feature_gust6(d, spec, source):
    """h−6 時到 h 時的最大預報陣風（km/h ÷ 100）。"""
    gust = gust_by_hour(d, source, spec.gust_models)
    return np.array([np.nanmax(gust[h - GUST_WINDOW_HOURS: h + 1]) for h in HOURS]) / 100


def feature_gust_tilt(d, spec, source):
    """這個小時的陣風比當天其他時段大多少：log(1 + 前後 3 小時平均陣風) 減掉當天 6 時以後的平均。"""
    gust = gust_by_hour(d, source, spec.gust_models)
    smooth = np.array([np.nanmean(gust[max(h - 1, 0): h + 2]) for h in HOURS])
    log_gust = np.log1p(smooth)
    return log_gust - log_gust.mean()


def feature_rain_tilt(d, spec, source):
    """這個小時的雨比當天其他時段大多少：log(1 + 前後 3 小時平均雨量) 減掉當天 6 時以後的平均。"""
    rain = ensemble(d, source, spec.rain_models, "rain").values
    log_rain = np.log1p(np.array([np.nanmean(rain[max(h - 1, 0): h + 2]) for h in HOURS]))
    return log_rain - log_rain.mean()


def feature_rain_day(d, spec, source):
    """6–23 時的預報雨量合計（log(1 + mm)），整天同一個值。"""
    rain = ensemble(d, source, spec.rain_models, "rain").values
    return np.full(N_HOURS, np.log1p(np.nansum(rain[6:24])))


def feature_gust_day(d, spec, source):
    """6–23 時的最大預報陣風（km/h ÷ 100），整天同一個值。"""
    gust = gust_by_hour(d, source, spec.gust_models)
    return np.full(N_HOURS, np.nanmax(gust[6:24]) / 100)


HOUR_FEATURES = {"gust6": feature_gust6, "gust_tilt": feature_gust_tilt, "rain_tilt": feature_rain_tilt}
DAY_FEATURES = {"rain_day": feature_rain_day, "gust_day": feature_gust_day}


def hour_features(d, spec, source):
    """時段 × 逐時特徵。"""
    return np.column_stack([np.zeros((N_HOURS, 0))] + [HOUR_FEATURES[name](d, spec, source) for name in spec.hour_features])


def day_features(d, spec, source):
    """各整天特徵，一個特徵一個數。"""
    return np.array([DAY_FEATURES[name](d, spec, source)[0] for name in spec.day_features])


def source_of(d, spec, test):
    """d 當考題日時用哪個時間來源。"""
    if test and spec.test_source and d in DAYS_2026:
        return spec.test_source
    return spec.source


# ---------- 停駛 ----------

def closed_from_gust(d, spec, source):
    """預報陣風 ≥ 門檻的小時北捷的高架站停駛（closure_circular 時環狀線也停），排成 時段 × 車站。"""
    gust = np.column_stack([gust_by_hour(d, source, (m,))[HOURS] for m in spec.closure_models])
    over = gust >= spec.closure_threshold
    if spec.closure_how == "mean":
        stop = np.nanmean(gust, axis=1) >= spec.closure_threshold
    elif spec.closure_how == "any":
        stop = over.any(axis=1)
    else:
        stop = over.all(axis=1)
    stations = np.concatenate([ELEVATED_INDEX, CIRCULAR_INDEX]) if spec.closure_circular else ELEVATED_INDEX
    closed = np.zeros((N_HOURS, N_STATIONS), bool)
    closed[np.ix_(np.where(stop)[0], stations)] = True
    return closed


def closed_actual(d):
    """實際的停駛，排成 時段 × 車站。"""
    return CLOSED[d].reshape(N_STATIONS, N_HOURS).T.copy()


def open_share(d, closed, od_share=True):
    """停駛結構。closed 是 時段 × 車站。停駛的站是 0；其他站在 od_share 時是目的地沒停駛的旅次比例，否則是 1。"""
    share = np.ones((N_STATIONS, N_HOURS))
    od = SUNDAY_OD[d]
    total = od.sum(2)
    for k in range(N_HOURS):
        c = closed[k]
        if not c.any():
            continue
        if od_share:
            to_closed = od[k][:, :N_STATIONS][:, c].sum(1)
            share[:, k] = np.where(total[k] > 0, 1 - to_closed / np.where(total[k] > 0, total[k], 1), 1.0)
        share[c, k] = 0.0
    return share.reshape(-1)


# ---------- 全網水準 ----------

def hourly_totals(d):
    """每個時段、有車的格子：實際人數合計、基準（乘上停駛結構）合計。"""
    running = VALID[d] & ~CLOSED[d]
    base = BASELINE[d] * OPEN_SHARE[d]
    actual = np.bincount(HOUR_INDEX, np.where(running, ACTUAL[d], 0), N_HOURS)
    expected = np.bincount(HOUR_INDEX, np.where(running, base, 0), N_HOURS)
    return actual, expected


def network_ratio(d):
    """每個時段全網剩幾成（有車的格子）。"""
    actual, expected = hourly_totals(d)
    return np.where(expected > 0, actual / np.where(expected > 0, expected, 1), np.nan)


def poisson_fit(X, actual, expected, penalty):
    """actual ~ Poisson(expected × exp(X β))，加上 Σ penalty × β² ÷ 2。牛頓法。"""
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(actual.sum() / expected.sum())
    for _ in range(200):
        mu = expected * np.exp(X @ beta)
        gradient = X.T @ (mu - actual) + penalty * beta
        hessian = X.T @ (X * mu[:, None]) + np.diag(penalty)
        step = np.linalg.solve(hessian, gradient)
        beta -= np.clip(step, -1, 1)
        if np.abs(step).max() < 1e-10:
            break
    return beta


def day_ratio(d):
    """整天全網剩幾成（有車的格子）。"""
    actual, expected = hourly_totals(d)
    return actual.sum() / expected.sum()


def fit_day_level(train, spec):
    """log(整天剩幾成) = a + 標準化的整天特徵 · b，一天一個點的脊迴歸。"""
    y = np.log([day_ratio(d) for d in train])
    x = np.array([day_features(d, spec, spec.source) for d in train]).reshape(len(train), -1)
    mean, scale = x.mean(0), x.std(0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (x - mean) / scale
    coef = np.linalg.solve(z.T @ z + spec.day_ridge * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return DayLevel(y.mean(), coef, mean, scale, x.min(0), x.max(0))


def predict_day_level(d, day, spec, source):
    x = day_features(d, spec, source)
    if spec.clamp:
        x = np.clip(x, day.low, day.high)
    return np.exp(day.intercept + (x - day.mean) / day.scale @ day.coef)


def fit_hourly(train, spec):
    """每小時全網人數的 Poisson 迴歸，回傳 (截距和各逐時特徵的係數, 時段形狀)。
    分兩階段時，每一天的整天剩幾成當成已知，只估一天之內的分配。"""
    X, actual, expected, hour = [], [], [], []
    for d in train:
        act, exp_ = hourly_totals(d)
        keep = exp_ > 0
        X.append(hour_features(d, spec, spec.source)[keep])
        actual.append(act[keep])
        expected.append(exp_[keep] * (day_ratio(d) if spec.day_features is not None else 1.0))
        hour.append(np.where(keep)[0])
    actual, expected, hour = np.concatenate(actual), np.concatenate(expected), np.concatenate(hour)
    X = np.column_stack([np.ones(len(actual)), np.concatenate(X)])
    n_coef = X.shape[1]
    penalty = np.zeros(n_coef)
    if spec.hour_shape is not None:
        X = np.column_stack([X, np.eye(N_HOURS)[hour]])
        one_day = np.bincount(hour, actual, N_HOURS) / len(train)
        penalty = np.concatenate([penalty, spec.hour_shape * one_day])
    beta = poisson_fit(X, actual, expected, penalty)
    hour_effect = beta[n_coef:] if spec.hour_shape is not None else np.zeros(N_HOURS)
    return beta[:n_coef], hour_effect


def level(d, params, spec, source, weight):
    """每個時段的全網剩幾成。weight 是各時段的基準人數（乘上各站係數和停駛結構後的全網合計），
    分兩階段時用來把一天之內的分配調成不改變整天的總數。"""
    curve = np.exp(params.coef[0] + hour_features(d, spec, source) @ params.coef[1:] + params.hour_effect)
    if params.day is None:
        return curve
    return predict_day_level(d, params.day, spec, source) * curve * weight.sum() / (weight * curve).sum()


# ---------- 各站係數 ----------

def station_factor(days, spec):
    """各站相對高低：這一站實際人數 ÷（基準 × 停駛結構 × 當時全網剩幾成），有車的格子合計。不需要天氣。
    回傳每格一個值。station_hours 有給時一站每小時一個：
    (這一格的實際 + m × 整天的係數) ÷ (這一格的分母 + m)，人少的格子接近整天的係數。"""
    num, den = np.zeros(N_CELLS), np.zeros(N_CELLS)
    for d in days:
        running = VALID[d] & ~CLOSED[d]
        ratio = network_ratio(d)[HOUR_INDEX]
        num += np.where(running, ACTUAL[d], 0)
        den += np.where(running, BASELINE[d] * OPEN_SHARE[d] * ratio, 0)
    station_num = np.bincount(CELL_STATION, num, N_STATIONS)
    station_den = np.bincount(CELL_STATION, den, N_STATIONS)
    whole = np.where(station_den > 0, station_num / np.where(station_den > 0, station_den, 1), 1.0)[CELL_STATION]
    if spec.station_hours is None:
        return whole
    return (num + spec.station_hours * whole) / (den + spec.station_hours)


def structure(d, params, share):
    """還沒乘全網剩幾成的部分：基準 × 各站係數 × 停駛結構。回傳 (每格的值, 各時段的全網合計)。"""
    cells = BASELINE[d] * params.station * share
    return cells, np.bincount(HOUR_INDEX, np.where(VALID[d], cells, 0), N_HOURS)


def fit(train, spec):
    """全網剩幾成用 train（有預報的颱風日）估；各站係數另外加上舊颱風日，再用 train 把總數對齊。"""
    day = fit_day_level(train, spec) if spec.day_features is not None else None
    coef, hour_effect = fit_hourly(train, spec)
    station = station_factor(train + OLD_DAYS if spec.use_old else train, spec)
    params = Params(day, coef, hour_effect, station)
    num = den = 0.0
    for d in train:
        running = VALID[d] & ~CLOSED[d]
        cells, weight = structure(d, params, OPEN_SHARE[d])
        num += ACTUAL[d][running].sum()
        den += (cells * level(d, params, spec, spec.source, weight)[HOUR_INDEX])[running].sum()
    return params._replace(station=station * num / den)


def predict(d, params, spec, closed, source):
    """整天每站 × 20 時段的預測。closed 是 時段 × 車站 的停駛。"""
    cells, weight = structure(d, params, open_share(d, closed, spec.od_share))
    return cells * level(d, params, spec, source, weight)[HOUR_INDEX]


# ---------- 回測 ----------

def leave_one_typhoon_out(spec):
    """每一天的參數只用其他場颱風估。回傳 {日期: 參數}。"""
    return {d: fit(other_typhoons(d, TYPHOON_DATES), spec) for d in TYPHOON_DATES}


def train_on_2024(spec):
    """只用 2024 的颱風估，套到 2026 的 4 天。回傳 {日期: 參數}。"""
    params = fit(DAYS_2024, spec)
    return {d: params for d in DAYS_2026}


def day_ahead(params, spec):
    """前一天的預測：停駛用預報陣風判斷。"""
    out = {}
    for d, p in params.items():
        source = source_of(d, spec, test=True)
        out[d] = predict(d, p, spec, closed_from_gust(d, spec, source), source)
    return out


def with_known_level(d, pred):
    """把預測每個小時的全網合計調成實際值（看「全網水準已知」時還剩多少誤差）。"""
    valid = VALID[d]
    actual = np.bincount(HOUR_INDEX, np.where(valid, ACTUAL[d], 0), N_HOURS)
    predicted = np.bincount(HOUR_INDEX, np.where(valid, pred, 0), N_HOURS)
    scale = np.where(predicted > 0, actual / np.where(predicted > 0, predicted, 1), 1.0)
    return pred * scale[HOUR_INDEX]


def wape(days, pred, mask=None):
    """逐站逐時的 WAPE：錯的人數合計 ÷ 實際人數合計。"""
    error = total = 0.0
    for d in days:
        m = VALID[d] if mask is None else mask[d]
        error += np.abs(ACTUAL[d] - pred[d])[m].sum()
        total += ACTUAL[d][m].sum()
    return error / total


# ---------- 幾組固定的設定 ----------

# methods/day_ahead_forecast 的做法：逐時陣風曲線（ICON，previous_day2）
ORIGINAL = Spec()

# 整合版。前一天 20 時一定拿得到的預報；2026 的考題日直接用前一天臺北 8 時那次 run。停駛的站是 0，其他站不調整
INTEGRATED = Spec(n_sundays=4, source="safe", test_source="run_safe", gust_models=GFS_ICON, rain_models=ALL_MODELS,
                  day_features=("rain_day", "gust_day"), hour_features=("gust_tilt",), hour_shape=2.0,
                  station_hours=200.0, closure_models=GFS_ICON, od_share=False)

# 同上，但假設 GFS、ICON 前一天臺北 14 時的 run 趕得上 20 時（公開時間約 18–20 時）
INTEGRATED_LATE = replace(INTEGRATED, source="late", test_source="run_late")

# typhoon_patch 的組合搬到我們的資料上（近似）：8 個週日、4 模式全天雨量（previous_day1）、時段形狀＋相對陣風、
# 各站係數只用新颱風、停駛的站記 0 但不調整其他站、環狀線跟北捷的高架段一起停
PATCH_LIKE = Spec(n_sundays=8, source="pd1", gust_models=ICON, day_features=("rain_day",), clamp=False,
                  hour_features=("gust_tilt",), hour_shape=2.0, use_old=False, od_share=False, closure_circular=True)

"""前一天預測。

    預測人數(站, 時) = 平常週日基準(站, 時)
                     × 全網剩幾成(時)        整天剩幾成 × 一天之內怎麼分配，夾在 0.03–1.2 之間
                     × 車站係數(站, 時)
                     × 停駛調整(站, 時)      停駛的站是 0；還開著的站是「目的地沒停駛的旅次比例」

fit() 從訓練的颱風日估出 Model，predict() 用 Model 預測一天。
程式裡的陣列都是 車站 × 時段；名稱有 network 的是全網合計，只有時段。
"""
from dataclasses import dataclass

import numpy as np

from config import CLOSURE_GUST_KMH, HOURS
from data import IS_CIRCULAR, IS_ELEVATED, N_HOURS, N_STATIONS
from weather import load_weather

NETWORK_RATIO_RANGE = (0.03, 1.2)       # 全網剩幾成的上下限
DAY_RIDGE = 1.0                         # 整天剩幾成：雨量、陣風係數的收縮強度
SHAPE_SHRINK_DAYS = 2                   # 時段形狀往 0 收縮，相當於加入 2 天沒有起伏的資料
STATION_HOUR_SHRINK = 200               # 車站每小時的係數往整天的係數收縮，相當於加入 200 人


@dataclass(frozen=True)
class Settings:
    """全部的設定。預設值就是採用的做法，其他值是消融實驗用的。"""
    n_sundays: int = 8                  # 基準用幾個平常週日
    timing: str = "safe"                # 預報時間，見 weather.py
    use_rain: bool = True               # 整天剩幾成用全天雨量
    use_gust: bool = True               # 整天剩幾成用整天最大陣風
    level_fit: str = "weighted"         # "weighted" 或 "standardized"，見 fit_day_level
    use_shape: bool = True              # 一天之內的分配用時段形狀
    use_relative_gust: bool = True      # 一天之內的分配用相對陣風
    mean_relative_gust: bool = False    # 相對陣風用 GFS、ICON 平均，不只用 ICON
    station_factor: str = "hour"        # "hour" 一站每小時一個、"day" 一站一個、"none" 不用
    use_old_typhoons: bool = True       # 車站係數加入 2017–2021 的颱風日
    use_khanun_level: bool = True       # 2023 卡努也用來估全網剩幾成；否則只用在車站係數
    exclude_closed: bool = False        # 估參數時排除停駛的格子
    predict_closure: bool = True        # 用預報陣風判斷停駛
    circular_closes: bool = False       # 判斷停駛時，環狀線跟著北捷的高架段停
    use_od: bool = True                 # 停駛時用 OD 調整還開著的站
    update: str = "auto"                # 當天修正的方法，見 intraday.py
    known_closure: bool = True          # 當天修正時用已知的停駛重算


@dataclass(frozen=True)
class DayLevel:
    """log(整天剩幾成) = intercept + 天氣特徵 · coef"""
    intercept: float
    coef: np.ndarray
    feature_range: tuple                # 預測時把特徵夾在這個範圍


@dataclass(frozen=True)
class Model:
    day_level: DayLevel
    shape: np.ndarray                   # 時段形狀，20 個時段
    gust_slope: float                   # 相對陣風的係數
    station: np.ndarray                 # 車站係數，車站 × 時段
    settings: Settings


# ---------- 停駛 ----------

def forecast_closure(day, settings):
    """預報陣風達到停駛標準的小時，高架與平面段停駛。"""
    stations = IS_ELEVATED | (IS_CIRCULAR & settings.circular_closes)
    windy = load_weather(day.date, settings.timing).gust >= CLOSURE_GUST_KMH
    return np.outer(stations, windy & settings.predict_closure)


def closure_adjustment(day, closed, settings):
    """停駛的站是 0；還開著的站是平常週日從這一站出發的旅次裡，目的地沒停駛的比例。"""
    if not settings.use_od:
        return np.where(closed, 0.0, 1.0)
    trips = day.sunday_od.sum(axis=2).T
    to_closed = np.einsum("hod,dh->oh", day.sunday_od[:, :, :N_STATIONS], closed)
    open_share = 1 - np.divide(to_closed, trips, out=np.zeros_like(trips), where=trips > 0)
    return np.where(closed, 0.0, open_share)


# ---------- 估參數 ----------

def training_counts(day, settings):
    """估參數用的 (實際人數, 基準人數)。排除停駛的格子時，基準也先乘上停駛調整。"""
    if not settings.exclude_closed:
        return day.actual, day.baseline
    return np.where(day.closed, 0, day.actual), day.baseline * closure_adjustment(day, day.closed, settings)


def day_features(day, settings):
    weather = load_weather(day.date, settings.timing)
    features = []
    if settings.use_rain:
        features.append(np.log1p(weather.rain_day))
    if settings.use_gust:
        features.append(weather.gust_day / 100)
    return np.array(features)


def relative_gust(day, settings):
    weather = load_weather(day.date, settings.timing)
    return weather.relative_gust_mean if settings.mean_relative_gust else weather.relative_gust


def fit_day_level(days, settings):
    """整天剩幾成和天氣的關係，一天一個點的脊迴歸。

    "weighted"      特徵用原本的單位，每天用基準人數加權；預測時不限制特徵的範圍。
    "standardized"  特徵先標準化、每天權重相同；預測時特徵超出訓練範圍就拉回範圍內。
    """
    X = np.array([day_features(day, settings) for day in days])
    counts = [training_counts(day, settings) for day in days]
    actual, baseline = (np.array([c[k].sum() for c in counts]) for k in (0, 1))
    y = np.log(actual / baseline)
    no_limit = (-np.inf, np.inf)

    if settings.level_fit == "weighted":
        weight, scale, limit = baseline / baseline.mean(), 1.0, no_limit
    else:
        std = X.std(axis=0)
        weight, scale, limit = np.ones(len(days)), np.where(std > 0, std, 1.0), (X.min(axis=0), X.max(axis=0))
    x_mean, y_mean = np.average(X, axis=0, weights=weight), np.average(y, weights=weight)
    Z = (X - x_mean) / scale
    coef = np.linalg.solve(Z.T @ (Z * weight[:, None]) + DAY_RIDGE * np.eye(Z.shape[1]), Z.T @ (weight * (y - y_mean))) / scale
    return DayLevel(y_mean - x_mean @ coef, coef, limit)


def fit_within_day(days, settings):
    """一天之內怎麼分配：log(這個時段剩幾成 ÷ 整天剩幾成) = 時段形狀 + 係數 × 相對陣風。
    兩者輪流估到收斂，避免時段形狀先把陣風的影響吸走。回傳 (時段形狀, 相對陣風的係數)。"""
    deviation, weight = [], []
    for day in days:
        actual, baseline = (x.sum(axis=0) for x in training_counts(day, settings))
        ratio = np.clip(actual / baseline, 0.02, 3)
        deviation.append(np.log(ratio) - np.log(actual.sum() / baseline.sum()))
        weight.append(baseline)
    deviation, weight = np.array(deviation), np.array(weight)
    gust = np.array([relative_gust(day, settings) for day in days])

    shape, slope = np.zeros(N_HOURS), 0.0
    for _ in range(30):
        if settings.use_shape:
            shape = (deviation - slope * gust).sum(axis=0) / (len(days) + SHAPE_SHRINK_DAYS)
        if settings.use_relative_gust:
            slope = (weight * gust * (deviation - shape)).sum() / (weight * gust ** 2).sum()
    return shape, slope


def fit_station_factor(days, settings):
    """車站係數 = 實際人數合計 ÷ 預期人數合計，預期人數是基準 × 當時全網剩幾成。
    一站每小時一個，人少的格子往這一站整天的係數收縮。"""
    if settings.station_factor == "none":
        return np.ones((N_STATIONS, N_HOURS))
    actual_sum, expected_sum = np.zeros((N_STATIONS, N_HOURS)), np.zeros((N_STATIONS, N_HOURS))
    for day in days:
        actual, baseline = training_counts(day, settings)
        actual_sum += actual
        expected_sum += baseline * actual.sum(axis=0) / baseline.sum(axis=0)

    station_actual, station_expected = (x.sum(axis=1, keepdims=True) for x in (actual_sum, expected_sum))
    whole_day = np.divide(station_actual, station_expected, out=np.ones((N_STATIONS, 1)), where=station_expected > 0)
    if settings.station_factor == "day":
        return np.repeat(whole_day, N_HOURS, axis=1)
    return (actual_sum + STATION_HOUR_SHRINK * whole_day) / (expected_sum + STATION_HOUR_SHRINK)


def fit(train, old_days, settings):
    """train 是有天氣資料的颱風日；old_days 是 2017–2021 的颱風日，只用在車站係數。"""
    level_days = train
    if not settings.use_khanun_level:
        # 只有卡努可以訓練時還是得用它
        level_days = [day for day in train if day.date >= "2024"] or train
    shape, gust_slope = fit_within_day(level_days, settings)
    station = fit_station_factor(train + (old_days if settings.use_old_typhoons else []), settings)
    model = Model(fit_day_level(level_days, settings), shape, gust_slope, station, settings)

    # 總量校正：讓訓練日的預測總人數等於實際總人數
    actual = sum(day.actual.sum() for day in train)
    predicted = sum(predict(day, model, day.closed).sum() for day in train)
    return Model(model.day_level, shape, gust_slope, station * actual / predicted, settings)


# ---------- 預測 ----------

def network_ratio(day, model):
    """每個時段全網剩幾成。一天之內的分配先調整成不改變整天的總數。"""
    level = model.day_level
    features = np.clip(day_features(day, model.settings), *level.feature_range)
    whole_day = np.exp(level.intercept + features @ level.coef)
    within_day = np.exp(model.shape + model.gust_slope * relative_gust(day, model.settings))
    within_day /= np.average(within_day, weights=day.baseline.sum(axis=0))
    return np.clip(whole_day * within_day, *NETWORK_RATIO_RANGE)


def predict(day, model, closed=None):
    """closed 是停駛的格子；沒有給就用預報陣風判斷。"""
    if closed is None:
        closed = forecast_closure(day, model.settings)
    return day.baseline * network_ratio(day, model) * model.station * closure_adjustment(day, closed, model.settings)

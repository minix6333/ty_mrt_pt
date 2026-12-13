"""當天修正。颱風當天每小時用「到目前為止的全網人數」和「已經知道的停駛」更新後面時段的預測。

到了 u 時，已經知道 u−1 時以前的人數，做兩件事：

1. 停駛：之前的時段用實際停駛，之後的時段照 known_closure 判斷，重新算一次整天的預測。
2. 全網水準：比較到目前為止的實際和預測，估出預測偏了多少，再乘到後面的時段。各站之間的比例不變。

第 2 步有兩種做法。訓練的颱風有 2 場以上時用卡爾曼濾波；不到 2 場時它的參數估不出來，改用最近兩小時的比例。
"""
from dataclasses import dataclass

import numpy as np

from config import HOURS
from model import fit, forecast_closure, predict

KALMAN_UPDATE_HOURS = range(7, 24)      # 幾點做修正
RATIO_UPDATE_HOURS = range(9, 24)
RATIO_DECAY = 0.9                       # 比例修正每往後一小時保留幾成
RATIO_PSEUDO_COUNT = 100
KALMAN_PSEUDO_COUNT = 50
# 卡爾曼參數的候選值
PHI_GRID = (0.7, 0.8, 0.85, 0.9, 0.95, 1.0)
Q_OVER_R_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
R_GRID = (0.003, 0.01, 0.03, 0.1)
UNKNOWN_TAU2 = np.log(2) ** 2           # 只有一場訓練颱風時的 tau2：假設前一天的預測常常差到兩倍


# ---------- 停駛 ----------

def known_closure(day, hour, settings):
    """hour 時對整天停駛的判斷。之前的時段用實際停駛；之後的時段：
    上一個小時有站停駛，就當作這些站停到收班；預報說會停的時段已經過了卻沒停，就當作不會停；其他照預報。"""
    forecast = forecast_closure(day, settings)
    past = HOURS < hour
    closed = np.where(past, day.closed, forecast)
    closed_now = day.closed[:, HOURS == hour - 1]
    false_alarm = forecast.any(axis=0) & ~day.closed.any(axis=0) & past
    if closed_now.any():
        closed[:, ~past] = closed_now
    elif false_alarm.any():
        closed[:, ~past] = False
    return closed


# ---------- 卡爾曼濾波 ----------

@dataclass(frozen=True)
class Kalman:
    """每小時的誤差 e = 慢慢變的偏差 mu + 雜訊；mu(h) = phi × mu(h−1) + 變動。"""
    phi: float                          # 偏差每小時保留幾成
    q: float                            # 偏差每小時變動的變異數
    r: float                            # 雜訊的變異數（人多的小時比較小）
    tau2: float                         # 第一個小時偏差的變異數

    def filter(self, error, weight):
        """依序看過每個小時的誤差，回傳 (現在的偏差, log likelihood)。"""
        mean, variance, log_likelihood = 0.0, self.tau2, 0.0
        for k, (e, w) in enumerate(zip(error, weight)):
            if k > 0:
                mean, variance = self.phi * mean, self.phi ** 2 * variance + self.q
            if w == 0:
                continue
            total = variance + self.r / w
            log_likelihood -= 0.5 * (np.log(2 * np.pi * total) + (e - mean) ** 2 / total)
            gain = variance / total
            mean, variance = mean + gain * (e - mean), (1 - gain) * variance
        return mean, log_likelihood


def network_error(actual, predicted):
    """每小時全網的誤差 log(實際 ÷ 預測)，和權重（預測人數 ÷ 平均）。"""
    error = np.log((actual + KALMAN_PSEUDO_COUNT) / (predicted + KALMAN_PSEUDO_COUNT))
    return error, predicted / predicted[predicted > 0].mean()


def whole_day_error(error, weight):
    """一天的誤差配一條加權直線，取中間那個小時的值，代表整天偏了多少。"""
    hours = np.arange(len(error)) - (len(error) - 1) / 2
    X = np.column_stack([np.ones(len(error)), hours]) * np.sqrt(weight)[:, None]
    return np.linalg.lstsq(X, error * np.sqrt(weight), rcond=None)[0][0]


def fit_kalman(train, old_days, settings):
    """訓練的颱風之間互相預測（留一場），從誤差估卡爾曼的參數。停駛用實際值，到 23 時為止。"""
    typhoons = list(dict.fromkeys(day.typhoon for day in train))
    observed = HOURS <= 23
    series = []
    for name in typhoons:
        others = [day for day in train if day.typhoon != name] or train
        model = fit(others, old_days, settings)
        for day in train:
            if day.typhoon == name:
                predicted = predict(day, model, day.closed).sum(axis=0)
                series.append(network_error(day.actual.sum(axis=0)[observed], predicted[observed]))
    tau2 = UNKNOWN_TAU2 if len(typhoons) < 2 else max(np.mean([whole_day_error(*s) ** 2 for s in series]), 1e-3)
    candidates = [Kalman(phi, ratio * r, r, tau2) for phi in PHI_GRID for ratio in Q_OVER_R_GRID for r in R_GRID]
    return max(candidates, key=lambda kalman: sum(kalman.filter(*s)[1] for s in series))


# ---------- 修正 ----------

def ratio_correction(actual, predicted, hour):
    """最近兩小時 實際 ÷ 預測，往後每小時往 1 靠近。"""
    recent = (HOURS >= hour - 2) & (HOURS < hour)
    ratio = (actual[recent].sum() + RATIO_PSEUDO_COUNT) / (predicted[recent].sum() + RATIO_PSEUDO_COUNT)
    return ratio ** (RATIO_DECAY ** (HOURS - hour + 1.0))


def kalman_correction(actual, predicted, hour, kalman):
    """用到目前為止的誤差濾出偏差，往後每小時乘 phi。"""
    past = HOURS < hour
    bias, _ = kalman.filter(*network_error(actual[past], predicted[past]))
    return np.exp(bias * kalman.phi ** (HOURS - hour + 1.0))


def predict_intraday(test, train, old_days, model):
    """每小時修正一次，每個時段用它之前最近一次修正的結果。回傳 {日期: 預測}。"""
    settings = model.settings
    few_typhoons = len({day.typhoon for day in train}) < 2
    use_ratio = settings.update == "ratio" or (settings.update == "auto" and few_typhoons)
    kalman = None if use_ratio else fit_kalman(train, old_days, settings)

    results = {}
    for day in test:
        actual = day.actual.sum(axis=0)
        result = predict(day, model)
        for hour in RATIO_UPDATE_HOURS if use_ratio else KALMAN_UPDATE_HOURS:
            updated = predict(day, model, known_closure(day, hour, settings) if settings.known_closure else None)
            predicted = updated.sum(axis=0)
            correction = (ratio_correction(actual, predicted, hour) if use_ratio
                          else kalman_correction(actual, predicted, hour, kalman))
            result = np.where(HOURS >= hour, updated * correction, result)
        results[day.date] = result
    return results

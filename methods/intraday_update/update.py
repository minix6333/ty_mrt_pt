"""當天修正：每次修正時，用已知的停駛重算整天的預測，再用最近兩小時的全網人數修正全網水準。

到了 u 時（已經有 u−1 時以前的人數）：

1. 停駛。u 時以前用實際的停駛。u 時以後：u−1 時有站停駛，這些站停到收班；u−1 時沒有停駛、
   但預報判斷的停駛時段已經過去，後面都不停；其他情況照預報陣風判斷。用這個停駛重算整天的預測 p。
2. 全網水準。

       r = (最近兩小時的全網人數 + 100) ÷ (同兩小時 p 的全網人數 + 100)
       h 時（h ≥ u）的預測 = p × r^(0.9^(h−u+1))

   越遠的小時修正越小，慢慢回到 p。各站之間的比例不變。

全網人數用 dashboard.py 從城市儀表板估；回測也可以用每月公布的 OD（od_network）。
"""
import numpy as np

from data import ACTUAL, CELL_HOUR, HOURS, N_HOURS, VALID
from model import closed_actual, closed_from_gust, predict

DECAY = 0.9
PSEUDO_COUNT = 100


def known_closure(d, u):
    """u 時對整天停駛的判斷，排成 時段 × 車站。"""
    actual = closed_actual(d)
    forecast = closed_from_gust(d)
    past = HOURS < u
    now = actual[u - 1 - HOURS[0]]
    closed = forecast.copy()
    closed[past] = actual[past]
    if now.any():
        closed[~past] = now
    elif (forecast[past].any(axis=1) & ~actual[past].any(axis=1)).any():
        closed[~past] = False
    return closed


def od_network(d):
    """每月公布的 OD 算的每小時全網人數，20 個時段。"""
    return np.bincount(CELL_HOUR - 6, np.where(VALID[d], ACTUAL[d], 0), N_HOURS)


def make_updater(params, network):
    """回傳 update(d, u)：u 時修正後的整天預測（u 時以後的格子才有意義）。
    params：{日期: 前一天預測的參數}；network：{日期: 20 個時段的全網人數}，最近兩小時不完整（NaN）時只重算停駛。"""
    repredicted = {}

    def update(d, u):
        if (d, u) not in repredicted:
            repredicted[(d, u)] = predict(d, params[d], known_closure(d, u))
        pred = repredicted[(d, u)]
        hours = [h for h in (u - 2, u - 1) if 6 <= h <= 23]
        observed = sum(network[d][h - 6] for h in hours)
        if not hours or not np.isfinite(observed):
            return pred
        predicted = np.bincount(CELL_HOUR - 6, np.where(VALID[d], pred, 0), N_HOURS)
        r = (observed + PSEUDO_COUNT) / (sum(predicted[h - 6] for h in hours) + PSEUDO_COUNT)
        return pred * r ** (DECAY ** (CELL_HOUR - u + 1))
    return update

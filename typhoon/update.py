"""當天修正：每次修正時，用已知的停駛重算整天的預測，再用到目前為止的全網人數修正全網水準。

到了 u 時（已經有 u−1 時以前的人數）：

1. 停駛。u 時以前用實際的停駛。u 時以後：u−1 時有站停駛，這些站停到收班；u−1 時沒有停駛、
   但預報判斷的停駛時段已經過去，後面都不停；其他情況照預報陣風判斷。用這個停駛重算整天的預測 p。
2. 全網水準，兩種做法（method）：

   "ratio"（原本的做法）
       r = (最近兩小時的全網人數 + 100) ÷ (同兩小時 p 的全網人數 + 100)
       h 時（h ≥ u）的預測 = p × r^(0.9^(h−u+1))

   "kalman"（卡爾曼濾波）
       每小時的誤差 e_h = log((實際全網人數 + 50) ÷ (p 的全網人數 + 50))，看成
       「會慢慢變的偏差 μ_h」加上「每小時的雜訊」：
           μ_h = φ × μ_{h−1} + 變動（變異數 q）；e_h = μ_h + 雜訊（變異數 r ÷ w_h，w_h 是這個小時的預測人數 ÷ 平均）
       第一個小時 μ 的不確定度是 τ²。用 6 時到 u−1 時的 e 濾出現在的偏差 μ̂，
       h 時（h ≥ u）的預測 = p × exp(φ^(h−u+1) × μ̂)
       φ、q、r、τ² 只用訓練的颱風日估（fit_kalman）。

各站之間的比例不變。全網人數用 dashboard.py 從城市儀表板估；回測也可以用每月公布的 OD（od_network）。
"""
from typing import NamedTuple

import numpy as np

import model as M
from data import ACTUAL, EVENT, HOURS, N_HOURS, VALID
from model import HOUR_INDEX

RATIO_DECAY = 0.9
RATIO_PSEUDO_COUNT = 100
KALMAN_PSEUDO_COUNT = 50
LAST_OBSERVED_HOUR = 23          # 儀表板 0、1 時的格子在隔天的檔裡，不用
FALLBACK_TAU2 = np.log(2) ** 2   # 訓練的颱風不到 2 場時：前一天的預測差兩倍當成一個標準差
PHI_GRID = (0.7, 0.8, 0.85, 0.9, 0.95, 1.0)
Q_OVER_R_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)
R_GRID = (0.003, 0.01, 0.03, 0.1)


class Kalman(NamedTuple):
    phi: float
    q: float
    r: float
    tau2: float


def known_closure(d, u, spec, source):
    """u 時對整天停駛的判斷，排成 時段 × 車站。"""
    actual = M.closed_actual(d)
    forecast = M.closed_from_gust(d, spec, source)
    past = HOURS < u
    now = actual[u - 1 - HOURS[0]]
    closed = forecast.copy()
    closed[past] = actual[past]
    if now.any():
        closed[~past] = now
    elif (forecast[past].any(axis=1) & ~actual[past].any(axis=1)).any():
        closed[~past] = False
    return closed


def network_total(d, cells):
    """每個時段的全網合計，20 個時段。"""
    return np.bincount(HOUR_INDEX, np.where(VALID[d], cells, 0), N_HOURS)


def od_network(d):
    """每月公布的 OD 算的每小時全網人數，20 個時段。"""
    return network_total(d, ACTUAL[d])


# ---------- 卡爾曼濾波 ----------

def log_errors(observed, predicted):
    """回傳 (每小時的誤差 e, 權重 w)。predicted 是 0 的小時（全線停駛）權重是 0。"""
    e = np.log((observed + KALMAN_PSEUDO_COUNT) / (predicted + KALMAN_PSEUDO_COUNT))
    w = predicted / predicted[predicted > 0].mean()
    return e, w


def kalman_filter(e, w, k):
    """依序看過每個小時的誤差，回傳 (最後的偏差估計, log 概似)。權重 0 或 NaN 的小時跳過（只往前推）。"""
    mean, variance, loglik = 0.0, k.tau2, 0.0
    for i in range(len(e)):
        if i > 0:
            mean, variance = k.phi * mean, k.phi ** 2 * variance + k.q
        if not (w[i] > 0 and np.isfinite(e[i])):
            continue
        s = variance + k.r / w[i]
        loglik += -0.5 * (np.log(2 * np.pi * s) + (e[i] - mean) ** 2 / s)
        gain = variance / s
        mean, variance = mean + gain * (e[i] - mean), (1 - gain) * variance
    return mean, loglik


def day_level_miss(e, w):
    """一天的誤差序列配一條加權直線，取平均小時的值（整天偏了多少）。"""
    keep = (w > 0) & np.isfinite(e)
    hours = np.arange(len(e))[keep].astype(float)
    X = np.column_stack([np.ones(keep.sum()), hours - hours.mean()])
    root = np.sqrt(w[keep])
    return np.linalg.lstsq(X * root[:, None], e[keep] * root, rcond=None)[0][0]


def fit_kalman(train, spec):
    """φ、q、r、τ² 只用訓練的颱風日估：先在訓練的颱風之間做留一場，得到前一天預測「沒看過答案」時每小時的誤差
    （停駛用實際值）；τ² 是整天偏差的平方平均，φ、q、r 在格點上挑概似最大的。"""
    events = list(dict.fromkeys(EVENT[d] for d in train))
    series = []
    for event in events:
        inside = [d for d in train if EVENT[d] == event]
        outside = [d for d in train if EVENT[d] != event]
        params = M.fit(outside if outside else train, spec)
        for d in inside:
            pred = M.predict(d, params, spec, M.closed_actual(d), spec.source)
            series.append(log_errors(od_network(d)[:LAST_OBSERVED_HOUR - 5], network_total(d, pred)[:LAST_OBSERVED_HOUR - 5]))
    tau2 = FALLBACK_TAU2 if len(events) < 2 else max(np.mean([day_level_miss(e, w) ** 2 for e, w in series]), 1e-3)
    best, best_loglik = None, -np.inf
    for phi in PHI_GRID:
        for q_over_r in Q_OVER_R_GRID:
            for r in R_GRID:
                k = Kalman(phi, q_over_r * r, r, tau2)
                loglik = sum(kalman_filter(e, w, k)[1] for e, w in series)
                if loglik > best_loglik:
                    best, best_loglik = k, loglik
    return best


# ---------- 修正 ----------

def make_updater(params, spec, network, method="kalman", kalman=None):
    """回傳 update(d, u)：u 時修正後的整天預測（u 時以後的格子才有意義）。
    params：{日期: 前一天預測的參數}；network：{日期: 20 個時段的全網人數}；kalman：{日期: Kalman 參數}。"""
    repredicted = {}

    def update(d, u):
        source = M.source_of(d, spec, test=True)
        if (d, u) not in repredicted:
            repredicted[(d, u)] = M.predict(d, params[d], spec, known_closure(d, u, spec, source), source)
        pred = repredicted[(d, u)]
        predicted = network_total(d, pred)
        last = min(u - 1, LAST_OBSERVED_HOUR)
        steps = M.CELL_HOUR - last           # 離最後一個有資料的小時幾小時
        if method == "ratio":
            hours = [h for h in (last - 1, last) if h >= 6]
            observed = sum(network[d][h - 6] for h in hours)
            if not hours or not np.isfinite(observed):
                return pred
            r = (observed + RATIO_PSEUDO_COUNT) / (sum(predicted[h - 6] for h in hours) + RATIO_PSEUDO_COUNT)
            return pred * r ** (RATIO_DECAY ** steps)
        seen = slice(0, last - 5)
        e, w = log_errors(network[d][seen], predicted[seen])
        k = kalman[d]
        mean, _ = kalman_filter(e, w, k)
        return pred * np.exp(k.phi ** steps * mean)
    return update


def apply_updates(d, base, update, hours):
    """在 hours 各修正一次，每個時段用最近一次修正的結果。"""
    q = base.copy()
    for u in hours:
        q = np.where(M.CELL_HOUR >= u, update(d, u), q)
    return q

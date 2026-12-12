"""實驗共用：跑一個 Spec 的兩種回測，整理成一列數字。"""
import pandas as pd

import model as M
import update as U
from config import CLOSURE_DAYS, DAYS_2024, DAYS_2026, FULL_SERVICE_DAYS, TYPHOON_DATES
from data import ACTUAL, VALID

TRAIN_DAYS = {"loto": lambda d: M.other_typhoons(d, TYPHOON_DATES), "to2026": lambda d: DAYS_2024}


def run(spec):
    """回傳 {"loto": {日期: 預測}, "to2026": {日期: 預測}, 以及兩組參數}。"""
    M.prepare(spec)
    loto_params = M.leave_one_typhoon_out(spec)
    to2026_params = M.train_on_2024(spec)
    return {"spec": spec, "loto_params": loto_params, "to2026_params": to2026_params,
            "loto": M.day_ahead(loto_params, spec), "to2026": M.day_ahead(to2026_params, spec)}


def known_closure(result, which):
    """停駛用實際值的預測。"""
    spec = result["spec"]
    M.prepare(spec)
    out = {}
    for d, p in result[f"{which}_params"].items():
        out[d] = M.predict(d, p, spec, M.closed_actual(d), M.source_of(d, spec, test=True))
    return out


def kalman_params(result, which):
    """每個考題日的卡爾曼參數，只用它的訓練日估。"""
    spec = result["spec"]
    M.prepare(spec)
    fitted = {}
    out = {}
    for d in result[which]:
        train = tuple(TRAIN_DAYS[which](d))
        if train not in fitted:
            fitted[train] = U.fit_kalman(list(train), spec)
        out[d] = fitted[train]
    return out


def updater(result, which, network, method="kalman"):
    """回傳 update(d, u)。network：{日期: 20 個時段的全網人數}。"""
    spec = result["spec"]
    M.prepare(spec)
    kalman = kalman_params(result, which) if method == "kalman" else None
    return U.make_updater(result[f"{which}_params"], spec, network, method, kalman)


def intraday(result, which, update, hours, days=None):
    """在 hours 各修正一次後的整天預測，{日期: 預測}。"""
    M.prepare(result["spec"])
    return {d: U.apply_updates(d, result[which][d], update, hours) for d in (days or result[which])}


def summary(result, detail=False):
    """一列：兩種回測的 WAPE；detail 時加上停駛已知、全網水準已知的數字。"""
    loto, to2026 = result["loto"], result["to2026"]
    M.prepare(result["spec"])
    row = {"留一 9 天": M.wape(TYPHOON_DATES, loto), "留一 停駛 4 天": M.wape(CLOSURE_DAYS, loto),
           "留一 有車 5 天": M.wape(FULL_SERVICE_DAYS, loto), "2024→2026": M.wape(DAYS_2026, to2026)}
    if detail:
        closure = known_closure(result, "loto")
        level = {d: M.with_known_level(d, p) for d, p in closure.items()}
        row["留一 停駛已知"] = M.wape(TYPHOON_DATES, closure)
        row["留一 停駛、水準已知"] = M.wape(TYPHOON_DATES, level)
        level_2026 = {d: M.with_known_level(d, p) for d, p in known_closure(result, "to2026").items()}
        row["2024→2026 停駛、水準已知"] = M.wape(DAYS_2026, level_2026)
    return row


def per_day(result, which="loto"):
    """每一天的 WAPE 和 預測 ÷ 實際。"""
    pred = result[which]
    return pd.DataFrame({
        "WAPE": {d: M.wape([d], pred) for d in pred},
        "預測÷實際": {d: pred[d][VALID[d]].sum() / ACTUAL[d][VALID[d]].sum() for d in pred}})


def compare(specs, detail=False):
    """specs：{名稱: Spec}。回傳 (彙總表, {名稱: 結果})。"""
    results = {name: run(spec) for name, spec in specs.items()}
    table = pd.DataFrame({name: summary(r, detail) for name, r in results.items()}).T
    return table, results


def days_better(results, name, reference, which="loto"):
    """name 比 reference 好的天數 / 總天數。"""
    a, b = per_day(results[name], which).WAPE, per_day(results[reference], which).WAPE
    return f"{int((a < b - 1e-9).sum())}/{len(a)}"


def show(table, digits=1):
    pd.set_option("display.width", 250)
    pd.set_option("display.unicode.east_asian_width", True)
    return (table * 100).round(digits).to_string()

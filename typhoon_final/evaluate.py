"""四種驗證和評分。"""
import numpy as np

from config import KHANUN, OLD_TYPHOONS, TYPHOONS
from data import IS_METRO, load_days
from intraday import predict_intraday
from model import Settings, fit, predict

FINAL = Settings()


def folds():
    """{驗證名稱: [(訓練日, 考題日), ...]}"""
    all_days = {**KHANUN, **TYPHOONS}
    between = lambda first, last: [d for d in all_days if first <= d[:4] <= last]
    leave_one_out = [([d for d in all_days if all_days[d] != name], [d for d in TYPHOONS if TYPHOONS[d] == name])
                     for name in dict.fromkeys(TYPHOONS.values())]
    return {"留一場": leave_one_out,
            "2023 → 2024": [(between("2023", "2023"), between("2024", "2024"))],
            "2025 以前 → 2026": [(between("2023", "2025"), between("2026", "2026"))],
            "2024 → 2026": [(between("2024", "2024"), between("2026", "2026"))]}


def run(settings=FINAL):
    """回傳 {驗證名稱: (前一天預測, 當天修正)}，兩者都是 {日期: 車站 × 時段}。"""
    days = load_days(settings.n_sundays)
    old_days = [days[d] for d in OLD_TYPHOONS]
    results = {}
    for name, splits in folds().items():
        day_ahead, intraday = {}, {}
        for train_dates, test_dates in splits:
            train, test = [days[d] for d in train_dates], [days[d] for d in test_dates]
            model = fit(train, old_days, settings)
            day_ahead.update({day.date: predict(day, model) for day in test})
            intraday.update(predict_intraday(test, train, old_days, model))
        results[name] = (day_ahead, intraday)
    return results


def wape(predictions, settings=FINAL, metro_only=False):
    """逐站逐時的 WAPE（%）：錯的人數合計 ÷ 實際人數合計。metro_only 時只算北捷 108 站。"""
    days = load_days(settings.n_sundays)
    stations = IS_METRO if metro_only else slice(None)
    error = sum(np.abs(days[d].actual - p)[stations].sum() for d, p in predictions.items())
    return 100 * error / sum(days[d].actual[stations].sum() for d in predictions)

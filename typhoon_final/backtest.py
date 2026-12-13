"""分數：四種驗證的總表、和簡單做法的比較、留一場每一天的結果。

輸出 results/summary.csv、results/simple_methods.csv、results/per_day.csv
用法：python typhoon_final/backtest.py
"""
import pandas as pd

from config import RESULTS_DIR, TYPHOONS
from data import load_days
from evaluate import FINAL, run, wape
from model import Settings

# 對照用的簡單做法：平常週日的人數 × 其他颱風日平均剩幾成，不看天氣、不分車站和時段，也不管停駛
AVERAGE_RATIO = Settings(use_rain=False, use_gust=False, use_shape=False, use_relative_gust=False,
                         station_factor="none", predict_closure=False)


def summary_table(results):
    rows = {}
    for name, (day_ahead, intraday) in results.items():
        rows[name] = {"120 站 前一天預測": wape(day_ahead), "120 站 當天修正": wape(intraday),
                      "108 站 前一天預測": wape(day_ahead, metro_only=True), "108 站 當天修正": wape(intraday, metro_only=True)}
    return pd.DataFrame(rows).T.rename_axis("驗證")


def simple_methods_table(results):
    sundays = {date: day.baseline for date, day in load_days(FINAL.n_sundays).items()}
    average_ratio = run(AVERAGE_RATIO)
    rows = {"直接用平常週日的人數": {}, "平常週日 × 其他颱風日平均剩幾成": {}, "前一天預測": {}, "當天修正": {}}
    for name, (day_ahead, intraday) in results.items():
        rows["直接用平常週日的人數"][name] = wape({date: sundays[date] for date in day_ahead})
        rows["平常週日 × 其他颱風日平均剩幾成"][name] = wape(average_ratio[name][0])
        rows["前一天預測"][name] = wape(day_ahead)
        rows["當天修正"][name] = wape(intraday)
    return pd.DataFrame(rows).T.rename_axis("做法")


def per_day_table(day_ahead, intraday):
    days = load_days(FINAL.n_sundays)
    rows = {}
    for date, name in TYPHOONS.items():
        actual = days[date].actual.sum()
        rows[date] = {"颱風": name, "剩平常週日幾成": actual / days[date].baseline.sum(), "有站停駛": days[date].closed.any(),
                      "前一天預測 WAPE": wape({date: day_ahead[date]}), "前一天 預測÷實際": day_ahead[date].sum() / actual,
                      "當天修正 WAPE": wape({date: intraday[date]}), "當天 預測÷實際": intraday[date].sum() / actual}
    return pd.DataFrame(rows).T.rename_axis("日期")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    results = run(FINAL)
    tables = {"summary": summary_table(results), "simple_methods": simple_methods_table(results),
              "per_day": per_day_table(*results["留一場"])}
    for name, table in tables.items():
        table.to_csv(RESULTS_DIR / f"{name}.csv", encoding="utf-8-sig")
        print(f"\n{name}\n{table.to_string(float_format=lambda v: f'{v:.2f}')}")


if __name__ == "__main__":
    main()

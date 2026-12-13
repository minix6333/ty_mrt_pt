"""消融實驗：一次只改一個設定，看誤差怎麼變。

輸出 results/ablation.csv
用法：python typhoon_final/ablation.py
"""
from dataclasses import replace

import pandas as pd

from config import RESULTS_DIR, TYPHOONS
from evaluate import FINAL, run, wape

# (分類, 改了什麼, 換掉的設定)
ABLATIONS = [
    ("平常週日基準", "8 個週日改成 4 個", dict(n_sundays=4)),
    ("整天剩幾成", "不用全天雨量", dict(use_rain=False)),
    ("整天剩幾成", "不用整天最大陣風", dict(use_gust=False)),
    ("整天剩幾成", "改成標準化迴歸、拉回訓練範圍", dict(level_fit="standardized")),
    ("整天剩幾成", "不用卡努", dict(use_khanun_level=False)),
    ("一天之內的分配", "不用時段形狀", dict(use_shape=False)),
    ("一天之內的分配", "不用相對陣風", dict(use_relative_gust=False)),
    ("一天之內的分配", "相對陣風改用 GFS、ICON 平均", dict(mean_relative_gust=True)),
    ("車站係數", "不用車站係數", dict(station_factor="none")),
    ("車站係數", "一站一個，不分小時", dict(station_factor="day")),
    ("車站係數", "不用 2017–2021 的颱風", dict(use_old_typhoons=False)),
    ("停駛", "不用預報判斷停駛", dict(predict_closure=False)),
    ("停駛", "環狀線跟著北捷停", dict(circular_closes=True)),
    ("停駛", "不用 OD 調整", dict(use_od=False)),
    ("停駛", "估參數時排除停駛的格子", dict(exclude_closed=True)),
    ("當天修正", "全部用比例修正", dict(update="ratio")),
    ("當天修正", "全部用卡爾曼濾波", dict(update="kalman")),
    ("當天修正", "不用已知的停駛重算", dict(known_closure=False)),
    ("預報時間", "整天用 previous_day2", dict(timing="day2")),
    ("預報時間", "整天用 previous_day1（會用到未來的預報）", dict(timing="day1")),
]


def score_row(results, settings):
    row = {}
    for k, stage in enumerate(("前一天", "當天")):
        for name, predictions in results.items():
            row[f"{stage} {name}"] = wape(predictions[k], settings)
    return row


def days_worse(results, settings, reference, stage):
    """留一場的 9 天裡，比採用的設定差 0.05 個百分點以上的天數。"""
    new, old = results["留一場"][stage], reference["留一場"][stage]
    return sum(wape({d: new[d]}, settings) > wape({d: old[d]}) + 0.05 for d in TYPHOONS)


def ablation_table():
    reference = run(FINAL)
    rows = {("採用的設定", ""): {**score_row(reference, FINAL), "前一天 變差天數": 0, "當天 變差天數": 0}}
    for group, label, change in ABLATIONS:
        settings = replace(FINAL, **change)
        results = run(settings)
        rows[(group, label)] = {**score_row(results, settings),
                                "前一天 變差天數": days_worse(results, settings, reference, 0),
                                "當天 變差天數": days_worse(results, settings, reference, 1)}
    return pd.DataFrame(rows).T.rename_axis(["分類", "改動"])


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.unicode.east_asian_width", True)
    table = ablation_table()
    table.to_csv(RESULTS_DIR / "ablation.csv", encoding="utf-8-sig")
    print(table.round(2).to_string())


if __name__ == "__main__":
    main()

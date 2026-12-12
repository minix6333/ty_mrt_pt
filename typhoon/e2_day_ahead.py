"""實驗 2：前一天預測，兩邊的做法各貢獻多少。

- e2_build_up.csv      從原本的做法一項一項加到整合版
- e2_drop_one.csv      從整合版一次拿掉一項
- e2_not_adopted.csv   試了沒採用的做法
- e2_sources.csv       預報的時間來源：原本的做法、typhoon_patch 的組合、整合版各自在哪種預報下是多少
- e2_rain_models.csv   全天雨量用哪些天氣模式
- e2_sensitivity.csv   收縮強度等設定改大改小

用法：.venv/bin/python -I typhoon/e2_day_ahead.py
"""
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab
from config import RESULTS_DIR
from model import ALL_MODELS, GFS_ICON, ICON, INTEGRATED, ORIGINAL, PATCH_LIKE

SOURCES = {"previous_day2": ("pd2", None), "一定拿得到（safe）": ("safe", "run_safe"),
           "14 時的 run 也趕上（late）": ("late", "run_late"), "previous_day1": ("pd1", None)}


def build_up():
    steps = {"原本的做法": ORIGINAL}
    spec = replace(ORIGINAL, source="safe", test_source="run_safe", gust_models=GFS_ICON, closure_models=GFS_ICON)
    steps["預報換成 20 時拿得到的最新一次，陣風用 GFS＋ICON 平均"] = spec
    spec = replace(spec, day_features=("rain_day",), hour_features=())
    steps["全網水準改成：整天剩幾成（4 模式全天雨量）"] = spec
    spec = replace(spec, day_features=("rain_day", "gust_day"))
    steps["＋整天最大陣風"] = spec
    spec = replace(spec, hour_shape=2.0)
    steps["＋時段形狀"] = spec
    spec = replace(spec, hour_features=("gust_tilt",))
    steps["＋相對陣風"] = spec
    spec = replace(spec, station_hours=200.0)
    steps["＋各站係數一站每小時一個"] = spec
    spec = replace(spec, od_share=False)
    steps["拿掉 OD 的停駛調整（＝整合版）"] = spec
    assert spec == INTEGRATED
    return with_days_better(steps, "原本的做法", detail=True)


def drop_one():
    specs = {
        "整合版": INTEGRATED,
        "全天雨量拿掉": replace(INTEGRATED, day_features=("gust_day",)),
        "整天最大陣風拿掉": replace(INTEGRATED, day_features=("rain_day",)),
        "相對陣風拿掉": replace(INTEGRATED, hour_features=()),
        "時段形狀拿掉": replace(INTEGRATED, hour_shape=None),
        "各站係數改回一站一個": replace(INTEGRATED, station_hours=None),
        "各站係數不加舊颱風": replace(INTEGRATED, use_old=False),
        "加回 OD 的停駛調整": replace(INTEGRATED, od_share=True),
        "整天特徵可以外插": replace(INTEGRATED, clamp=False),
        "（對照）原本的做法": ORIGINAL,
        "（對照）原本的做法，不用 OD": replace(ORIGINAL, od_share=False),
    }
    return with_days_better(specs, "整合版", detail=True)


def not_adopted():
    specs = {
        "整合版": INTEGRATED,
        "基準改成 8 個週日": replace(INTEGRATED, n_sundays=8),
        "一天之內的分配加上相對雨量": replace(INTEGRATED, hour_features=("gust_tilt", "rain_tilt")),
        "一天之內的分配加上逐時陣風曲線": replace(INTEGRATED, hour_features=("gust_tilt", "gust6")),
    }
    return with_days_better(specs, "整合版", detail=True)


def with_days_better(specs, reference, detail=False):
    table, results = lab.compare(specs, detail)
    table["留一場：比「" + reference + "」好的天數"] = [lab.days_better(results, name, reference) for name in specs]
    return table


def sources():
    rows = {}
    unprotected = replace(INTEGRATED, day_ridge=0.0, clamp=False)
    for label, base in (("原本的做法（ICON 陣風曲線）", ORIGINAL), ("typhoon_patch 的組合", PATCH_LIKE), ("整合版", INTEGRATED),
                        ("整合版，整天特徵不收縮、可以外插", unprotected)):
        for name, (source, test_source) in SOURCES.items():
            table, _ = lab.compare({"x": replace(base, source=source, test_source=test_source)})
            rows[(label, name)] = table.loc["x", ["留一 9 天", "2024→2026"]]
    return pd.DataFrame(rows).T


def rain_models():
    choices = {"4 模式平均": ALL_MODELS, "GFS＋ICON": GFS_ICON, "只用 ECMWF": ("ecmwf_ifs025",),
               "只用 GFS": ("gfs_seamless",), "只用 JMA": ("jma_seamless",), "只用 ICON": ICON}
    rows = {}
    for name, models in choices.items():
        for label, (source, test_source) in SOURCES.items():
            spec = replace(INTEGRATED, rain_models=models, source=source, test_source=test_source)
            table, _ = lab.compare({"x": spec})
            rows[(name, label)] = table.loc["x", ["留一 9 天", "2024→2026"]]
    return pd.DataFrame(rows).T


def sensitivity():
    specs = {"整合版": INTEGRATED}
    for value in (0.0, 0.3, 3.0, 10.0):
        specs[f"整天特徵的收縮 {value}（整合版 1）"] = replace(INTEGRATED, day_ridge=value)
    for value in (0.5, 5.0):
        specs[f"時段形狀的收縮 {value}（整合版 2）"] = replace(INTEGRATED, hour_shape=value)
    for value in (50.0, 800.0, 5000.0):
        specs[f"各站每小時係數的收縮 {value:.0f}（整合版 200）"] = replace(INTEGRATED, station_hours=value)
    for name, models in (("只用 ICON", ICON), ("只用 GFS", ("gfs_seamless",))):
        specs[f"陣風特徵{name}"] = replace(INTEGRATED, gust_models=models)
        specs[f"停駛判斷{name}"] = replace(INTEGRATED, closure_models=models)
    specs["停駛判斷：任一模式 ≥ 88"] = replace(INTEGRATED, closure_how="any")
    return with_days_better(specs, "整合版")


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    for title, name, fn in (("一項一項加上去", "e2_build_up", build_up), ("從整合版一次拿掉一項", "e2_drop_one", drop_one),
                            ("試了沒採用", "e2_not_adopted", not_adopted), ("預報的時間來源", "e2_sources", sources), ("全天雨量用哪些模式（整合版）", "e2_rain_models", rain_models),
                            ("設定改大改小（整合版）", "e2_sensitivity", sensitivity)):
        table = fn()
        table.to_csv(RESULTS_DIR / f"{name}.csv", encoding="utf-8-sig")
        text = table.select_dtypes("number") * 100
        print(f"\n## {title}（逐站逐時 WAPE，%）")
        pd.set_option("display.width", 300)
        pd.set_option("display.unicode.east_asian_width", True)
        print(pd.concat([text.round(1), table.select_dtypes(exclude="number")], axis=1).to_string())


if __name__ == "__main__":
    main()

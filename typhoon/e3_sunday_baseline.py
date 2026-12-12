"""實驗 3：平常週日基準用幾個週日。不用颱風日，在平常的週日上比。

把每個平常週日當成要預測的日子，用它前面 k 個平常週日同一格的中位數預測，算逐站逐時的 WAPE。
一站整天沒有人進站的日子（通車前、長期封站）不當考題，也不當基準，和 data.sunday_baseline 一樣。

輸出 results/e3_sunday_baseline.csv
用法：.venv/bin/python -I typhoon/e3_sunday_baseline.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR
from data import CALENDAR, REFERENCE as COUNTS, nanmedian, sunday_refs

CHOICES = (4, 6, 8, 12)


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    normal_sundays = [row for row in range(len(CALENDAR)) if CALENDAR.normal.values[row] and CALENDAR.dow.values[row] == 6]
    days = [row for row in normal_sundays if len(sunday_refs(row, max(CHOICES))) == max(CHOICES)]
    error = {k: [] for k in CHOICES}
    total = []
    for row in days:
        complete = np.isfinite(COUNTS[sunday_refs(row, 4)]).all(0) & np.isfinite(COUNTS[row])
        total.append(COUNTS[row][complete].sum())
        for k in CHOICES:
            baseline = nanmedian(COUNTS[sunday_refs(row, k)])
            error[k].append(np.abs(COUNTS[row] - baseline)[complete].sum())
    error = pd.DataFrame(error, index=CALENDAR.index[days])
    total = np.array(total)
    daily = error.div(total, axis=0)
    table = pd.DataFrame({
        "WAPE（全部週日合計）": error.sum() / total.sum(),
        "每個週日 WAPE 的中位數": daily.median(),
        "比 4 個週日準的週日數": [(daily[k] < daily[4]).sum() for k in CHOICES],
    })
    table.index = [f"{k} 個週日" for k in CHOICES]
    table["週日總數"] = len(days)
    table.to_csv(RESULTS_DIR / "e3_sunday_baseline.csv", encoding="utf-8-sig")
    print(f"## 平常週日的基準（{len(days)} 個平常週日，{CALENDAR.index[days[0]].date()}～{CALENDAR.index[days[-1]].date()}）")
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()

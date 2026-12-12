"""把實驗輸出的 CSV 整理成一份分數的 md：scores_120.md（預設的 120 站）或 scores_108.md（TYPHOON_STATIONS=108）。

數字全部從 results/（或 results_108/）的 CSV 讀，產生出來的 md 不要手改；程式改了就重跑實驗，再跑這支。
用法：.venv/bin/python -I typhoon/write_scores.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS_DIR, STATION_COUNT

OUT = Path(__file__).resolve().parent / f"scores_{STATION_COUNT}.md"
SCOPE = {120: "北捷 OD 資料裡的全部 120 站：北捷自己的 108 站、環狀線 11 站、廣慈/奉天宮",
         108: "北捷自己的 108 站，和 `methods/` 的範圍相同（不含環狀線、廣慈/奉天宮）"}
OTHER = {120: 108, 108: 120}
RATIO_WORDS = ("預測÷實際", "φ", "斜率", "實際÷預期")
COUNT_WORDS = ("格子數", "週日數", "週日總數", "預期人數")


def read(name, index=1):
    return pd.read_csv(RESULTS_DIR / f"{name}.csv", index_col=list(range(index)))


def cell(column, value, formats, digits):
    if column in formats:
        return formats[column](value)
    if isinstance(value, str):
        return value
    if pd.isna(value):
        return "—"
    name = str(column)
    if any(word in name for word in RATIO_WORDS):
        return f"{value:.2f}"
    if "R²" in name:
        return f"{value:.3f}"
    if "（萬）" in name:
        return f"{value:.1f}"
    if any(word in name for word in COUNT_WORDS):
        return f"{int(round(value)):,}"
    return f"{value * 100:.{digits}f}%"


def md(frame, formats=None, digits=1, index=True):
    """DataFrame 轉成 md 表格。多層的 index 重複的部分留白；數字照欄名決定格式，預設是百分比。"""
    formats = formats or {}
    names = [name or "" for name in frame.index.names] if index else []
    header = names + [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    previous = None
    for key, row in frame.iterrows():
        key = key if isinstance(key, tuple) else (key,)
        shown = []
        if index:
            for i, level in enumerate(key):
                repeated = previous is not None and i < len(key) - 1 and key[:i + 1] == previous[:i + 1]
                shown.append("" if repeated or pd.isna(level) else str(level))
        previous = key
        lines.append("| " + " | ".join(shown + [cell(c, row[c], formats, digits) for c in frame.columns]) + " |")
    return "\n".join(lines)


def horizon_table():
    long = read("wape_by_horizon", 0)
    order = ["下一小時", "未來 3 小時", "剩下整天"]
    rows = {}
    for (hour, horizon), group in long.groupby(["現在幾時", "看多遠"]):
        rows.setdefault(f"{hour} 時", {})[horizon] = f"{group['不修正'].iloc[0]:.1%} → {group['修正'].iloc[0]:.1%}"
    frame = pd.DataFrame(rows).T[order]
    frame.index.name = "現在幾時"
    return frame


def sections():
    out = []
    add = out.append
    add(f"# 整合版的分數：{STATION_COUNT} 站\n")
    add(f"這份的車站範圍是{SCOPE[STATION_COUNT]}。另一個範圍的分數在 [scores_{OTHER[STATION_COUNT]}.md](scores_{OTHER[STATION_COUNT]}.md)，"
        "做法和每個實驗在比什麼寫在 [README.md](README.md)。\n")
    add(f"> 這份是 `write_scores.py` 從 `{RESULTS_DIR.name}/` 的 CSV 產生的，數字不要手改。\n")
    add("誤差都是逐站逐時的 WAPE（錯的人數合計 ÷ 實際人數合計），時段是早上 6 點到隔天凌晨 1 點，越低越好。兩種驗證：\n")
    add("- 留一場：2024–2026 的 9 個颱風日，每次預測一場颱風時只用其他場估參數。")
    add("- 2024 → 2026：只用 2024 的 5 天估參數，預測 2026 的 4 天。\n")
    add("有停駛的 4 天是 2024-07-24、2024-10-31、2026-07-11、2026-10-23，整天有車的 5 天是其他 5 天。\n")

    add("## 主要結果\n")
    add("整合版用的預報都是前一天晚上 8 點一定拿得到的（safe）；late 是假設 GFS、ICON 前一天下午 2 點那次預報也趕得上。"
        "當天修正用每月公布的 OD 當作每小時的全網人數（9 天都有）。\n")
    add(md(read("wape_summary", 2)) + "\n")

    add("## 每一天\n")
    add("留一場颱風。當天修正是 7 時起每小時；城市儀表板從 2024-09-23 才有資料，所以 2024-07 的兩天是「—」。\n")
    add(md(read("wape_per_day")) + "\n")

    add("## 前一天預測\n")
    add("表裡「停駛已知」是停駛時段用實際值；「停駛、水準已知」再把每小時的全網人數調成實際值，剩下的只是各站之間分錯的部分。"
        "最後一欄是 9 天裡比對照的做法好的天數。\n")
    add("### 一項一項加上去\n")
    add(md(read("e2_build_up")) + "\n")
    add("### 從整合版一次拿掉一項\n")
    add(md(read("e2_drop_one")) + "\n")
    add("### 試了沒採用\n")
    add(md(read("e2_not_adopted")) + "\n")
    add("### 預報的時間來源\n")
    add("同一個做法換預報的時間。`previous_day2` 整天用兩天前的預報；safe 是前一天晚上 8 點一定拿得到的；"
        "late 假設前一天下午 2 點那次也趕得上；`previous_day1` 會用到晚上 8 點還沒公開的預報。\n")
    add(md(read("e2_sources", 2)) + "\n")
    add("### 全天雨量用哪些天氣模式\n")
    add(md(read("e2_rain_models", 2)) + "\n")
    add("### 設定改大改小\n")
    add(md(read("e2_sensitivity")) + "\n")

    add("## 平常週日基準用幾個週日\n")
    add("不用颱風日：把每個平常週日當成要預測的日子，用它前面 k 個平常週日同一格的中位數預測。\n")
    add(md(read("e3_sunday_baseline"), digits=2) + "\n")

    add("## 各站係數\n")
    add("停駛和每小時的全網人數都當成已知，只看各站之間怎麼分。這是當天修正再怎麼準也降不下去的部分。\n")
    add(md(read("e4_station_factor")) + "\n")

    add("## 當天修正\n")
    add("### 修正方法與修正時間\n")
    add(md(read("e5_methods", 3)) + "\n")
    add("### 在某個時間點只修正一次\n")
    add("留一場 9 天，整合版。每格是「不修正 → 修正」，看的是修正之後往後不同距離的時段。\n")
    add(md(horizon_table()) + "\n")
    add("### 全網人數用城市儀表板或每月公布的 OD\n")
    add("整合版＋卡爾曼濾波。儀表板當天就有，每月公布的 OD 要等一個月，回測時兩個都能用。\n")
    add(md(read("e5_dashboard", 2)) + "\n")
    add("### 卡爾曼參數\n")
    add("每個考題只用它的訓練日估。phi 是偏差每小時保留幾成，q、r 是偏差變動和每小時雜訊的大小，tau2 是第一個小時偏差的不確定度。\n")
    decimals = {"phi": lambda v: f"{v:.2f}", "q": lambda v: f"{v:.3f}", "r": lambda v: f"{v:.3f}", "tau2": lambda v: f"{v:.3f}"}
    add(md(read("e5_kalman", 2), formats=decimals) + "\n")

    add("## OD 的停駛調整\n")
    effect = read("e7_od_effect", 2)
    share = effect["受影響的格子占實際人數"].iloc[0]
    add("原本的做法在有站停駛的小時，讓還開著的站乘上 φ（平常週日從這一站出發的旅次裡，目的地沒停駛的比例），整合版拿掉了這一項。"
        f"OD 只會改到「受影響的格子」：有站停駛的小時裡還開著的站，占 9 天實際人數的 {share:.1%}。"
        "錯的人數是留一場 9 天的合計。\n")
    add(md(effect.drop(columns="受影響的格子占實際人數")) + "\n")
    add("每一天的前一天預測（留一場）：\n")
    add(md(read("e7_od_per_day")) + "\n")
    add("同一小時內比較整天沒停駛的站：比預期少了多少，和 φ 有沒有關係。斜率 1 代表 φ 完全說對，0 代表沒關係；"
        "「各站係數」是整合版留一場估的。\n")
    add(md(read("e7_od_stations")) + "\n")
    add("長時間停駛的兩天，φ 最低的站和比預期多最多的站（預期 = 基準 × 各站係數，都和同一小時的其他站比，預期人數至少 1,000）。\n")
    add(md(read("e7_od_examples", 0), index=False) + "\n")

    if STATION_COUNT == 120:
        add("## 環狀線與廣慈/奉天宮\n")
        add("### 實際停駛的時段\n")
        add("從人數看（沒有停駛紀錄）。時段是出站時間，24、25 時是隔天 0、1 時。\n")
        hours = read("e6_closure_hours")
        ratio = lambda v: f"{v * 100:.0f}%"
        add(md(hours, formats={c: ratio for c in hours.columns if "剩幾成" in c}) + "\n")
        add("### 預報判斷停駛時，環狀線跟不跟著北捷的高架段停\n")
        add("前一天預測的 WAPE。\n")
        add(md(read("e6_closure_rule").T.rename_axis("")) + "\n")
        add("### 各組車站的誤差\n")
        add(md(read("e6_station_groups").T.rename_axis("")) + "\n")
    return out


def main():
    OUT.write_text("\n".join(sections()))
    print(OUT)


if __name__ == "__main__":
    main()

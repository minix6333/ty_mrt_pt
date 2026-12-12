"""下載臺北城市儀表板的捷運全系統進出站人次，存成 data/raw/citydashboard/{日期}.json。

下載 2024-09-23 以後的颱風停班日、隔天（凌晨的格子）、各自的 4 個平常週日；已經有的檔案跳過。
這個介面是儀表板畫圖用的，不用金鑰，不是掛授權條款的開放資料。
"""
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I 不會把程式所在的資料夾放進搜尋路徑
from config import TYPHOONS
from dashboard import API_URL, DASHBOARD_DIR, HISTORY_START
from data import sunday_ref_dates


def days_to_fetch():
    days = set()
    for d in TYPHOONS:
        day = pd.Timestamp(d)
        if day < HISTORY_START:
            continue
        days |= {day, day + pd.Timedelta(1, "D")}
        days |= {x for x in sunday_ref_dates(d) if x >= HISTORY_START}
    return sorted(days)


def main():
    DASHBOARD_DIR.mkdir(exist_ok=True)
    for day in days_to_fetch():
        f = DASHBOARD_DIR / f"{day.date()}.json"
        if f.exists():
            continue
        r = requests.get(API_URL, timeout=60,
                         params={"timefrom": f"{day.date()}T00:00:00+08:00", "timeto": f"{day.date()}T23:59:59+08:00"})
        r.raise_for_status()
        n = sum(len(s["data"]) for s in (r.json().get("data") or []))
        if n:
            f.write_text(r.text)
        print(day.date(), "格數", n, flush=True)
        time.sleep(1.0)
    print("檔案數", len(list(DASHBOARD_DIR.glob("*.json"))))


if __name__ == "__main__":
    main()

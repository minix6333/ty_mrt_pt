"""下載 4 個天氣模式的逐時預報（雨量、陣風），存到 data/raw/forecast_multimodel/。

兩種來源，都是 Open-Meteo，不用金鑰：

- Previous Runs API：previous_day1、previous_day2，9 個颱風日都有。
  檔名 previous_runs_{地點}_{開始日}.json
- Single Runs API：指定某一次 run（UTC 初始時間）的完整預報，存檔從 2026-04-02 起，所以只有 2026 的颱風日。
  每個颱風抓前兩天 00 時到前一天 18 時（UTC）的 8 次 run。檔名 single_run_{run}.json（4 個地點放在同一檔）

已經有的檔案跳過。
用法：.venv/bin/python -I typhoon/fetch_forecast.py
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))   # python -I 不會把程式所在的資料夾放進搜尋路徑
from config import MULTIMODEL_DIR, WEATHER_MODELS, ZONES

PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
SINGLE_RUNS_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_SPANS = [("2024-07-20", "2024-07-27"), ("2024-09-28", "2024-10-05"), ("2024-10-28", "2024-11-02"),
                       ("2026-07-07", "2026-07-13"), ("2026-10-20", "2026-10-26")]
# 2026 的颱風日：巴威 07-10、07-11，薔琵 10-23、10-24。run 從第一天的前兩天 00 時到第二天的前一天 18 時
SINGLE_RUN_RANGES = [("2026-07-08T00:00", "2026-07-10T18:00"), ("2026-10-21T00:00", "2026-10-23T18:00")]
SINGLE_RUN_HOURS = 96


def get(url, params):
    response = requests.get(url, params=params, timeout=120)
    response.raise_for_status()
    time.sleep(1.0)
    return response.json()


def fetch_previous_runs():
    variables = [f"{v}_previous_day{k}" for v in ("precipitation", "wind_gusts_10m") for k in (1, 2)]
    for zone, (lat, lon) in ZONES.items():
        for start, end in PREVIOUS_RUNS_SPANS:
            out = MULTIMODEL_DIR / f"previous_runs_{zone}_{start}.json"
            if out.exists():
                continue
            data = get(PREVIOUS_RUNS_URL, dict(latitude=lat, longitude=lon, timezone="Asia/Taipei", start_date=start,
                                               end_date=end, hourly=",".join(variables), models=",".join(WEATHER_MODELS)))
            out.write_text(json.dumps(data))
            print(out.name)


def fetch_single_runs():
    lats = ",".join(str(lat) for lat, _ in ZONES.values())
    lons = ",".join(str(lon) for _, lon in ZONES.values())
    for first, last in SINGLE_RUN_RANGES:
        for run in pd.date_range(first, last, freq="6h"):
            out = MULTIMODEL_DIR / f"single_run_{run:%Y-%m-%dT%H}.json"
            if out.exists():
                continue
            data = get(SINGLE_RUNS_URL, dict(latitude=lats, longitude=lons, timezone="Asia/Taipei",
                                             run=f"{run:%Y-%m-%dT%H:%M}", hourly="precipitation,wind_gusts_10m",
                                             models=",".join(WEATHER_MODELS), forecast_hours=SINGLE_RUN_HOURS))
            out.write_text(json.dumps(dict(zip(ZONES, data))))
            print(out.name)


def main():
    MULTIMODEL_DIR.mkdir(parents=True, exist_ok=True)
    fetch_previous_runs()
    fetch_single_runs()


if __name__ == "__main__":
    main()

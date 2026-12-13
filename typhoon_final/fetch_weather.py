"""從 Open-Meteo 下載天氣資料（不用金鑰），已經有的檔案跳過。

- data/raw/forecast_multimodel/previous_runs_{地點}_{開始日}.json：4 個模式前一天、前兩天的逐時預報
- data/raw/weather_observed/2023-08-03.json：卡努當天的實際天氣（沒有預報存檔，用它代替）

用法：python typhoon_final/fetch_weather.py
"""
import json
import time

import requests

from config import FORECAST_DIR, KHANUN, OBSERVED_WEATHER_DIR, SAFE_CUT_HOUR, ZONES

FORECAST_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = ("precipitation", "wind_gusts_10m")
FORECAST_SPANS = [("2024-07-20", "2024-07-27"), ("2024-09-28", "2024-10-05"), ("2024-10-28", "2024-11-02"),
                  ("2026-07-07", "2026-07-13"), ("2026-10-20", "2026-10-26")]


def get(url, zone, start, end, **params):
    latitude, longitude = ZONES[zone]
    response = requests.get(url, timeout=120, params=dict(latitude=latitude, longitude=longitude, start_date=start,
                                                          end_date=end, timezone="Asia/Taipei", **params))
    response.raise_for_status()
    time.sleep(1)
    return response.json()


def main():
    FORECAST_DIR.mkdir(parents=True, exist_ok=True)
    OBSERVED_WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    forecast_variables = ",".join(f"{v}_previous_day{k}" for v in VARIABLES for k in (1, 2))
    for zone in ZONES:
        for start, end in FORECAST_SPANS:
            path = FORECAST_DIR / f"previous_runs_{zone}_{start}.json"
            if not path.exists():
                path.write_text(json.dumps(get(FORECAST_URL, zone, start, end, hourly=forecast_variables,
                                               models=",".join(SAFE_CUT_HOUR))))
                print("下載", path.name)
    for date in KHANUN:
        path = OBSERVED_WEATHER_DIR / f"{date}.json"
        if not path.exists():
            next_day = date[:-2] + f"{int(date[-2:]) + 1:02d}"
            path.write_text(json.dumps({z: get(ARCHIVE_URL, z, date, next_day, hourly=",".join(VARIABLES)) for z in ZONES}))
            print("下載", path.name)


if __name__ == "__main__":
    main()

"""路徑、車站範圍、颱風日清單與固定的設定。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data/raw"
INTERIM_DIR = ROOT / "data/interim"
PROCESSED_DIR = ROOT / "data/processed"

# 車站範圍。北捷的 OD 資料有 120 站：北捷自己的 108 站、環狀線 11 站、2026-08-30 通車的廣慈/奉天宮。
# 預設 120 站都算（和組員的 mrt-pulse 相同）。環境變數 TYPHOON_STATIONS=108 是只算北捷自己的 108 站
# （methods/ 的範圍），結果寫到 results_108/。
STATION_COUNT = int(os.environ.get("TYPHOON_STATIONS", 120))
assert STATION_COUNT in (108, 120), STATION_COUNT
CIRCULAR_LINE = ["十四張", "秀朗橋", "景平", "中和", "橋和", "中原", "板新", "板橋(環狀線)", "新埔民生", "幸福", "新北產業園區"]
NEW_STATIONS = ["廣慈/奉天宮"]

SUNDAY_OD_DIR = INTERIM_DIR / ("sunday_od_120" if STATION_COUNT == 120 else "sunday_od")
RESULTS_DIR = Path(__file__).resolve().parent / ("results" if STATION_COUNT == 120 else "results_108")

# 2024–2026 臺北市全市停班停課的颱風日 → 颱風名
TYPHOONS = {"2024-07-24": "凱米", "2024-07-25": "凱米", "2024-10-02": "山陀兒", "2024-10-03": "山陀兒",
            "2024-10-31": "康芮", "2026-07-10": "巴威", "2026-07-11": "巴威",
            "2026-10-23": "薔琵", "2026-10-24": "薔琵"}
TYPHOON_DATES = list(TYPHOONS)
DAYS_2024 = [d for d in TYPHOON_DATES if d.startswith("2024")]
DAYS_2026 = [d for d in TYPHOON_DATES if d.startswith("2026")]
CLOSURE_DAYS = ["2024-07-24", "2024-10-31", "2026-07-11", "2026-10-23"]      # 有停駛的日子
FULL_SERVICE_DAYS = [d for d in TYPHOON_DATES if d not in CLOSURE_DAYS]

# 2017–2023 的颱風停班日（全天）→ 颱風名，只用來估各站係數
OLD_TYPHOONS = {"2017-07-30": "尼莎", "2019-08-09": "利奇馬", "2019-09-30": "米塔", "2021-09-12": "璨樹", "2023-08-03": "卡努"}

# OD 檔裡同一站在進站、出站兩欄的不同寫法
STATION_ALIASES = {"BL板橋": "板橋", "Y板橋": "板橋(環狀線)", "G大坪林": "大坪林", "O景安": "景安",
                   "O頭前庄": "頭前庄", "大橋頭站": "大橋頭"}

N_SUNDAYS = 4               # 平常週日基準用幾個週日
GUST_WINDOW_HOURS = 6       # 陣風特徵：h−6 時到 h 時的最大預報陣風
CLOSURE_GUST_KMH = 88       # 北捷停駛標準：瞬間風速 10 級

# 4 個天氣模式的預報（fetch_forecast.py 下載）
MULTIMODEL_DIR = RAW_DIR / "forecast_multimodel"
WEATHER_MODELS = ["ecmwf_ifs025", "gfs_seamless", "jma_seamless", "icon_seamless"]
ZONES = {"taipei_center": (25.0478, 121.5170), "banqiao": (25.0143, 121.4672),
         "tamsui": (25.1677, 121.4456), "nangang": (25.0553, 121.6170)}

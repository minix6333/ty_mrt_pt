"""路徑、颱風日清單、車站範圍和固定的常數。"""
from pathlib import Path

import numpy as np

# ---------- 路徑 ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
COUNTS_FILE = DATA_DIR / "processed/station_hour.parquet"
OLD_COUNTS_DIR = DATA_DIR / "interim/station_hour_hist"
CALENDAR_FILE = DATA_DIR / "processed/day.csv"
OLD_CALENDAR_DIR = DATA_DIR / "raw/calendar_hist"
CLOSURE_FILE = DATA_DIR / "raw/closure_taipei/closure_taipei.csv"
STATION_FILE = DATA_DIR / "processed/station_type.csv"
SUNDAY_OD_DIR = DATA_DIR / "interim/sunday_od_120"
FORECAST_DIR = DATA_DIR / "raw/forecast_multimodel"
OBSERVED_WEATHER_DIR = DATA_DIR / "raw/weather_observed"
STATION_ZONE_FILE = Path(__file__).resolve().parent / "station_zone.csv"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# ---------- 颱風停班日 ----------
# 有前一天預報存檔的日子，也是考題
TYPHOONS = {"2024-07-24": "凱米", "2024-07-25": "凱米", "2024-10-02": "山陀兒", "2024-10-03": "山陀兒",
            "2024-10-31": "康芮", "2026-07-10": "巴威", "2026-07-11": "巴威",
            "2026-10-23": "薔琵", "2026-10-24": "薔琵"}
# 沒有預報存檔，用當天的實際天氣代替；只當訓練資料
KHANUN = {"2023-08-03": "卡努"}
# 沒有預報存檔，只用來估車站係數
OLD_TYPHOONS = {"2017-07-30": "尼莎", "2019-08-09": "利奇馬", "2019-09-30": "米塔", "2021-09-12": "璨樹"}

# ---------- 時段與車站 ----------
# 一天是 6 時到隔天 1 時，共 20 個時段；隔天 0、1 時記成 24、25
HOURS = np.arange(6, 26)

CIRCULAR_LINE = ["十四張", "秀朗橋", "景平", "中和", "橋和", "中原", "板新", "板橋(環狀線)", "新埔民生", "幸福", "新北產業園區"]
NEW_STATIONS = ["廣慈/奉天宮"]        # 2026-08-30 通車
# 北捷風大時停駛的高架與平面段，37 站。地下線照常營運的轉乘站（例如民權西路、大安）不算
ELEVATED = [
    # 文湖線（整條線一起停，包含地下的大直、松山機場）
    "動物園", "木柵", "萬芳社區", "萬芳醫院", "辛亥", "麟光", "六張犁", "科技大樓", "中山國中", "松山機場",
    "大直", "劍南路", "西湖", "港墘", "文德", "內湖", "大湖公園", "葫洲", "東湖", "南港軟體園區",
    # 淡水線圓山以北、新北投支線
    "圓山", "劍潭", "士林", "芝山", "明德", "石牌", "唭哩岸", "奇岩", "北投", "復興崗", "忠義", "關渡", "竹圍",
    "紅樹林", "淡水", "新北投",
    # 小碧潭支線
    "小碧潭"]
# 同一站在原始資料裡的不同寫法
STATION_ALIASES = {"BL板橋": "板橋", "Y板橋": "板橋(環狀線)", "G大坪林": "大坪林", "O景安": "景安",
                   "O頭前庄": "頭前庄", "大橋頭站": "大橋頭"}

# ---------- 天氣預報 ----------
# 4 個預報地點。station_zone.csv 記每個車站最近的地點
ZONES = {"taipei_center": (25.0478, 121.5170), "banqiao": (25.0143, 121.4672),
         "tamsui": (25.1677, 121.4456), "nangang": (25.0553, 121.6170)}
# 各模式從目標日幾時起，previous_day1 會用到前一天 20 時還沒公開的預報；從這個小時起改用 previous_day2
SAFE_CUT_HOUR = {"ecmwf_ifs025": 12, "gfs_seamless": 14, "icon_seamless": 14, "jma_seamless": 20}
CLOSURE_GUST_KMH = 88                   # 北捷的停駛標準：瞬間風速 10 級

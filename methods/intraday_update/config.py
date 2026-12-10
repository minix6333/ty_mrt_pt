"""路徑、颱風日清單與模型設定。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data/raw"
INTERIM_DIR = ROOT / "data/interim"
PROCESSED_DIR = ROOT / "data/processed"
FORECAST_DIR = RAW_DIR / "forecast_previous_runs"
SUNDAY_OD_DIR = INTERIM_DIR / "sunday_od"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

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

FORECAST_LEAD_DAYS = 2      # Open-Meteo previous_day2：兩天前發的預報，前一天 20 時一定拿得到
GUST_WINDOW_HOURS = 6       # 陣風特徵：h−6 時到 h 時的最大預報陣風
CLOSURE_GUST_KMH = 88       # 北捷停駛標準：瞬間風速 10 級

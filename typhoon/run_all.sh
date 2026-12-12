#!/bin/bash
# 兩種車站範圍都從頭跑一次：下載（已經有的檔案跳過）、全部實驗、回測、分數的 md。
# 120 站寫到 typhoon/results/ 和 typhoon/scores_120.md；108 站寫到 typhoon/results_108/ 和 typhoon/scores_108.md。
# 每支程式的終端機輸出存在各自的 logs/。用法（在專案根目錄）：bash typhoon/run_all.sh
cd "$(dirname "$0")/.."
for N in 120 108; do
  R=typhoon/results; [ "$N" = 108 ] && R=typhoon/results_108
  mkdir -p $R/logs
  scripts="fetch_forecast fetch_dashboard e1_forecast_timing e2_day_ahead e3_sunday_baseline e4_station_factor e5_intraday e7_od_share backtest"
  [ "$N" = 120 ] && scripts="$scripts e6_circular_line"
  for s in $scripts write_scores; do
    TYPHOON_STATIONS=$N .venv/bin/python -I typhoon/$s.py > $R/logs/$s.log 2>&1
    echo "$N 站 $s：exit $?"
  done
done
rm -rf typhoon/__pycache__

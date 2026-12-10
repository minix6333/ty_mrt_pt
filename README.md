# 颱風停班日的捷運人流預測

因為颱風天資料過少，所以想法是不要讓模型直接預測颱風人流，而是將問題轉成正常日原本會有多少人，當遇到颱風時會減少多少人，所以就考量颱風有哪些因素會影響人流的變動，以這種方法去試著解決資料的問題。

這邊要預測的是颱風停班日每個車站、每個小時的進站人數，總共 108 站，時間從早上 6 點到隔天凌晨 1 點。

方法分成兩個，各放一個資料夾：

| 資料夾 | 方法 | 什麼時候預測 |
|---|---|---|
| [`methods/day_ahead_forecast/`](methods/day_ahead_forecast/) | 前一天預測 | 颱風前一天晚上 8 點 |
| [`methods/intraday_update/`](methods/intraday_update/) | 當天修正 | 颱風當天早上 9 點開始，每小時一次 |

## 前一天預測

將人流變化拆成不同因素，每個部分用對應的資料來估計：

$$\hat{Y}_{s,h} = B_{s,h} \times c_s \times e^{a+bg_h} \times \phi_{s,h}$$

| 符號 | 代表的意思 | 回答的問題 |
|---|---|---|
| $\hat{Y}_{s,h}$ | 預測進站人數 | 明天這站這個小時有幾人？ |
| $B_{s,h}$ | 平常週日的基準人數 | 平常有多少人？ |
| $c_s$ | 車站修正係數 | 這站比其他站更容易受到颱風影響嗎？ |
| $e^{a+bg_h}$ | 全網需求折減比例 | 颱風的風勢會讓多少人不想出門？ |
| $\phi_{s,h}$ | 停駛修正比例 | 有多少人因為捷運停駛而沒辦法搭原本的路線？ |

其中 $s$ 代表車站，$h$ 代表小時。

這樣拆之後，真的要從颱風日學的只有 $a$、$b$ 兩個參數和 108 個車站係數，$B$ 和 $\phi$ 都是從平常日的資料算出來的。每個部分的細節在 [`methods/day_ahead_forecast/README.md`](methods/day_ahead_forecast/README.md)。

## 當天修正

前一天的模型負責預測各站的人流分布，颱風當天則利用已經發生的停駛，和臺北城市儀表板公開的全網人數，修正整體預測偏高或偏低的問題。

$$\hat{Y}^{(u)}_{s,h} = B_{s,h} \times c_s \times e^{a+bg_h} \times \phi^{(u)}_{s,h} \times r_u^{\,0.9^{\,h-u+1}}$$

$u$ 是目前進行修正的時間。$\phi^{(u)}_{s,h}$ 是用當下已知的停駛重算的停駛修正比例，$r_u$ 是最近兩小時全網的實際人數除以預測人數。細節在 [`methods/intraday_update/README.md`](methods/intraday_update/README.md)。

## 執行

需要的套件列在 `methods/requirements.txt`。

在專案根目錄執行，回測每支大約 6 秒。當天修正用的臺北城市儀表板資料（`data/raw/citydashboard/`）要先用 `fetch_dashboard.py` 下載，已經有的檔案會跳過：

    .venv/bin/python -I methods/day_ahead_forecast/backtest.py
    .venv/bin/python -I methods/intraday_update/fetch_dashboard.py
    .venv/bin/python -I methods/intraday_update/backtest.py

兩個資料夾都可以單獨跑，結果寫在各自的 `results/`。`config.py`、`data.py`、`old_typhoons.py`、`model.py` 兩邊各有一份，內容完全一樣，改一邊的時候另一邊也要一起改。

## 結果

| 方法 | 2026 年 4 個颱風日的 WAPE |
|---|---|
| baseline | 43.0% |
| 前一天預測 | 32.4% |
| 當天修正（10、14、18 時） | 24.8% |
| 當天修正（9 時起每小時） | 22.3% |

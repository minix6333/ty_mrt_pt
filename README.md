# 颱風停班日的捷運人流預測

預測颱風停班日，臺北捷運每個車站、每個小時會有多少人進站。因為颱風天資料過少，所以不是讓模型直接預測颱風人流，而是先算平常週日有多少人，再估遇到颱風會剩下幾成。

**請看 [`typhoon_final/`](typhoon_final/)**，這是定案的版本。方法介紹、分數、消融實驗、用到的資料、安裝與執行都寫在 [`typhoon_final/README.md`](typhoon_final/README.md)。

| 階段 | 什麼時候預測 | WAPE（留一場，120 站） |
|---|---|---|
| 前一天預測 | 颱風前一天晚上 8 點 | 26.7% |
| 當天修正 | 颱風當天早上 7 點開始，每小時一次 | 18.5% |

## 資料夾

| 資料夾 | 內容 |
|---|---|
| [`typhoon_final/`](typhoon_final/) | 定案的程式、說明和結果 |
| [`deliverables/model_results_v2/predictions/`](deliverables/model_results_v2/predictions/) | 2024/7 到 2026/10 每天的逐站逐時預測，颱風停班日用 `typhoon_final/` 的前一天預測 |
| `data/` | 程式用到的資料 |
| `methods/`、`typhoon/` | 之前的版本，留著做紀錄，不用看 |

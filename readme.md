# TriScope 程式碼

**純模型預測版本請使用 [`ver_code_only/`](ver_code_only/README.md)。**

| 資料夾 | 資料集 | 版本 |
|---|---|---|
| [`ver_code_only/`](ver_code_only/README.md) | Bearing-UAV-90K | **純模型預測版本**，包含資料處理、訓練、驗證及測試。 |
| [`v39_otherdata/`](v39_otherdata/README.md) | Bearing-UAV-90K | 歷史 GT 輔助版本。 |
| [`v39_DirectFinalMS/`](v39_DirectFinalMS/README.md) | 嘉義資料集 | 歷史 GT 輔助版本。 |

目前 **3.19m** 的結果有把 Test 資料也拿去訓練。只用 Train 訓練、再用沒參與訓練的 Test 測試，目前平均誤差是 **6.33m**。

各資料夾只保留一套固定模型程式與執行入口。GitHub 不包含模型權重、原始影像或特徵快取；執行指令見各資料夾 README。

## 模型權重下載

[模型權重下載（Dropbox）](https://reurl.cc/nxQKNe)

下載並解壓後，依各資料夾 README 的權重路徑設定使用。權重與程式分開提供，不放進 GitHub。

## 最新測試成績

[完整重測成績與復現紀錄](ver_code_only/reproduction/20261201/RESULTS.md)：包含 v43 的兩份權重、v39_otherdata 與嘉義版本的 MLE、LSR@3、LSR@15，以及逐幀結果與權重 SHA256。

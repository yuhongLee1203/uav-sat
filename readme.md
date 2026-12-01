# TriScope 程式碼

**純模型預測版本請使用 [`ver_code_only/`](ver_code_only/README.md)。**

| 資料夾 | 資料集 | 版本 |
|---|---|---|
| [`ver_code_only/`](ver_code_only/README.md) | Bearing-UAV-90K | **純模型預測版本**，包含資料處理、訓練、驗證及測試。 |
| [`v39_otherdata/`](v39_otherdata/README.md) | Bearing-UAV-90K | 歷史 GT 輔助版本。 |
| [`v39_DirectFinalMS/`](v39_DirectFinalMS/README.md) | 嘉義資料集 | 歷史 GT 輔助版本。 |

目前 **3.19m** 的權重有把全部 1,482 筆 Test 也拿去訓練。Train／Test 分開的指定權重，本次完整重測平均誤差是 **6.28m**。

各資料夾只保留一套固定模型程式與執行入口。GitHub 不包含模型權重、原始影像或特徵快取；執行指令見各資料夾 README。

## 模型權重下載

[模型權重下載（Dropbox）](https://reurl.cc/nxQKNe)

下載並解壓後，依各資料夾 README 的權重路徑設定使用。權重與程式分開提供，不放進 GitHub。

## 最新測試成績

[完整重測成績與復現紀錄](ver_code_only/reproduction/20261201/RESULTS.md)：包含 v43 的兩份權重、v39_otherdata 與嘉義版本的 MLE、LSR@3、LSR@15，以及逐幀結果與權重 SHA256。

## 交接與完整訓練／推論手冊

學弟第一次重跑請先讀 [ver_code_only 中文復現手冊](ver_code_only/README.md)。裡面按兩種訓練資料條件分開寫：

| 版本 | 訓練資料 | 指定權重完整1482筆MLE | 對應章節 |
|---|---|---:|---|
| A：Train／Test分開 | 55,423筆時序Train；另有不含Test的視覺預訓練清單 | 6.28m | 第5～7節 |
| B：Test曾參與訓練 | 55,423筆Train + 1,482筆Test每輪重複16次，共79,135筆 | 3.19m | 第8節 |

手冊包含資料分割、waypoint與候選地圖、影像尺寸與尺度、模型各層維度、GRU／Kalman狀態傳遞、loss權重、optimizer與各參數群組學習率、epoch、checkpoint選擇、逐幀評估公式、環境設定及完整命令。

從ImageNet開始的一鍵訓練，以及保存權重最後微調階段的重跑命令都有列出。兩者不混稱為同一次訓練。版本B如何將Test變成訓練序列、重複取樣、計算loss及選擇權重，也有逐步說明。

目前保存權重的測試成績、原始CSV、來源參數與權重SHA256均已留存。任務權重與原始影像不放進GitHub。

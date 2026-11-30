# TriScope 程式碼

**純模型預測版本請使用 [`ver_code_only/`](ver_code_only/README.md)。**

| 資料夾 | 資料集 | 版本 |
|---|---|---|
| [`ver_code_only/`](ver_code_only/README.md) | Bearing-UAV-90K | **純模型預測版本**，包含資料處理、訓練、驗證及測試。 |
| [`v39_otherdata/`](v39_otherdata/README.md) | Bearing-UAV-90K | 歷史 GT 輔助版本。 |
| [`v39_DirectFinalMS/`](v39_DirectFinalMS/README.md) | 嘉義資料集 | 歷史 GT 輔助版本。 |

純模型預測流程已有約 **6.33m MLE** 的 Train／Test 分開結果。另行提供的約 **3.19m** 權重曾將評估資料納入訓練，詳細紀錄見 `ver_code_only/README.md`。

各資料夾只保留一套固定模型程式與執行入口。GitHub 不包含模型權重、原始影像或特徵快取；執行指令見各資料夾 README。

## 模型權重下載

[模型權重下載（Dropbox）](https://reurl.cc/nxQKNe)

下載並解壓後，依各資料夾 README 的權重路徑設定使用。權重與程式分開提供，不放進 GitHub。

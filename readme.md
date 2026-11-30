# TriScope 程式碼說明

本專案有三個程式資料夾：

| 資料夾 | 資料集 | 推論與評估方式 |
|---|---|---|
| [`v39_otherdata/`](v39_otherdata/README.md) | Bearing-UAV-90K | 歷史 GT 輔助版本；測試時使用當前 GT 衍生的參考位置協助候選搜尋，並保留當時的限制條件。 |
| [`v39_DirectFinalMS/`](v39_DirectFinalMS/README.md) | 嘉義資料集 | 歷史 GT 輔助版本；測試時使用當前 GT 衍生參考及歷史運動限制。 |
| [`ver_code_only/`](ver_code_only/README.md) | Bearing-UAV-90K | **無 GT 輔助架構**：完整模型自行預測位置；驗證與測試不以當前／未來影格的 GT 協助搜尋或修正位置。已知起點與預先提供的 waypoint 為給定參考。 |

**架構分類：兩個 `v39` 資料夾有 GT 輔助；`ver_code_only` 為無 GT 輔助架構。**

`ver_code_only` 對應流程目前已有約 **6m 等級（約6.33m）**的 Train／Test 分開結果紀錄。這是既有實驗結果，不代表新主機從初始化重新訓練必然得到完全相同數值。

另行提供的約 **3.19m** 權重同樣使用無 GT 輔助推論架構。該權重曾將評估資料納入訓練；權重的訓練資料紀錄另列於 `ver_code_only/README.md`。

各資料夾只提供一套固定模型程式與執行入口。GitHub 不包含模型權重、原始影像或特徵快取；安裝環境及訓練／測試指令見各資料夾 README。

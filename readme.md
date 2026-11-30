# TriScope 程式碼說明

本專案有三個程式資料夾：

| 資料夾 | 資料集 | 推論與評估方式 |
|---|---|---|
| [`v39_otherdata/`](v39_otherdata/README.md) | Bearing-UAV-90K | 歷史 GT 輔助版本；測試時使用當前 GT 衍生的參考位置協助候選搜尋，並保留當時的限制條件。 |
| [`v39_DirectFinalMS/`](v39_DirectFinalMS/README.md) | 嘉義資料集 | 歷史 GT 輔助版本；測試時使用當前 GT 衍生參考及歷史運動限制。 |
| [`ver_code_only/`](ver_code_only/README.md) | Bearing-UAV-90K | 完整模型的訓練、驗證與測試程式；推論不讀取當前或未來影格的 GT 座標，使用已知起點與預先提供的 waypoint。 |

**`v39` 開頭的兩個資料夾都是 GT 輔助版本；`ver_code_only` 是不使用當前／未來 GT 作為推論輸入的模型程式。**

`ver_code_only` 對應流程目前已有約 **6m 等級（約6.33m）**的 Train／Test 分開結果紀錄。這是既有實驗結果，不代表新主機從初始化重新訓練必然得到完全相同數值。

另行提供的約 **3.19m** 權重曾將評估資料納入訓練，其資料使用條件與上述結果不同；完整說明見 `ver_code_only/README.md`。

各資料夾只提供一套固定模型程式與執行入口。GitHub 不包含模型權重、原始影像或特徵快取；安裝環境及訓練／測試指令見各資料夾 README。

# UAV–Satellite 定位：程式與完整實驗

目前`model_prediction`已更新為v43的5.09m模型的程式、實際訓練資料清單與消融結果。

<a id="results"></a>

| 想做什麼 | 入口 |
|---|---|
| 安裝、下載權重、測試、訓練、調整設定 | [完整使用手冊](model_prediction/README.md) |
| 看全部實驗表格（精度、消融、推論時間） | [完整實驗結果](實驗結果.md) |
| 查逐幀定位結果 | [原始實驗結果](model_prediction/reproduction/完整的實驗/原始結果/) |
| 確認waypoint與Train／Val／Test數量 | [資料處理說明](model_prediction/README.md#data-protocol) |

[模型權重下載位置（Dropbox）](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。本次新權重包名稱為`v43_90K_TrainOnly_MLE_5p0905.zip`，需另行放入下載位置；GitHub不保存大型權重。

| 資料夾 | 內容 |
|---|---|
| [model_prediction](model_prediction/README.md) | 目前5.09m模型、實際資料清單、訓練與推論，以及完整消融實驗 |
| [v39_otherdata](v39_otherdata/README.md) | Bearing-UAV-90K歷史參考輔助版本 |
| [v39_DirectFinalMS](v39_DirectFinalMS/README.md) | 嘉義資料集歷史參考輔助版本 |

歷史版本與舊表格仍可從Git提交紀錄查閱；本入口不將不同模型的結果混成同一張新表。

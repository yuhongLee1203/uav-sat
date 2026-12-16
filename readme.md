# UAV–Satellite 定位：程式與完整實驗

目前`model_prediction`已更新為v43的5.09m模型的程式、實際訓練資料清單與消融結果。

<a id="results"></a>

| 想做什麼 | 入口 |
|---|---|
| 安裝、下載權重、測試、訓練、調整設定 | [完整使用手冊](model_prediction/README.md) |
| 看全部實驗表格（精度、消融、推論時間） | [完整實驗結果](實驗結果.md) |
| 查逐幀定位結果 | [原始實驗結果](model_prediction/reproduction/完整的實驗/原始結果/) |
| 確認waypoint與Train／Val／Test數量 | [資料處理說明](model_prediction/README.md#data-protocol) |

[模型權重下載位置（Dropbox）](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。測試與測速使用目前v43的`model.pt`；重新訓練另需`reproduction_start.pt`，詳見[使用手冊](model_prediction/README.md)。

`model_prediction`僅保留目前v43的5.09m發布版本。程式、資料清單、Train／Val的3m簡化與實驗結果使用同一套設定。

| 資料夾 | 內容 |
|---|---|
| [model_prediction](model_prediction/README.md) | 目前v43的5.09m版本 |
| [v39_otherdata](v39_otherdata/README.md) | Bearing-UAV-90K的v39程式 |
| [v39_DirectFinalMS](v39_DirectFinalMS/README.md) | 嘉義資料集的v39程式 |

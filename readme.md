# UAV–Satellite 定位：程式與完整實驗

目前`model_prediction`已更新為5.09m模型的程式、實際訓練資料清單與消融結果。

| Test資料 | LSR@3 (%) ↑ | LSR@15 (%) ↑ | MLE (m) ↓ |
|---|---:|---:|---:|
| 8條路徑、1,482筆 | 28.41 | 98.65 | 5.09 |

Train與Test影像分開。此列使用原保存快取；從原圖重建FP16快取的完整重測為5.10m，見[重現核對](model_prediction/reproduction/完整的實驗/重現核對/README.md)。

<a id="results"></a>

| 想做什麼 | 入口 |
|---|---|
| 安裝、下載權重、測試、訓練、調整設定 | [完整使用手冊](model_prediction/README.md) |
| 看完整測試與全部消融表 | [36組推論、14項分析表](model_prediction/reproduction/完整的實驗/完整消融實驗.md) |
| 看原v39論文的完整IT重測 | [原權重、原流程的8組IT](v39_otherdata/reproduction/原論文推論時間_20261215/v39原論文完整推論時間.md) |
| 查額外衛星重編碼工作量（非原論文IT） | [完整輸入輸出時間核對](model_prediction/reproduction/完整的實驗/完整輸入輸出計時核對_20261215/完整輸入輸出時間核對.md) |
| 看完整IT重測與新舊MS差別 | [完整推論時間重測](model_prediction/reproduction/完整的實驗/推論時間重測_20261215/完整推論時間重測.md) |
| 查逐幀結果與執行時間 | [原始實驗結果](model_prediction/reproduction/完整的實驗/原始結果/) |
| 確認waypoint與Train／Val／Test數量 | [資料處理說明](model_prediction/README.md#data-protocol) |

[模型權重下載位置（Dropbox）](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。本次新權重包名稱為`v43_90K_TrainOnly_MLE_5p0905.zip`，需另行放入下載位置；GitHub不保存大型權重。

| 資料夾 | 內容 |
|---|---|
| [model_prediction](model_prediction/README.md) | 目前5.09m模型、實際資料清單、訓練與推論，以及完整消融實驗 |
| [v39_otherdata](v39_otherdata/README.md) | Bearing-UAV-90K歷史參考輔助版本 |
| [v39_DirectFinalMS](v39_DirectFinalMS/README.md) | 嘉義資料集歷史參考輔助版本 |

歷史版本與舊表格仍可從Git提交紀錄查閱；本入口不將不同模型的結果混成同一張新表。

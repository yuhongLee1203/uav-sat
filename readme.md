# UAV–Satellite 定位：程式、使用方式與實驗結果

| 我想做什麼 | 直接點這裡 |
|---|---|
| 在新主機安裝、準備資料和權重 | [使用手冊](model_prediction/README.md#setup) |
| 用保存模型測試完整資料 | [測試步驟](model_prediction/README.md#saved-test) |
| 從頭跑完整訓練、驗證與測試 | [一個指令開始訓練](model_prediction/README.md#full-training) |
| 調學習率、訓練輪數、loss或輸入資料 | [設定改哪裡](model_prediction/README.md#settings)／[加入新路線](model_prediction/README.md#change-data) |
| 看最新這輪重訓有沒有改善 | **[本輪重訓結果與完整消融](model_prediction/reproduction/架構修正重訓_20261201/本輪重訓與消融結果.md)** |
| 看目前兩份模型的成績與所有消融 | **[模型成績與消融合併比較](model_prediction/reproduction/碩士論文完整實驗_20261201/模型成績與消融比較.md)** |
| 查四組保存權重與原始測試結果 | [完整重測結果](model_prediction/reproduction/20261201/RESULTS.md) |

## 目前保存的模型成績

| 訓練條件 | MLE (m) ↓ | LSR@3 (%) ↑ | LSR@15 (%) ↑ |
|---|---:|---:|---:|
| Train／Test分開 | 6.28 | 21.46 | 95.34 |
| Test曾參與訓練 | 3.19 | 58.77 | 99.53 |

3.19m權重實際用過全部1,482筆Test訓練；兩份模型推論均使用影像、已知起點及固定waypoint，逐幀標註座標在輸出後計算誤差。兩份結果的差別與消融表都在上方同一份比較檔中。

[模型權重下載（Dropbox）](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。GitHub放程式、資料清單、waypoint及實驗紀錄；權重、原始影像與大型快取另外準備。測試使用 `model.pt`；重跑最後微調另需 `reproduction_start.pt`，檔名與放置位置見使用手冊。

## 三個程式資料夾做什麼

| 資料夾 | 用途 |
|---|---|
| [model_prediction](model_prediction/README.md) | 由模型輸出定位結果的程式；包含Train／Test分開與Test參與訓練兩種資料條件，操作入口在此。 |
| [v39_otherdata](v39_otherdata/README.md) | Bearing-UAV-90K歷史參考輔助版本。 |
| [v39_DirectFinalMS](v39_DirectFinalMS/README.md) | 嘉義資料集歷史參考輔助版本。 |

# TriScope 程式碼

模型使用共享的 MobileNetV3-Small 提取 576 維特徵，再經過空拍與衛星影像各自的 576→512→512 MLP。六個投影分支各輸出 128 維特徵，串接後輸入 GRUCell(768,256)。四個預測分支的輸出維度分別為 2、2、4、1，對應位置修正、量測變異數、運動及航向；前一步的運動與航向共同形成 5 維 previous information。

定位流程包含第一次 Mean Shift、GRU 修正、依共變異數計算增益的 Kalman Filter，以及以 Kalman 後驗位置為中心的第二次匹配與 Mean Shift。第二次匹配使用完整 5×5 鄰域，共 25 個衛星候選；最終位置用於下一步的 18 個前向候選搜尋。Kalman 共變異數採 Joseph 形式更新。

座標統一使用東向、北向的公尺座標。推論時不輸入當前或未來影格的 GT 座標，但會使用已知起點與提供的靜態 waypoint 參考路線。

此資料夾只包含程式碼與設定，資料集及權重需另外準備。已測試環境為 Python 3.8.10、PyTorch 1.13.1+cu117、torchvision 0.14.1+cu117。

## 安裝與執行

以下 `/external/` 路徑為範例，請替換成實際資料與權重的位置。

```bash
cd ver_code_only
python -m pip install -r requirements.txt

# 檢查模型維度、各預測分支的梯度、Mean Shift 與 Kalman 更新。
python verify.py

# 將路徑 CSV 整理成論文使用的訓練／驗證切分，並保留 guard gap。
# CSV 欄位格式可透過 python reconstruct_routes.py --help 查看。
python reconstruct_routes.py --csv routes.csv --maps maps.json --output manifest.json

# 也可以從既有的有序路徑快取匯出資料清單，不匯出特徵或權重。
python export_manifest.py --data-dir /external/prepared --maps maps.json --output manifest.json

# 使用同一個共享 backbone，離線建立空拍與衛星影像特徵快取。
python prepare.py --manifest manifest.json --backbone-weights /external/backbone.pth --output /external/cache

# 訓練。
python train.py --data-dir /external/cache --output /external/run --config configs/paper.json

# 驗證。
python validate.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/val

# 測試。
python test.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/test

# 選用：微調既有共享 backbone，維持相同架構與影像前處理。
python finetune_backbone.py --manifest manifest.json --checkpoint /external/run/best.pt --output /external/adapted.pt

# Backbone 權重變更後，必須重新建立兩種影像的特徵快取。
python prepare.py --manifest manifest.json --backbone-weights /external/adapted.pt --output /external/adapted_cache
python train.py --data-dir /external/adapted_cache --resume /external/adapted.pt --output /external/continued --config configs/numeric_633.json

# 選用：只用驗證集進行數值校準，保留完整推論流程。
python calibrate.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/calibrated.pt
```

## 設定檔

`configs/paper.json` 對應投稿論文的公式與訓練設定：

- 對 cosine 分數直接執行 softmax，不額外縮放。
- 視覺訓練使用交叉熵（label smoothing 為 0.05）及座標損失。
- 時序訓練使用位置、Gaussian NLL 及位移監督；位置與 NLL 監督只套用於第一次候選範圍涵蓋 GT 的觀測。
- 依 A–D 城市順序進行兩輪訓練，每次包含 5 個視覺 epoch 與最多 12 個時序 epoch。
- 視覺／時序學習率分別為 3e-4／8e-5，視覺 batch size 為 64，時序 TBPTT 長度為 32。

`configs/numeric_633.json` 保留核對過的約 6.33 m 版本之數值設定，包括 temperature、變異數縮放及輔助損失。兩份設定使用相同模型架構，但訓練與數值設定不同；選用設定檔不代表從頭訓練就能保證重現特定 MLE。

本資料夾不包含歷史結果數值、資料集、任務權重或將 Test 加入訓練的診斷實驗。評估程式會根據實際提供的 checkpoint 計算結果。

## 資料處理

`data.py` 說明資料清單格式。衛星地圖需提供正值的地面解析度 `mpp`（公尺／像素），以及左上角像素對應的東向、北向公尺座標。

若要精確重建既有候選網格，需保留 `centers_pixels`。`export_manifest.py --legacy-gallery` 可轉換舊版衛星候選的像素與座標表，不匯入其特徵。

`bearing_metadata.py` 依 Bearing-UAV 官方標籤定義，以 128 像素作為正規化偏移量的換算尺度；區塊步距則為 256 像素。

由標註建立的靜態 waypoint 路線屬於提供給模型的外部參考資訊，使用時應清楚交代，不能將其描述為完全不依賴外部位置參考的自主定位。

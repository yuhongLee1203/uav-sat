# TriScope 程式碼

本資料夾包含 TriScope 的模型架構、資料處理、訓練、驗證與測試程式。訓練與推論參數統一放在 `config.json`；資料集及權重另外準備。

模型使用共享 MobileNetV3-Small 提取 576 維特徵，再經空拍與衛星影像各自的 576→512→512 MLP。六個投影分支各輸出 128 維，串接後輸入 GRUCell(768,256)。位置修正、量測變異數、運動及航向四個預測分支分別輸出 2、2、4、1 維；前一步的運動與航向組成 5 維 previous information。

每步依序執行第一次 Mean Shift、GRU 修正、Kalman 更新，以及以 Kalman 後驗位置為中心的第二次匹配與 Mean Shift。第一次從 6×6 網格取 18 個前向候選，第二次使用完整 5×5 網格的 25 個候選。GRU、Kalman 與第二次 Mean Shift 都參與最終定位，最終位置傳至下一步搜尋。推論使用已知起點與提供的靜態 waypoint 路線，當前及未來影格的 GT 只在推論完成後計算誤差。

## 環境

已檢查環境為 Python 3.8.10、PyTorch 1.13.1+cu117、torchvision 0.14.1+cu117。

```bash
cd ver_code_only
python -m pip install -r requirements.txt
```

## 執行流程

以下 `/external/` 請替換成自己的資料位置。`initial.pt` 為目前流程使用的初始完整 checkpoint，包含共享 backbone、各城市的視覺投影與時序模組權重。

`maps.json` 按城市記錄衛星原圖、每像素公尺數，以及左上角的東向／北向公尺座標，例如：

```json
{
  "citya": {
    "image": "/external/maps/citya.png",
    "mpp": 0.25,
    "pixel_origin_xy": [0.0, 256.0]
  }
}
```

上面的座標與解析度僅示範格式，請填入實際地圖資訊；四個城市各需一筆。

```bash
# 1. 匯出既有 Train／Val／Test 順序、候選中心與視覺訓練影像清單。
python export_manifest.py --data-dir /external/current_data --visual-pool-dir /external/visual_pool --maps maps.json --output /external/manifest.json

# 2. 訓練共享 backbone 尾端與視覺投影；保留原本網路結構。
python finetune_backbone.py --manifest /external/manifest.json --checkpoint /external/initial.pt --output /external/visual.pt

# 3. 用上述共享 backbone 離線建立空拍與衛星特徵快取。
python prepare.py --manifest /external/manifest.json --checkpoint /external/visual.pt --output /external/cache

# 4. 接續訓練完整時序模型，以 Val 選擇 checkpoint。
python train.py --data-dir /external/cache --checkpoint /external/visual.pt --output /external/run

# 5. 驗證。
python validate.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/val

# 6. 測試，輸出整體指標與逐幀預測。
python test.py --data-dir /external/cache --checkpoint /external/run/best.pt --output /external/test
```

`current_data` 包含 `train.pt`、`val.pt`、`test.pt` 與各城市的 `citya_gallery.pt` 等候選資料；`visual_pool` 包含各城市的 `citya.pt` 等視覺訓練清單，其中使用 `image_paths` 與 `gt_xy`。匯出時保留既有切分及影格順序，不重新分割資料。

## 候選座標與影像處理

`centers_pixels` 是每張衛星候選在原始地圖上的中心像素位置，`centers_xy` 是同一批中心對應的公尺座標。匯出程式會自動寫入這兩個座標欄位。

固定沿用既有候選中心，裁切 256×256 衛星影像；空拍影像讀取原檔。共享 backbone 將影像轉為 224×224、套用 ImageNet 正規化後提取特徵。兩類影像的特徵在訓練前離線建立，時序訓練與測試直接讀取相同快取。

## 訓練與驗證

視覺訓練固定 2 個 epoch、batch size 32、學習率 1e-5；共享 backbone 從第 9 個 block 開始微調，保留 BN 統計。時序訓練固定視覺權重，最多 6 個 epoch、學習率 1e-6、TBPTT 長度 32。時序監督包含量測位置、Gaussian NLL、Kalman 後驗位置、最終 Mean Shift、位移、運動與航向損失，參數以 `config.json` 為準。

訓練時，每條路徑都重新初始化 GRU hidden state 與 Kalman 狀態，再依影格順序執行完整定位流程。GT 用於訓練監督，時序狀態在同一路徑內持續傳遞，梯度每 32 步截斷。

訓練開始前及每個時序 epoch 結束後，均執行 Val 推論。驗證時關閉梯度，不更新權重；每條路徑重新初始化狀態，逐幀預測完成後才以 GT 計算定位誤差。有評分遮罩的路徑只統計指定影格。程式以各驗證組相對初始權重的 MLE 比值中最大者作為選擇分數，分數下降時儲存 `best.pt`，並依設定執行 early stopping。`latest.pt` 保留最後一次訓練狀態。

測試使用選定的 `best.pt`，沿用相同前處理、狀態初始化與逐幀推論流程，輸出 MLE、LSR@3、LSR@15 與逐幀預測。Test 不用於更新權重或選擇 checkpoint。程式亦檢查資料切分的影像內容交集，以及權重與特徵快取的 backbone 是否相符。

可執行 `python verify.py` 檢查模型維度、分支梯度、Mean Shift 與 Kalman 更新。

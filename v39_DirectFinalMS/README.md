# 嘉義完整定位模型

模型權重：[模型權重下載（Dropbox）](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。下載並解壓後，依下方權重路徑設定使用。

本資料夾只保留原資料夾目前選定的完整模型：MobileNetV3-Small → 6×6網格選取前向18候選 → 第一次 Soft Mean Shift → 三幀 GRU → Constant Velocity → Fixed-R Kalman → 第二次7×7 Soft Mean Shift。第二次 Mean Shift bandwidth 為6m。不提供其他架構或消融選項。

`data.py`、`visual_model.py`、`visual_localizer.py`、`robust_tracker.py` 直接取自已保存的完整模型 runtime。`settings/main.json` 固定全部模型參數；waypoint 已附在 `route_waypoints/`。

## 環境

Linux、NVIDIA 驅動、Python 3.8～3.10；在虛擬環境內安裝：

```bash
python -m pip install -r v39_DirectFinalMS/requirements.txt
```

## 訓練及測試

嘉義資料根目錄結構如下，衛星影像與空拍影像不放進 GitHub：

```text
chiayi_data/
  routes/route_A/vi/ 或 images/
  routes/route_A/sensor_with_yaw.json 或 sensor.json
  routes/route_B/...
  routes/route_C/...
  satellite/sim_map_competition_roi_crop.png
  satellite/sim_map_competition_roi_crop_worldfile_epsg3826.json
```

```bash
python v39_DirectFinalMS/run.py \
  --dataset-root /data/chiayi_data \
  --output /work/chiayi_run --gpu 0
```

使用 Route A 訓練，按原程式的訓練／驗證切分選擇 checkpoint，完成後評估 Route B、Route C。視覺訓練30 epochs，時序最多60 epochs；其餘設定見 `settings/main.json`。

## 使用已保存的權重測試

GitHub 不包含權重。權重目錄必須包含 `Chiayi_TrainA_TestBC_visual.pt` 與 `Chiayi_TrainA_TestBC_temporal.pt`：

```bash
python v39_DirectFinalMS/run.py \
  --dataset-root /data/chiayi_data \
  --weights-root /models/Chiayi_TrainA_TestBC_MLE_1p6873 \
  --output /work/chiayi_eval --mode eval --gpu 0
```

此版本保留歷史 逐幀標註參考 參考與運動限制。`SOURCE.json` 記錄實際保留的來源；不能只因架構相同便將其他實驗的數據指定給這份權重。

`--mode check` 檢查資料與時序權重相容性。結果輸出為 `robust_tracker_summary.json` 與逐幀 CSV。

GRU 使用六個分支：三幀平均、一階差分、二階差分、衛星摘要、第一次MS位置及 previous state。歷史推論校準固定 correction gain=0.05、motion gain=0.15、variance gain=0；Kalman 使用 Fixed-R，因此不使用預測變異數。這些數值保留在固定設定中。

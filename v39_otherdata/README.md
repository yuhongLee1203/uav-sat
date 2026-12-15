# Bearing-UAV-90K 完整模型

模型權重：[模型權重下載（Dropbox）](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。下載並解壓後，依下方權重路徑設定使用。

本資料夾只保留一套完整模型：MobileNetV3-Small → 前向18候選第一次 Mean Shift → 三幀 GRU → Kalman → 第二次5×5 Mean Shift。模型、影像處理與追蹤程式取自歷史論文實驗的實際 runtime；四個城市共用同一套程式，各自的資料尺度與校準參數放在 `settings/`。不提供其他架構或消融選項。

## 環境

Linux、NVIDIA 驅動、Python 3.8～3.10。先建立虛擬環境，再執行：

```bash
python -m pip install -r v39_otherdata/requirements.txt
```

## 訓練及測試

下載並解壓 Bearing-UAV-90K，根目錄應包含 `citya`、`cityb`、`cityc`、`cityd`、`city_rsi`。影格清單及 waypoint 已附在 `assets/`，程式自動對應本機資料路徑，不重建另一份路線。

```bash
python v39_otherdata/run.py \
  --dataset-root /data/Bearing_UAV_90K \
  --output /work/bearing_run \
  --gpu 0
```

依序以 City A→B→C→D 訓練兩輪。每次城市訪問增加5個視覺 epoch及12個時序 epoch，權重與 optimizer 狀態延續，城市間重置定位時序狀態。完成後將共同視覺模型重新綁定各城衛星候選，執行八條測試路徑。

## 使用已保存的權重測試

GitHub 不包含模型權重。從本機整理的 `vAll_weight/v39_otherdata_90K_paper/` 複製整組到新主機後執行：

```bash
python v39_otherdata/run.py \
  --dataset-root /data/Bearing_UAV_90K \
  --weights-root /models/v39_otherdata_90K_paper \
  --output /work/bearing_eval \
  --mode eval --gpu 0
```

每個城市的權重目錄包含視覺和時序兩個 `.pt`。四城衛星候選綁定不同，必須保留完整四城檔案。

此版本保留歷史 逐幀標註參考 評估條件：測試時目前標註座標衍生的參考位置參與候選搜尋，並保留當時的運動限制。它與只提供起點和靜態waypoint的定位流程不同。

`run.py --mode check` 可先檢查資料路徑及時序權重相容性；不執行訓練。結果位於指定輸出目錄下各城市的 `robust_tracker_summary.json` 與逐幀 CSV。`SOURCE.json` 保存原始程式來源及雜湊。

## 原論文完整推論時間

[直接看原v39的8組完整IT、原表對照與逐幀計時](reproduction/原論文推論時間_20261215/v39原論文完整推論時間.md)。此輪沿用原權重、原生MS與原JPEG到CPU座標的計時方式，衛星backbone特徵預建，候選投影與匹配在線執行。

這裡重播的是原已提交27.25／29.31／23.95／30.65ms表格的第二次6×6設定；上方模型使用說明的預設5×5沒有因此更改。每步重新裁切並編碼全部衛星候選的額外測量，不作為這張原論文表格的IT。

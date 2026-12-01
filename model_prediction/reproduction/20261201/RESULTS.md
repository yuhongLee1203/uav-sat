# 已保存權重的實際重測結果

本次只測試，沒有重新訓練或修改預測座標。四組都完成整條測試路徑。

| 模型／權重 | 資料集 | 測試筆數 | MLE (m) ↓ | LSR@3 (%) ↑ | LSR@15 (%) ↑ |
|---|---|---:|---:|---:|---:|
|v43：Train／Test 分開|Bearing-UAV-90K|1482|6.2837|21.46|95.34|
|v43：Test曾參與訓練|Bearing-UAV-90K|1482|3.1893|58.77|99.53|
|v39_otherdata|Bearing-UAV-90K|1482|3.7625|41.90|100.00|
|v39_DirectFinalMS|嘉義：Train A、Test B+C|3534|1.6873|86.56|100.00|

- v43 的兩份權重都用模型預測，輸入已知起點和靜態 waypoint，測試時不輸入逐幀 標註座標。Train／Test 分開的這份權重本次為6.2837m；先前README的6.33m是先前實驗的概略成績。
- 3.19m那份權重實際用過全部1,482筆Test訓練，不能稱為只用了少部分，也不能當成未見資料的測試成績。
- 兩個v39版本保留各自原本的標註座標衍生參考和運動限制，不能直接拿來宣稱比模型預測更準。90K第二次MS=5×5；嘉義第二次MS=7×7。
- MLE和LSR直接由每筆最終預測座標與標註座標的L2距離重算；LSR使用≤3m及≤15m。各城市、路徑依實際影格數加權。
- v43另用GitHub的`model_prediction/test.py`重測一次，三個指標與原runtime相符（差異小於1e-9）。

## 復現紀錄

- `RESULTS.json`：完整精度、資料使用條件、權重SHA256。
- `PER_ROUTE.csv`：每條測試路徑的精度。
- `PER_FRAME.csv`：每筆預測、標註座標及誤差。
- `COMMANDS.json`、`GITHUB_RUNTIME_COMMANDS.json`：本機實際重測指令，換主機時替換資料與權重路徑。
- 環境：RTX3090，GPU0／5／6，Python3.8，PyTorch1.13.1+CUDA11.7。
- GitHub不放權重或影像。原三組打包權重見根目錄README的Dropbox連結；本次乾淨6.2837m權重另外整理於本機 `vAll_weight/v43_90K_clean_MLE_6p2837/model.pt`，既有Dropbox壓縮檔尚未更新這份檔案。

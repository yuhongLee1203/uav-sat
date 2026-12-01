# TriScope 純模型預測版本

模型權重：[模型權重下載（Dropbox）](https://reurl.cc/nxQKNe)。下載並解壓後，依下方權重路徑設定使用。

本資料夾包含 TriScope 模型、資料清單、waypoint，以及完整的一鍵訓練流程。訓練及推論參數統一放在 `config.json`。

## 純模型預測流程

本資料夾包含純模型預測版本的完整程式。影像經過 MobileNetV3-Small、視覺投影、第一次 Mean Shift、GRU、Kalman，以及第二次 Mean Shift，得到最終位置。模型使用已知起點與預先提供的 waypoint，並在路徑中持續傳遞時序狀態。

Train／Test 分開的既有實驗結果約為 **6.33m MLE**。

## 另行提供的權重：訓練資料紀錄

`v43_90K_MLE_3p1893/model.pt` 採用上述**純模型預測流程**，既有結果為 **3.1893m MLE**。

這份權重的訓練資料包含原本55,423筆 Train，以及全部1,482筆評估觀測；後者重複取樣16次，權重亦依這批資料的評估分數選出。因此，3.1893m是資料曾參與訓練後的評估結果，並非獨立未見 Test 成績。

GitHub 不包含這份權重，需另外複製取得。下方一鍵指令使用附帶的 Train／Validation／Test 分割，從 ImageNet 初始化開始訓練；Test 不參與該流程的訓練或權重選擇。

## 新主機使用方式

主機需有 Linux、NVIDIA 驅動、可用的 CUDA GPU，以及 Python 3.8～3.10（含 `venv`）。第一次執行需連網安裝套件與下載 ImageNet 初始權重。先下載並解壓 Bearing-UAV-90K，保留原始的 `citya`、`cityb`、`cityc`、`cityd`、`city_rsi` 目錄。

取得程式碼：

```bash
git clone https://github.com/yuhongLee1203/uav-sat.git
cd uav-sat
```

下載好資料集後，只需執行這一個指令：

```bash
bash ver_code_only/run_all.sh --dataset-root /data/Bearing_UAV_90K --output /work/triscope_run --gpu 0
```

將 `/data/Bearing_UAV_90K` 換成實際資料集根目錄，`/work/triscope_run` 換成資料集以外的輸出目錄。`--gpu 0` 指定使用第 0 張 GPU。資料集必須完整，程式會核對附帶清單所需的影像及 SHA256；缺檔時會列出缺少項目，不會自動跳過影格。

指令會依序完成：

1. 自動建立 Python 虛擬環境並安裝固定套件。
2. 載入附帶的資料分割、完整訓練路徑、已知起點、waypoint、衛星候選中心及影像清單，將相對路徑對應至指定資料集。
3. 自動取得 MobileNetV3-Small 的 ImageNet 權重，初始化視覺投影與完整時序模組。
4. 訓練共享 backbone 尾端與視覺投影。
5. 離線建立空拍與衛星候選特徵快取。
6. 訓練完整時序模型，使用 Val 選擇 `best.pt`。
7. 自動執行完整 Val 與 Test，輸出指標表格及逐幀預測。

不需要舊主機的快取、手動建立 waypoint、手動裁切衛星圖，或準備任務模型 checkpoint。此入口從 ImageNet 初始化開始訓練，訓練與測試指標會按實際預測計算。

若流程中斷，重新執行同一指令即可略過已完成的階段；未完成的階段會重新執行。若修改程式、設定或資料清單，請使用新的輸出目錄。

## 已附帶的資料與 waypoint

`assets/dataset_manifest.json.gz` 包含完整的自訂資料清單，影像本體仍讀取下載的資料集：

| 用途 | 序列數 | 觀測數 | 評分觀測數 |
|---|---:|---:|---:|
| Train | 505 | 55,423 | 55,423 |
| Validation | 16 | 1,920 | 1,024 |
| Test | 8 | 1,482 | 1,482 |

另附 80,273 張視覺訓練影像的相對路徑與監督座標。Validation 的部分前文用於初始化及傳遞時序狀態，只對評分遮罩指定的影格計算指標。

每條序列均附有 `known_start`、完整 `waypoints`、有序影格清單、frame ID 與監督／評分座標。衛星候選也附有像素中心、公尺座標、地圖原點與比例尺度；一鍵流程直接使用這些資料，不依官方原始目錄重新猜測或切分路徑。

附帶 waypoint 是預先提供的靜態參考路線。推論使用已知起點與該參考路線；訓練使用標註座標監督，評估則在模型完成預測後計算定位誤差。

## 模型與影像處理

共享 MobileNetV3-Small 輸出 576 維特徵；空拍與衛星影像各經過 576→512→512 MLP。六個投影分支各輸出 128 維，串接後輸入 GRUCell(768,256)。位置修正、量測變異數、運動、航向四個 heads 分別輸出 2、2、4、1 維；前一步運動與航向組成 5 維 previous information。

定位依序執行第一次 Mean Shift、GRU 修正、Kalman 更新，以及以 Kalman 後驗位置為中心的第二次匹配與 Mean Shift。第一次由 6×6 網格選取 18 個前向候選，第二次使用完整 5×5 網格的 25 個候選。最終位置傳至下一步搜尋；GRU hidden state、Kalman posterior 與運動／航向資訊在同一路徑內持續傳遞，每條路徑開始時重新初始化。

衛星圖依附帶候選中心裁切 256×256；空拍圖讀取原檔。共享 backbone 統一轉為 224×224 並套用 ImageNet 正規化。視覺訓練完成後，離線建立兩類影像的特徵快取，時序訓練與評估讀取同一組快取。

## 訓練與驗證

視覺訓練為 2 個 epoch、batch size 32、學習率 1e-5；共享 backbone 從第 9 個 block 開始微調，保留 BN 統計。時序訓練固定視覺權重，最多 6 個 epoch、學習率 1e-6、TBPTT 長度 32。時序監督包含量測位置、Gaussian NLL、Kalman 後驗位置、最終 Mean Shift、位移、運動與航向損失。所有參數及權重見 `config.json`。

每個時序 epoch 後執行 Val，關閉梯度並按影格順序完成路徑。以各驗證組相對初始權重的 MLE 比值中最大者作為 checkpoint 選擇分數，改善時儲存 `best.pt`，並依設定執行 early stopping。上述一鍵訓練流程的 Test 不參與訓練或 checkpoint 選擇；另行提供之3.1893m權重的不同資料使用條件見前述說明。

## 輸出位置

所有產物位於 `--output` 指定目錄：

| 路徑 | 內容 |
|---|---|
| `status.json` | 目前階段與是否全部完成 |
| `stages/` | 各階段執行指令、日誌及完成紀錄 |
| `dataset_check.json` | 檔案核對與資料數量 |
| `manifest.json` | 自動對應至本機資料集的完整路徑與 waypoint |
| `initial.pt`、`visual.pt` | 初始化及視覺訓練權重 |
| `cache/` | 空拍與衛星特徵快取 |
| `train/best.pt` | Val 選出的模型權重 |
| `train/history.json` | 訓練與驗證紀錄 |
| `val/metrics.json`、`test/metrics.json` | 完整評估指標 |
| `val/per_frame.csv`、`test/per_frame.csv` | 每幀預測、標註座標與定位誤差 |
| `results.md` | Val／Test 的 LSR@3、LSR@15 與 MLE 表格 |

GitHub 僅包含程式、設定、資料清單與 waypoint，不包含原始影像、模型權重或特徵快取。

## 已保存權重的重測紀錄

[2026-12-01 完整重測表格](reproduction/20261201/RESULTS.md)。Train／Test 分開的本次權重結果為6.2837m；另附3.1893m權重的實際資料使用條件。

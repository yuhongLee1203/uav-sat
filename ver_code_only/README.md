# 訓練與推論操作手冊

這裡只有一套模型程式。以下直接用權重名稱區分訓練資料條件：

| 權重資料夾 | 訓練資料條件 | 完整 Test MLE | LSR@3 | LSR@15 |
|---|---|---:|---:|---:|
| `v43_90K_clean_MLE_6p2837` | Test 沒有參與訓練 | 6.28m | 21.46% | 95.34% |
| `v43_90K_MLE_3p1893` | Test 曾參與訓練 | 3.19m | 58.77% | 99.53% |

3.19m 這份權重後來已用過全部 1,482 筆 Test，不是只有少部分。推論時兩份權重都只讀影像、已知起點和靜態 waypoint；當前 GT 座標只在預測完成後算分數。

## 1. 新主機：下載、準備環境

```bash
git clone https://github.com/yuhongLee1203/uav-sat.git
cd uav-sat

python3.10 -m venv ver_code_only/.venv
ver_code_only/.venv/bin/python -m pip install -r ver_code_only/requirements.txt
export CUDA_VISIBLE_DEVICES=0
PY=ver_code_only/.venv/bin/python
```

需要 Linux、NVIDIA 驅動及 Python 3.8～3.10。實測為 RTX3090、PyTorch1.13.1、torchvision0.14.1、CUDA11.7。`CUDA_VISIBLE_DEVICES=0` 可改為5或6；下方指令的 `cuda` 對應你指定的卡。

下載 Bearing-UAV-90K、解壓至資料集根目錄，例如：

```text
/data/Bearing_UAV_90K/
  citya/
  cityb/
  cityc/
  cityd/
  city_rsi/
```

權重下載：[Dropbox](https://reurl.cc/nxQKNe)。權重放在專案外，例如 `/models/`：

```text
/models/v43_90K_clean_MLE_6p2837/model.pt
/models/v43_90K_clean_MLE_6p2837/reproduction_start.pt
/models/v43_90K_MLE_3p1893/model.pt
/models/v43_90K_MLE_3p1893/reproduction_start.pt
```

`model.pt` 用來重現表中成績；`reproduction_start.pt` 用來重跑這份權重最後一次微調。後者及6.28m權重是後來新整理的檔案，舊Dropbox壓縮檔可能沒有，需取得本機 `vAll_weight` 裡新增的檔案。不要用另一份權重替代。

## 2. 先準備資料清單，不用先跑完整訓練

```bash
$PY ver_code_only/manifest.py resolve \
  --dataset-root /data/Bearing_UAV_90K \
  --output /work/triscope_data
```

完成後先確認這兩個檔案存在：

```text
/work/triscope_data/manifest.json
/work/triscope_data/dataset_check.json
```

清單已附好影像、順序、座標、waypoint、已知起點和衛星候選中心。指令會把相對路徑對應到你的資料集，核對影像SHA256；缺檔會停止，不會跳過。

| 用途 | 序列數 | 順序讀取筆數 | 評分筆數 |
|---|---:|---:|---:|
| 時序 Train | 505 | 55,423 | 55,423 |
| Val | 16 | 1,920 | 1,024 |
| Test | 8 | 1,482 | 1,482 |

另有80,273張視覺訓練影像的清單。它和時序Train有重疊，不要把兩個數字加成不同影像總數。

## 3. 用已保存的權重重現成績

### `v43_90K_clean_MLE_6p2837`

```bash
$PY ver_code_only/prepare.py \
  --manifest /work/triscope_data/manifest.json \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --output /work/eval_6p28/cache --device cuda

$PY ver_code_only/test.py \
  --data-dir /work/eval_6p28/cache \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --output /work/eval_6p28/test --device cuda
```

### `v43_90K_MLE_3p1893`

```bash
$PY ver_code_only/prepare.py \
  --manifest /work/triscope_data/manifest.json \
  --checkpoint /models/v43_90K_MLE_3p1893/model.pt \
  --output /work/eval_3p19/cache --device cuda

$PY ver_code_only/test.py \
  --data-dir /work/eval_3p19/cache \
  --checkpoint /models/v43_90K_MLE_3p1893/model.pt \
  --output /work/eval_3p19/test --device cuda
```

每份權重各自建立快取，不能把兩者的快取混用。檢查 `test/metrics.json` 的 `N` 必須等於1482；詳細預測在 `test/per_frame.csv`。不要加 `--limit` 後把短段成績當成完整結果。

`prepare.py` 會一次裁切衛星候選、編碼空拍與衛星影像。時序訓練使用快取，不會每個epoch重跑backbone。快取與checkpoint的backbone SHA256不符時，要重新prepare。

## 4. 從頭跑完整訓練：Test不加入訓練

這個指令不需要任務checkpoint，會從ImageNet初始化開始：

```bash
bash ver_code_only/run_all.sh \
  --dataset-root /data/Bearing_UAV_90K \
  --output /work/train_from_imagenet --gpu 0
```

依序執行資料核對 → 初始化 → 視覺訓練 → 特徵快取 → 時序訓練 → Val → Test。

| 步驟 | 看哪個檔案確認 |
|---|---|
| 資料路徑與數量 | `dataset_check.json` |
| 視覺訓練完成 | `visual.pt`、`visual.pt.json` |
| 特徵快取完成 | `cache/feature_contract.json`、`train.pt`、`val.pt`、`test.pt` |
| 時序訓練紀錄 | `train/history.json` |
| 選出的模型 | `train/best.pt` |
| 完整Test成績 | `test/metrics.json`、`test/per_frame.csv` |
| 當前進度、錯誤 | `status.json`、`stages/*.log`、`failure.json` |

重新執行同一指令會略過完成的階段；尚未完成的階段會重新開始，不是自動從中斷的batch續訓。改設定後請用新的輸出目錄。

這是新的完整訓練流程。6.28m與3.19m的保存權重經過先前多輪微調，不能保證只跑這個指令就得到完全相同的小數；要核對保存權重，用第3節；要重跑最後微調，用第6節。

## 5. 要調模型或訓練，先確認改哪裡才會生效

| 你正在執行的指令 | 設定來源 | 不要改錯的地方 |
|---|---|---|
| `run_all.sh`／`train.py` | `ver_code_only/config.json` | 修改後用新output重新訓練 |
| `train_recorded.py` | 保存的訓練紀錄；可用 `--settings` 覆寫 | 這個入口不讀全域config.json |
| `test.py` | 載入checkpoint內的 `cfg` 和 `temperatures` | 改config.json不會改掉已保存權重的測試設定 |
| 改輸入影像、路徑或waypoint | 資料清單，見第7節 | 改清單後重新prepare；不要沿用舊route快取 |
| 改backbone權重、crop或前處理 | 對應程式及checkpoint | query和satellite快取都要重建 |

### 從頭訓練：修改 `config.json`

| 參數 | 目前值 | 改變什麼 |
|---|---:|---|
| `backbone_epochs` | 2 | 視覺訓練輪數 |
| `backbone_batch` | 32 | 視覺訓練batch；顯存不足先降低這個 |
| `backbone_lr`／`visual_lr` | 1e-5 | backbone及視覺MLP學習率 |
| `backbone_first_trainable_block` | 9 | 從哪個現有MobileNet block開始更新 |
| `temporal_epochs` | 6 | 時序訓練最多輪數 |
| `temporal_lr` | 1e-6 | 時序模型學習率 |
| `tbptt` | 32 | 幾步累積一次反向傳播；顯存不足可降低 |
| `gradient_clip` | 1 | 梯度norm裁切 |
| `weight_decay` | 0.001 | AdamW weight decay |
| `early_stop_min_epochs`／`early_stop_patience` | 3／3 | 開始允許early stop的輪數／等待輪數 |
| `posterior_loss_weight` | 3 | Kalman posterior位置loss權重 |
| `final_ms_loss_weight` | 1 | 最後MS位置loss權重 |
| `nll_weight` | 0.05 | 量測變異數NLL權重 |

例如要多跑時序epoch並降低LR，修改 `temporal_epochs`、`temporal_lr`，然後用新的 `/work/train_lr5e7` 執行第4節指令。不要只改檔案再對舊 `best.pt` 執行test，以為模型已重新學習。

其他保存在模型中的推論參數包括 `bandwidth=0.55`、`final_bandwidth=0.5`、`final_temperature=0.07`、`corridor_m=60`、`route_lookahead_m=12`、`qscale=1`、`variance_scale=7.2044377771361425`。MS bandwidth是在候選正規化座標中使用，不是公尺。一般完整模型的第二次網格固定5×5；網格大小比較使用另外的論文實驗程式，並不是改一個無效的config欄位。

## 6. 重跑保存權重最後微調，或以同一來源調參

兩份 `reproduction_start.pt` 都是最後微調前的起點，不是ImageNet初始化。

| 微調來源 | `clean`：6.28m條件 | `test-trained`：3.19m條件 |
|---|---|---|
| 訓練資料 | 55,423筆Train | Train + Test重複16次，共79,135筆 |
| 預設重跑epoch | 4；保存快照選到第2輪 | 固定重跑保存快照之前3輪 |
| 時序LR | 1e-7 | 3e-6 |
| Variance head LR | 1e-7 | 1e-6 |
| 視覺MLP | 不更新 | 以3e-6更新UAV和satellite MLP |
| Backbone | 固定 | 固定 |
| TBPTT／clip | 32／1 | 32／1 |
| 候選外位置recovery loss | 0 | 1 |
| 額外正候選CE loss | 0 | 0.1 |
| 權重選擇 | 非Test Val | 用過的Test資料之fitting分數 |

先用該份 `reproduction_start.pt` 執行prepare，再訓練。以下以6.28m條件為例：

```bash
$PY ver_code_only/prepare.py \
  --manifest /work/triscope_data/manifest.json \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/reproduction_start.pt \
  --output /work/retrain_6p28/cache --device cuda

$PY ver_code_only/train_recorded.py \
  --version clean \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/reproduction_start.pt \
  --data-dir /work/retrain_6p28/cache \
  --output /work/retrain_6p28/train --device cuda
```

3.19m條件同樣執行這兩步，將權重資料夾換成 `v43_90K_MLE_3p1893`、output換成 `/work/retrain_3p19`，訓練命令改為 `--version test-trained`。結束會自動評估完整Test，輸出 `test_metrics.json` 和 `test_per_frame.csv`。

### 不改程式，另外開一組調參實驗

建立 `/work/lr_test.json`：

```json
{
  "epochs": 4,
  "cfg": {"tbptt": 32, "posterior_loss_weight": 1.0},
  "spec": {"lr": 5e-7, "projector_lr": 5e-7, "variance_lr": 1e-7}
}
```

```bash
$PY ver_code_only/train_recorded.py \
  --version clean \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/reproduction_start.pt \
  --data-dir /work/retrain_6p28/cache \
  --settings /work/lr_test.json \
  --output /work/lr_test/train --device cuda
```

`cfg`改loss、搜尋或時序參數；`spec`改各參數群組的LR；`epochs`改輪數。`temperatures`可填城市溫度，例如 `{"citya":0.05}`。未知參數名稱會報錯，不會靜默忽略。沒給 `--settings` 時會嚴格核對原始起點SHA256；有給時可用另一份已訓練checkpoint作新實驗，但要重新用該checkpoint prepare。新實驗不是原快照的精確重跑。

檢查 `training_settings.json` 和 `data_usage.json`，確認你改的值真的被讀入；再看 `history.json` 及 `selected_epoch`，不要只看最後一行loss。

## 7. 新增或修改實際輸入資料

### 匯出可編輯清單

```bash
$PY ver_code_only/manifest.py export --output /work/my_manifest.json
```

不要直接修改 `.pt` 特徵檔。修改這份JSON或用下方指令加入路徑，完成後重新prepare。

### 加入新的Train路徑

準備 `/work/new_route.csv`，依實際時間順序排列：

```csv
image,x,y,frame_id
citya/new_route/000001.jpg,10.0,20.0,0
citya/new_route/000002.jpg,13.0,21.0,1
```

- `image` 是資料集根目錄內的相對路徑。
- `x,y` 必須與該城市地圖使用同一套公尺座標，不是經緯度。
- `frame_id` 嚴格遞增。不要把不同路線的尾端與起點當成相鄰移動。
- 另外準備 `/work/new_waypoints.json`，內容為按順序行經的固定點，例如 `[[10,20],[25,30],[40,25]]`；轉彎點應保留。

```bash
$PY ver_code_only/manifest.py add-train \
  --input /work/my_manifest.json --output /work/my_manifest_added.json \
  --dataset-root /data/Bearing_UAV_90K \
  --city citya --name citya/new_train_route \
  --csv /work/new_route.csv --waypoints /work/new_waypoints.json
```

這會加入時序Train及視覺訓練清單，更新數量與影像SHA256；原Test保留。新增影像若與Test或Val評分影格內容重疊會停止。

使用新增資料從頭訓練：

```bash
bash ver_code_only/run_all.sh \
  --dataset-root /data/Bearing_UAV_90K \
  --manifest-file /work/my_manifest_added.json \
  --output /work/train_added_route --gpu 0
```

若只要用已有checkpoint繼續時序訓練，先用 `manifest.py resolve --manifest-file ...` 對應新清單，再用該checkpoint執行prepare，最後執行第6節的訓練入口。固定輸出：`dataset_check.json`應顯示新增後的數量，快取裡的Train也必須增加；不是只把影像複製進資料夾就自動被模型讀取。

### 改路線、waypoint或影格順序時

修改清單中該序列的 `observations`、`known_start`、`waypoints`；新增影格優先用上面的add-train指令維護SHA256。更動後用新output重建快取。單純改檔案排序或資料夾名稱，不會改掉既有 `.pt` 中的序列。

地圖候選的 `centers_pixels`、`centers_xy`、`mpp` 要一起保持一致；不要只修改公尺座標。若替換地圖或調整裁切尺度，要重新建立衛星和query快取，不能拿舊gallery配新地圖。

| 想改的影像處理 | 改哪裡 | 改完要做什麼 |
|---|---|---|
| 衛星patch大小 | `data.py` → `GalleryImages.crop_px`，目前256pixel | 重建query／satellite快取，以新output訓練 |
| Backbone輸入resize | `model.py` → `FrozenBackbone.forward`，目前224×224 | 視為新前處理實驗，重新訓練與建庫 |
| 地圖每pixel公尺數 | manifest的 `maps[city].mpp`，目前0.25 | 同步像素與公尺候選中心，重新prepare |
| prepare顯存／讀檔平行數 | `prepare.py --batch-size 16 --workers 4`等CLI參數 | 不改模型或資料座標，只影響建庫執行方式 |

只想核對6.28m／3.19m時保持這些前處理不變。

## 8. Test如何加入訓練；如何只取一部分

目前3.19m快照的實際最後一輪是：

```text
55,423筆原Train
+ 8條完整Test路徑 × 每輪重複16次
= 55,423 + 1,482×16 = 79,135筆／epoch
序列項目 = 505 + 8×16 = 633
```

`train_recorded.py` 載入原始Train和Test後，在記憶體建立 `training_exposure_all_test_01` 這類訓練序列：保留原影像、標註、順序、起點、waypoint，將 `training_label_mask`設為True，再重複加入訓練清單。不複製16份影像、不覆寫原 `test.pt`。

每次處理一條序列均重置狀態，序列內不打亂。Test影格在這個訓練流程中真的產生位置、NLL、運動和最終位置loss，並執行反向傳播。評估仍跑完整8條路徑、1,482筆，不只評選中的部分。

### 只選部分Test路徑作新的訓練實驗

建立 `/work/replay_subset.json`：

```json
{
  "epochs": 3,
  "replay_repetitions": 4,
  "replay_routes": ["citya/test_01", "cityb/test_01"]
}
```

以**沒有Test訓練歷史的6.28m模型**作新起點，先用其 `model.pt` 執行prepare，再跑：

```bash
$PY ver_code_only/train_recorded.py \
  --version test-trained \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --data-dir /work/eval_6p28/cache \
  --settings /work/replay_subset.json \
  --output /work/replay_subset/train --device cuda
```

這會只新增兩條指定路徑，各重複4次；仍測完整Test。若從3.19m模型開始，它以前已用過全部Test，不能因為這一輪只選兩條就改稱只有兩條參與過訓練。

目前入口以完整路徑為選取單位，沒有提供「只拿任意幾個散落frame」的設定；這樣可保留相鄰步長與時序狀態。若要設計逐幀label mask，需要另外修改loss對相鄰標註的處理，不要只刪掉中間幀後把剩餘兩幀當成原本相鄰資料。

3.19m快照的來源已先做過微調，保存的是最後階段第3輪；訓練接觸資料的fitting分數也用於選權重。這和只用Val選權重的6.28m流程不同，詳情存於 `assets/training_records/test-trained.json`，不必從檔名猜測。

## 9. 成績、紀錄及常見問題

- [四組保存權重的完整測試表](reproduction/20261201/RESULTS.md)。
- [6.28m權重：六張論文表格](reproduction/paper_tables_20261201/訓練測試分開_六項實驗.md)。
- [測試資料參與訓練：完整12張表](reproduction/碩士論文完整實驗_20261201/測試資料參與訓練_完整實驗表格.md)。
- `assets/training_records/`保存來源權重參數、SHA256、資料清單摘要與歷史成績索引；日常操作以本文件命令為主，不必先讀這些歷史資料。

每次實驗至少保留 `data_usage.json`／`split_audit.json`、實際settings、checkpoint、history、metrics及per-frame CSV。`N=1482`才是本批完整Test。MLE是全部影格L2誤差的平均；LSR@3／15是誤差≤3／15m的百分比，不先平均城市。

| 問題 | 先處理什麼 |
|---|---|
| 改了config但test不變 | test讀checkpoint的設定，需用修改後設定重新訓練／保存模型 |
| 加了影像但Train數量沒變 | 更新manifest並重新prepare，不是只複製影像 |
| backbone hash不符 | 用當前checkpoint重建兩類快取 |
| output已有不同設定 | 換新output，不混用舊階段完成紀錄 |
| 顯存不足 | 視覺訓練降batch；時序訓練降TBPTT；prepare可降`--batch-size` |
| 只想先驗證能不能跑 | 第6節訓練命令加`--smoke`並用獨立output；不作正式成績 |

共同程式已用兩份保存權重跑完整1482筆，仍重現6.283674m與3.189278m；最後微調入口也做過短段前向、反向、存檔和評估檢查。這不表示已再次完成整套從ImageNet開始的長時間重訓。

## 碩士論文完整成績與Ablation Study

不需要到資料夾翻找，直接點下面的結果：

| 模型訓練條件 | 完整實驗數據 |
|---|---|
| Test未加入訓練，MLE 6.28m | [12張表，含所有消融](reproduction/碩士論文完整實驗_20261201/訓練測試分開_完整實驗表格.md) |
| Test曾加入訓練，MLE 3.19m | [12張表，含所有消融](reproduction/碩士論文完整實驗_20261201/測試資料參與訓練_完整實驗表格.md) |

[表格目錄、原始預測與執行指令](reproduction/碩士論文完整實驗_20261201/README.md)。

[論文12張表的完成核對與原始數據](reproduction/碩士論文完整實驗_20261201/表格完成狀態.md)（含逐筆IT紀錄）。

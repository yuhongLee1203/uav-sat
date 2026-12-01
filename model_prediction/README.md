# model_prediction：模型預測使用手冊

本資料夾包含由模型輸出定位結果的訓練、驗證與測試程式。預測使用影像、已知起點和固定waypoint；逐幀標註座標在輸出後用來計算誤差。權重是否使用過Test訓練，依下方表格分別說明。

第一次使用請先決定你要做什麼，再照對應步驟操作。以下指令都在 `uav-sat` 專案根目錄執行。

| 我現在想做什麼 | 照哪裡做 | 完成後會拿到什麼 |
|---|---|---|
| 看最新這輪重訓有沒有改善 | **[本輪重訓結果與完整消融](reproduction/架構修正重訓_20261201/本輪重訓與消融結果.md)** | 最新訓練與21組消融 |
| 先看目前成績、比較兩份權重 | [模型成績與消融比較](reproduction/碩士論文完整實驗_20261201/模型成績與消融比較.md) | 同一份檔案中的所有表格與消融，不用分開找 |
| 用下載好的模型跑完整Test | [第1節](#setup) → [第2節](#data) → [第3節](#saved-test) | `metrics.json`、每幀預測 `per_frame.csv` |
| 從頭訓練自己的模型 | [第1節](#setup) → [第4節](#full-training) | 自動完成資料準備、訓練、Val、Test及 `best.pt` |
| 用已有模型繼續訓練或調學習率 | [第6節](#finetune) | 新的checkpoint、訓練紀錄、完整Test成績 |
| 加入新的訓練影像、路線或waypoint | [第7節](#change-data) | 新資料清單，再重新準備快取和訓練 |
| 不知道哪個參數要改哪裡 | [第5節](#settings) | 每種執行方式真正會讀取的設定檔 |
| 想查看進度、重跑或處理錯誤 | [第9節](#outputs) | 輸出檔位置及問題對照表 |

## 先把三種路徑分清楚

下面的路徑只是範例，請換成你主機上的實際位置；同一個流程內要保持一致。

| 路徑 | 放什麼 | 誰準備 |
|---|---|---|
| `/data/Bearing_UAV_90K` | 解壓後的原始影像及地圖 | 你下載資料集；程式核對檔案，不修改原始資料 |
| `/models/` | 解壓後的FieldAnchor權重資料夾 | 你下載權重；只重訓新模型時不需要先有任務權重 |
| `/work/` | 快取、訓練紀錄、新權重、測試結果 | 你指定位置，程式建立子目錄；需有寫入權限及足夠空間 |

每次新實驗用新的輸出資料夾，例如 `/work/train_lr5e7`。資料集放原處，不需要為每個實驗再複製一份。換一個終端機後，重新執行 `cd uav-sat`、`PY=model_prediction/.venv/bin/python`；要手動指定GPU時也重新設定 `CUDA_VISIBLE_DEVICES`。

這裡使用同一套模型程式；兩份保存權重的訓練資料條件如下。

| 權重資料夾 | 訓練資料條件 | 完整 Test MLE | LSR@3 | LSR@15 |
|---|---|---:|---:|---:|
| `v43_90K_clean_MLE_6p2837` | Test 沒有參與訓練 | 6.28m | 21.46% | 95.34% |
| `v43_90K_MLE_3p1893` | Test 曾參與訓練 | 3.19m | 58.77% | 99.53% |

3.19m 這份權重後來已用過全部 1,482 筆 Test，不是只有少部分。推論時兩份權重都只讀影像、已知起點和靜態 waypoint；當前 標註座標只在預測完成後算分數。

<a id="setup"></a>
## 1. 新主機：下載、準備環境

```bash
git clone https://github.com/yuhongLee1203/uav-sat.git
cd uav-sat

python3.10 -m venv model_prediction/.venv
model_prediction/.venv/bin/python -m pip install -r model_prediction/requirements.txt
export CUDA_VISIBLE_DEVICES=0
PY=model_prediction/.venv/bin/python
```

需要 Linux、NVIDIA 驅動及 Python 3.8～3.10。實測為 RTX3090、PyTorch1.13.1、torchvision0.14.1、CUDA11.7。`CUDA_VISIBLE_DEVICES=0` 可改為你要使用的實體卡號；下方手動執行指令中的 `--device cuda` 就會用那張卡。一個程序使用一張卡；這份手冊沒有要求你使用多卡。

安裝完成先確認：

```bash
$PY -c 'import torch; print("PyTorch:", torch.__version__); print("CUDA可用:", torch.cuda.is_available()); print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "未找到")'
```

看到 `CUDA可用: True` 及預期的GPU名稱，再繼續準備快取或訓練。若主機只有Python3.8或3.9，把建立venv那行的 `python3.10`換成已安裝的版本；其餘指令相同。

資料集從[Bearing-UAV-90K下載頁](https://huggingface.co/datasets/HaoyZhou/bearinguav/tree/main)取得（[作者專案](https://github.com/liukejia121/bearinguav)提供的來源），解壓後保留原始檔名與目錄。`--dataset-root`要指向**直接包含citya～cityd與city_rsi的那一層**，例如：

```text
/data/Bearing_UAV_90K/
  citya/
  cityb/
  cityc/
  cityd/
  city_rsi/
```

權重下載：[Dropbox](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。權重放在專案外，例如 `/models/`：

```text
/models/v43_90K_clean_MLE_6p2837/model.pt
/models/v43_90K_clean_MLE_6p2837/reproduction_start.pt
/models/v43_90K_MLE_3p1893/model.pt
/models/v43_90K_MLE_3p1893/reproduction_start.pt
```

權重壓縮檔解壓後，先確認實際路徑能找到上面對應的檔案；只測試時使用 `model.pt`，不需要 `reproduction_start.pt`。缺少所需檔案時先補齊，不要用另一份權重頂替。

`model.pt` 用來重現表中成績；`reproduction_start.pt` 用來重跑這份權重最後一次微調。請依要執行的步驟，確認下載資料夾內包含對應檔案。

<a id="data"></a>
## 2. 先準備資料清單，不用先跑完整訓練

```bash
$PY model_prediction/manifest.py resolve \
  --dataset-root /data/Bearing_UAV_90K \
  --output /work/triscope_data
```

完成後先確認這兩個檔案存在：

```text
/work/triscope_data/manifest.json
/work/triscope_data/dataset_check.json
```

清單已附好影像、順序、座標、waypoint、已知起點和衛星候選中心，**使用原資料集時不需要手動重新標waypoint或重做55,423筆Train清單**。指令會把相對路徑對應到你的資料集，核對影像SHA256；缺檔會停止，不會跳過。

| 用途 | 序列數 | 順序讀取筆數 | 評分筆數 |
|---|---:|---:|---:|
| 時序 Train | 505 | 55,423 | 55,423 |
| Val | 16 | 1,920 | 1,024 |
| Test | 8 | 1,482 | 1,482 |

另有80,273張視覺訓練影像的清單。它和時序Train有重疊，不要把兩個數字加成不同影像總數。

<a id="saved-test"></a>
## 3. 用已保存的權重重現成績

### `v43_90K_clean_MLE_6p2837`

```bash
$PY model_prediction/prepare.py \
  --manifest /work/triscope_data/manifest.json \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --output /work/eval_6p28/cache --device cuda

$PY model_prediction/test.py \
  --data-dir /work/eval_6p28/cache \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --output /work/eval_6p28/test --device cuda
```

### `v43_90K_MLE_3p1893`

```bash
$PY model_prediction/prepare.py \
  --manifest /work/triscope_data/manifest.json \
  --checkpoint /models/v43_90K_MLE_3p1893/model.pt \
  --output /work/eval_3p19/cache --device cuda

$PY model_prediction/test.py \
  --data-dir /work/eval_3p19/cache \
  --checkpoint /models/v43_90K_MLE_3p1893/model.pt \
  --output /work/eval_3p19/test --device cuda
```

每份權重各自建立快取，不能把兩者的快取混用。檢查 `test/metrics.json` 的 `N` 必須等於1482；詳細預測在 `test/per_frame.csv`。不要加 `--limit` 後把短段成績當成完整結果。

如果同一權重的快取已完整建立，而且影像、地圖、waypoint和前處理都沒變，下次只執行 `test.py`，不用再次prepare。另一份權重即使有相同backbone，也先照獨立路徑準備，避免混用序列設定。

`prepare.py` 會一次裁切衛星候選、編碼空拍與衛星影像。時序訓練使用快取，不會每個epoch重跑backbone。快取與checkpoint的backbone SHA256不符時，要重新prepare。

<a id="full-training"></a>
## 4. 從頭跑完整訓練：Test不加入訓練

這個指令會自動建立環境並準備資料，不必先跑第2、3節，也不需要下載任務checkpoint。第一次初始化會下載MobileNet的ImageNet預訓練權重；**不需要下載ImageNet資料集**。若要下載套件與初始化權重，主機需能連外。

先確認 `/work` 是你有權限寫入的位置，再執行：

```bash
bash model_prediction/run_all.sh \
  --dataset-root /data/Bearing_UAV_90K \
  --output /work/train_from_imagenet --gpu 0
```

`--gpu 0`在這個入口指定實體GPU卡號；要用第5號卡就改為 `--gpu 5`。它會依序執行資料核對 → 初始化 → 視覺訓練 → 特徵快取 → 時序訓練 → Val → Test，最後在 `/work/train_from_imagenet/results.md`寫出成績。

如果你用SSH、希望關閉終端機後繼續跑，把同一命令改成：

```bash
mkdir -p /work
nohup bash model_prediction/run_all.sh \
  --dataset-root /data/Bearing_UAV_90K \
  --output /work/train_from_imagenet --gpu 0 \
  > /work/train_from_imagenet.log 2>&1 &
echo $! > /work/train_from_imagenet.pid
tail -f /work/train_from_imagenet.log
```

`tail -f`中按Ctrl+C只離開查看畫面；背景訓練繼續執行。`status.json`的 `stage=complete`且 `complete=true`，並且有完整 `test/metrics.json`，才代表整個流程結束。

| 步驟 | 看哪個檔案確認 |
|---|---|
| 資料路徑與數量 | `dataset_check.json` |
| 視覺訓練完成 | `visual.pt`、`visual.pt.json` |
| 特徵快取完成 | `cache/feature_contract.json`、`train.pt`、`val.pt`、`test.pt` |
| 時序訓練紀錄 | `train/history.json` |
| 選出的模型 | `train/best.pt` |
| 完整Test成績 | `test/metrics.json`、`test/per_frame.csv` |
| 當前進度、錯誤 | `status.json`、`stages/*.log`、`failure.json` |

要重測自己訓練出的模型，使用**該次訓練的cache與best.pt**：

```bash
$PY model_prediction/test.py \
  --data-dir /work/train_from_imagenet/cache \
  --checkpoint /work/train_from_imagenet/train/best.pt \
  --output /work/train_from_imagenet/test_again --device cuda
```

重新執行同一指令會略過完成的階段；尚未完成的階段會重新開始，不是自動從中斷的batch續訓。改設定後請用新的輸出目錄。

這是新的完整訓練流程。6.28m與3.19m的保存權重經過先前多輪微調，不能保證只跑這個指令就得到完全相同的小數；要核對保存權重，用第3節；要重跑最後微調，用第6節。

<a id="settings"></a>
## 5. 要調模型或訓練，先確認改哪裡才會生效

| 你正在執行的指令 | 設定來源 | 不要改錯的地方 |
|---|---|---|
| `run_all.sh`／`train.py` | `model_prediction/config.json` | 修改後用新output重新訓練 |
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

<a id="finetune"></a>
## 6. 重跑保存權重最後微調，或以同一來源調參

兩份 `reproduction_start.pt` 都是最後微調前的起點，不是ImageNet初始化。

| 微調來源 | Train／Test分開（6.28m） | Test參與訓練（3.19m） |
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
$PY model_prediction/prepare.py \
  --manifest /work/triscope_data/manifest.json \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/reproduction_start.pt \
  --output /work/retrain_6p28/cache --device cuda

$PY model_prediction/train_recorded.py \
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
$PY model_prediction/train_recorded.py \
  --version clean \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/reproduction_start.pt \
  --data-dir /work/retrain_6p28/cache \
  --settings /work/lr_test.json \
  --output /work/lr_test/train --device cuda
```

`cfg`改loss、搜尋或時序參數；`spec`改各參數群組的LR；`epochs`改輪數。`temperatures`可填城市溫度，例如 `{"citya":0.05}`。未知參數名稱會報錯，不會靜默忽略。沒給 `--settings` 時會嚴格核對原始起點SHA256；有給時可用另一份已訓練checkpoint作新實驗，但要重新用該checkpoint prepare。新實驗不是原快照的精確重跑。

要測試調參後的模型，將 `test.py --checkpoint`指向這次輸出的 `/work/lr_test/train/best.pt`，`--data-dir`用這次訓練實際使用的cache，另指定新output。`train_recorded.py`本身也會在訓練結束時輸出完整Test結果。

檢查 `training_settings.json` 和 `data_usage.json`，確認你改的值真的被讀入；再看 `history.json` 及 `selected_epoch`，不要只看最後一行loss。

<a id="change-data"></a>
## 7. 新增或修改實際輸入資料

### 匯出可編輯清單

```bash
$PY model_prediction/manifest.py export --output /work/my_manifest.json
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
- `frame_id` 嚴格遞增。不要把不同路線的尾端與起點當成相鄰移動。模型每次處理一筆觀測，運動量以m／觀測步表示；新序列的取樣間隔應一致，單純改frame_id不會自動改變Kalman時間間隔。
- 另外準備 `/work/new_waypoints.json`，內容為按順序行經的固定點，例如 `[[10,20],[25,30],[40,25]]`；轉彎點應保留。

```bash
$PY model_prediction/manifest.py add-train \
  --input /work/my_manifest.json --output /work/my_manifest_added.json \
  --dataset-root /data/Bearing_UAV_90K \
  --city citya --name citya/new_train_route \
  --csv /work/new_route.csv --waypoints /work/new_waypoints.json
```

這會加入時序Train及視覺訓練清單，更新數量與影像SHA256；原Test保留。新增影像若與Test或Val評分影格內容重疊會停止。

使用新增資料從頭訓練：

```bash
bash model_prediction/run_all.sh \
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

<a id="test-training"></a>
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
$PY model_prediction/train_recorded.py \
  --version test-trained \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --data-dir /work/eval_6p28/cache \
  --settings /work/replay_subset.json \
  --output /work/replay_subset/train --device cuda
```

這會只新增兩條指定路徑，各重複4次；仍測完整Test。若從3.19m模型開始，它以前已用過全部Test，不能因為這一輪只選兩條就改稱只有兩條參與過訓練。

目前入口以完整路徑為選取單位，沒有提供「只拿任意幾個散落frame」的設定；這樣可保留相鄰步長與時序狀態。若要設計逐幀label mask，需要另外修改loss對相鄰標註的處理，不要只刪掉中間幀後把剩餘兩幀當成原本相鄰資料。

3.19m快照的來源已先做過微調，保存的是最後階段第3輪；訓練接觸資料的fitting分數也用於選權重。這和只用Val選權重的6.28m流程不同，詳情存於 `assets/training_records/test-trained.json`，不必從檔名猜測。

<a id="outputs"></a>
## 9. 成績、紀錄及常見問題

**[直接看兩份權重的成績與Ablation Study合併表](reproduction/碩士論文完整實驗_20261201/模型成績與消融比較.md)**。依論文Table1–11整理，兩份結果在同一份檔案中比較；可點選表號跳到對應實驗。

另外需要查原始資料時：

- [四組保存權重的重測結果](reproduction/20261201/RESULTS.md)。
- [逐表完成狀態](reproduction/碩士論文完整實驗_20261201/表格完成狀態.md)。
- [逐筆IT、原始預測及核對紀錄](reproduction/碩士論文完整實驗_20261201/上傳前核對/README.md)。

### 結果檔怎麼看

| 你要知道什麼 | 看哪裡 | 檢查方式 |
|---|---|---|
| Test總成績 | `test/metrics.json`；最後微調則是 `train/test_metrics.json` | `N=1482`，再看 `MLE_m`、`LSR3_pct`、`LSR15_pct` |
| 每張影像預測哪裡 | `per_frame.csv`；最後微調是 `test_per_frame.csv` | 依 `route`、`frame_id`對應 `pred_x/pred_y`、`gt_x/gt_y`、`error_m` |
| 存下來的是哪輪 | `best.pt`內的 `selected_epoch`、訓練 `history.json` | `best.pt`是選出的模型；`latest.pt`是最後一輪，兩者可能不同 |
| 設定有沒有真的生效 | 最後微調的 `training_settings.json`；從頭訓練的各 `stages/*_command.json`與 `pipeline_contract.json` | 核對實際讀取設定及執行指令 |
| 資料數量與切分 | `dataset_check.json`、`cache/split_audit.json`、最後微調的 `data_usage.json` | 核對Train／Test數量與資料使用條件 |

每次實驗至少保留 `data_usage.json`／`split_audit.json`、實際settings、checkpoint、history、metrics及per-frame CSV。`N=1482`才是本批完整Test。MLE是全部影格L2誤差的平均；LSR@3／15是誤差≤3／15m的百分比，不先平均城市。

| 問題 | 先處理什麼 |
|---|---|
| 改了config但test不變 | test讀checkpoint的設定，需用修改後設定重新訓練／保存模型 |
| 加了影像但Train數量沒變 | 更新manifest並重新prepare，不是只複製影像 |
| backbone hash不符 | 用當前checkpoint重建兩類快取 |
| output已有不同設定 | 換新output，不混用舊階段完成紀錄 |
| 顯存不足 | 視覺訓練降batch；時序訓練降TBPTT；prepare可降`--batch-size` |
| 資料清單說缺檔 | `--dataset-root`應直接包含citya～cityd與city_rsi；再檢查missing_dataset_files.json，不要跳過缺失檔 |
| 新終端機出現找不到$PY或用錯環境 | 先cd到uav-sat，重新設定`PY=model_prediction/.venv/bin/python` |
| 初始化下載失敗 | 先確認網路與DNS；從頭訓練會抓MobileNet預訓練權重，使用保存checkpoint測試則不用另外下載它 |
| 中斷後想接著跑 | 從頭訓練重跑同命令可略過完整階段；未完成階段會重做。最後微調入口沒有自動batch續訓，另開output並明確選checkpoint |
| 只想先驗證能不能跑 | 第6節訓練命令加`--smoke`並用獨立output；不作正式成績 |

共同程式已用兩份保存權重跑完整1482筆，仍重現6.283674m與3.189278m；最後微調入口也做過短段前向、反向、存檔和評估檢查。這不表示已再次完成整套從ImageNet開始的長時間重訓。

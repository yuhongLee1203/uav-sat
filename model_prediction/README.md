# v43 模型定位：安裝、測試、訓練與實驗結果

目前這個資料夾是 **v43**，對應 **5.09m** 權重。模型使用影像、已知起點與固定參考路線預測位置，訓練影像與Test影像分開。資料清單、推論程式和下列表格都已更新為這次重測使用的設定。

**[查看全部實驗表格：主結果、消融與推論時間](../實驗結果.md)**

已下載過repo的主機，先在repo根目錄執行`git pull --ff-only`。更新後使用新的`--output`建立快取。程式會核對目前資料清單、3m waypoint、快取內容及權重版本；遇到舊資料會停止提示，不會繼續混用。

## 1．第一次使用，先準備什麼

需要Linux、NVIDIA GPU、可用的CUDA版PyTorch環境、Python 3.8～3.10，以及完整Bearing-UAV-90K影像資料集。

```bash
git clone https://github.com/yuhongLee1203/uav-sat.git
cd uav-sat
python3 -m venv model_prediction/.venv
source model_prediction/.venv/bin/activate
pip install -r model_prediction/requirements.txt
```

資料集根目錄應包含 `citya/`、`cityb/`、`cityc/`、`cityd/` 和 `city_rsi/`。程式會核對清單要求的影像內容，缺檔或內容不符就停止，不會默默跳過。

[權重下載位置（Dropbox）](https://www.dropbox.com/scl/fo/u9d7p8ckjpfq2my32jyp1/AOL_uLSuXPanwDsnKhRUBFo?rlkey=g0hmf3sik5tkpimzplkffobby&st=mp43btt9&dl=0)。GitHub不包含權重。

測試、消融和測速使用目前v43的 **`model.pt`**，放到`/work/weights/model.pt`即可。若要重跑第3節的6輪訓練，另外準備`reproduction_start.pt`，放在同一資料夾。

以下指令中的 `/data/Bearing_UAV_90K` 與 `/work/weights` 請換成你主機實際位置。`--output` 請放資料集外；不同權重／程式／清單使用不同輸出目錄。

## 2．只想確認保存權重的Test成績

一個指令會核對影像、建立衛星與空拍特徵快取，再依序跑完整8條Test路徑：

```bash
bash model_prediction/run_all.sh \
  --dataset-root /data/Bearing_UAV_90K \
  --checkpoint /work/weights/model.pt \
  --output /work/test_5p09 --gpu 0 --evaluate-only
```

完成後查看：

- `/work/test_5p09/test/metrics.json`：MLE、LSR@3、LSR@15、觀測數。
- `/work/test_5p09/test/per_frame.csv`：每幀預測與評分座標、誤差及各階段輸出。
- `/work/test_5p09/finished.json`：流程完成狀態。
- 每個步驟的 `.log`：遇到錯誤先查這裡。

已建立好同權重快取，之後只重測：

```bash
CUDA_VISIBLE_DEVICES=0 python model_prediction/test.py \
  --checkpoint /work/weights/model.pt \
  --data-dir /work/test_5p09/cache --output /work/test_5p09_again
```

精度使用完整1,482筆，不加 `--limit`。`--limit`只供短段排錯。

## 3．重跑這份權重最後6輪的訓練與Test

使用權重包中的 `reproduction_start.pt`：

```bash
bash model_prediction/run_all.sh \
  --dataset-root /data/Bearing_UAV_90K \
  --checkpoint /work/weights/reproduction_start.pt \
  --output /work/train_5p09 --gpu 0
```

流程依序為：核對資料 → 建立一次性特徵快取 → 6輪完整時序續訓 → 測試第6輪 `latest.pt`。MobileNet backbone固定；既有空拍／衛星視覺投影與GRU各heads依設定聯合訓練。每輪更新會持續保留，不因Validation下降而回退模型或重置optimizer。

這是從附帶起始權重重跑最後6輪，不是從隨機權重重新訓練整段歷史。5.09m是固定最後一輪的Test結果；`best.pt`另外保存非Test Validation最佳結果，不能把它與`latest.pt`混用。本次發布版本是在看過Test成績後指定，不稱作全程未觀察Test的模型選擇。

| 輸出 | 用途 |
|---|---|
| `train/latest.pt` | 固定最後一輪模型，本次5.09m對應此策略 |
| `train/best.pt` | 非Test Validation最佳，不保證與latest相同 |
| `train/resume.pt` | 包含optimizer狀態的保存檔 |
| `train/history.json` | 每輪訓練loss與Validation結果 |
| `train/train_order_epoch_*.json` | 每輪實際訓練片段順序 |
| `test/metrics.json`、`test/per_frame.csv` | 完整Test結果 |

只確認訓練流程能執行，可先用已準備的cache跑短段：

```bash
CUDA_VISIBLE_DEVICES=0 python model_prediction/train.py \
  --data-dir /work/train_5p09/cache \
  --checkpoint /work/weights/reproduction_start.pt \
  --output /work/train_smoke --smoke
```

這個短測試不產生正式完整訓練成績。

<a id="data-protocol"></a>

## 4．訓練資料、waypoint與狀態怎麼處理

| 用途 | 片段／路徑數 | 輸入觀測 | 計分觀測 |
|---|---:|---:|---:|
| Train | 229 | 58,278 | 訓練監督用 |
| Validation | 16 | 1,920 | 1,024 |
| Test | 8 | 1,482 | 1,482 |

每城原本一條重組長路徑，依序切成最多256幀的連續、不重疊訓練片段；片段內不打亂，城市之間輪流處理，每輪輪換開始城市。每段開始重設GRU hidden、Kalman、5維previous information與位置原點。

**229段Train的`waypoints`全部已做3m RDP簡化，共25,723個waypoint；16段Validation共765個waypoint**，不是把每張圖片的位置直接當waypoint。`train_waypoint_frame_indices`記錄保留點對應的原片段索引。`path_reference_points`另外保存原長路線幾何，供建立衛星候選走廊；它不是片段的有序waypoint清單。Validation也使用3m簡化；Test保留當次實測的原靜態參考點，不重新從Test逐幀位置生成參考。

Validation的1,920筆包含暖機context，有效評分1,024筆；其中有重複評估的相同影像，所以不是1,024張獨立影像。Train／有效Validation／Test影像內容SHA256交集均為0。完整Test共1,482張影像。

模型推論保留GRU、傳統Kalman、Kalman posterior引導的第二次5×5 Mean Shift；5維previous information由4個motion量與1個heading量構成。參考路線依預測位置推進，不使用逐幀評分座標設定搜尋中心，沒有輸出最高速度裁切，也沒有路途中標註位置重置。

## 5．要調整時改哪裡

主要改 [`config.json`](config.json)，不要直接改cache的`.pt`。

| 想調什麼 | 設定 |
|---|---|
| 訓練輪數 | `temporal_epochs`，本次6 |
| 時序／heads學習率 | `temporal_lr`，本次3e-6 |
| variance head學習率 | `variance_lr`，本次3e-7 |
| 空拍／衛星MLP學習率 | `joint_visual_lr`，本次1e-6 |
| 截斷反向傳播長度 | `tbptt`，本次32 |
| 位置／posterior／final監督 | `posterior_loss_weight`、`final_ms_loss_weight`、`coordinate_objective` |
| motion／heading直接監督 | `motion_head_loss_weight`、`heading_loss_weight`、`identifiable_motion_weight` |
| 第一次／第二次MS頻寬 | `bandwidth=1.4`、`final_bandwidth=1.1` |
| 第二次cosine softmax溫度 | `final_temperature=0.07` |
| 各城市第一次溫度 | `temperatures`，訓練時讀取；測試使用權重中保存的值 |
| 傳統Kalman Q尺度 | `qscale`，本次1 |
| 路線前視距離 | `route_lookahead_m=8` |

改config影響之後訓練；測試既有權重使用該權重內保存的`cfg`，不會因手改外部config而偷偷變更。若只想測設定差異，使用下節消融程式。改影像／參考點／裁切位置／backbone後必須重建cache；只改時序訓練學習率不必重新編碼影像。

衛星patch為256×256像素，空拍圖保持原圖讀入，兩者在共享backbone前依同一流程轉為224×224。衛星候選特徵在訓練前編碼一次，不會每個epoch重複裁切、跑backbone；視覺MLP更新時會重新產生投影描述值。

## 6．自己重跑所有消融

```bash
CUDA_VISIBLE_DEVICES=0 python model_prediction/ablation.py \
  --checkpoint /work/weights/model.pt \
  --data-dir /work/test_5p09/cache \
  --output /work/ablation_5p09
```

總共36組完整路徑推論，整理成[完整實驗表格](../實驗結果.md)。精度消融保存`metrics.json`與`per_frame.csv`。推論時間使用下列指令測量。

```bash
CUDA_VISIBLE_DEVICES=0 python model_prediction/benchmark.py \
  --checkpoint /work/weights/model.pt \
  --data-dir /work/test_5p09/cache \
  --output /work/timing_5p09 --mode jpeg --repeat 2
```

預設測全部36組，每組完整1,482筆、重複兩輪；FP32、CPU兩執行緒。計時包含讀圖、前處理、空拍backbone、定位與狀態傳遞，直到CPU取得最終XY；衛星特徵離線建立，模型載入與CSV寫檔不計入。

四張卡平行時，使用不同的output目錄，分別設定`--shard 0 --shards 4`至`--shard 3 --shards 4`，每個程序設定各自的`CUDA_VISIBLE_DEVICES`。

輸入1／2／3幀表是相同權重的推論視窗測試；沒有把它寫成三個分別重新訓練的模型。其他城市資料集與KoSim不混入本份90K表格。

## 7．檔案對應

- `pipeline.py`、`run_all.sh`：一個指令串接資料、續訓與測試。
- `assets/dataset_manifest.json.gz`：實際影像、片段順序、座標與參考清單。
- `manifest.py`：匯出目前資料清單、核對影像並對應資料集路徑。
- `data.py`、`prepare.py`：圖像前處理與一次性特徵快取。
- `model.py`：backbone、視覺投影、時序模型、傳統Kalman與MS。
- `engine.py`、`ordered_reference.py`：逐步定位與靜態參考路線推進。
- `head_targets.py`：Train motion／heading監督目標。
- `train.py`：最後6輪連續續訓。
- `runtime.py`、`test.py`、`validate.py`：載入權重、完整路徑推論與計分。
- `ablation.py`：同權重精度消融。
- `benchmark.py`：完整影像輸入到CPU座標的IT與分段profile。
- `assets/training_records/`：本次訓練設定、歷程與資料核對紀錄。

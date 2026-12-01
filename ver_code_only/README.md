# TriScope 純模型預測版本：訓練、推論與復現手冊

這份文件給第一次接手的人使用。內容分成兩種**訓練資料條件**，兩者使用相同的 MobileNet → 視覺投影 → 第一次 Mean Shift → GRU → Kalman → 第二次 Mean Shift 架構：

- **版本 A：Train／Test 分開。** Test 不參與訓練；目前整理出的指定權重，完整 Test 的 MLE 為 **6.28m**。
- **版本 B：Test 曾參與訓練。** 目前整理出的指定權重，完整 1,482 筆的 MLE 為 **3.19m**。這份權重後來已使用全部 1,482 筆 Test 訓練，不是只有少部分；最終成績是訓練接觸過這批資料後的成績。

先分清楚兩件事：**測試時輸入 GT 座標**，和**某些 Test 影像及標註以前參與過訓練**。這裡兩份 v43 權重在推論時都不讀當前或未來影格的 GT 座標；版本 B 則確實用過 Test 資料做訓練。兩者都使用已知起點及預先提供的靜態 waypoint 路線。

## 1. 已完成的完整路徑重測

以下為 2026-12-01 使用保存權重重新推論的結果。MLE、LSR 都由最終預測座標和 GT 的 L2 距離重算，沒有手動調整座標或誤差。

| 模型／權重 | 測試資料 | 筆數 | MLE (m) ↓ | LSR@3 (%) ↑ | LSR@15 (%) ↑ |
|---|---|---:|---:|---:|---:|
| v43 版本 A：Train／Test 分開 | Bearing-UAV-90K，8 條 Test | 1,482 | 6.28 | 21.46 | 95.34 |
| v43 版本 B：Test 曾參與訓練 | Bearing-UAV-90K，同 8 條路徑 | 1,482 | 3.19 | 58.77 | 99.53 |
| v39_otherdata | Bearing-UAV-90K，8 條 Test | 1,482 | 3.76 | 41.90 | 100.00 |
| v39_DirectFinalMS | 嘉義，Train A、Test B+C | 3,534 | 1.69 | 86.56 | 100.00 |

兩個 v39 版本保留原本的逐幀 GT 衍生參考與運動限制，與本資料夾的純模型預測條件不同。學弟如果要重跑 v43，使用本資料夾即可，不要把 v39 的權重或參考建立流程混進來。

- [四組權重的完整重測、分路徑與逐幀結果](reproduction/20261201/RESULTS.md)
- [兩份 v43 權重的論文表格實驗](reproduction/)：完成後由背景流程更新，含模組消融、階段精度、搜尋中心、影格視窗與 lattice。
- `assets/training_records/`：從兩份指定權重內直接匯出的參數、來源權重 SHA256、資料數量及選擇紀錄。
- `assets/training_records/historical_v43_results.csv`：掃描現存完整 1,482 筆結果建立的歷史成績索引。不同資料條件、checkpoint 選擇規則不能混在一起排名；沒有記錄的欄位留空。

顯示表格保留兩位小數；JSON、CSV 保留原始精度。先前 README 寫的 6.33m 是先前實驗的概略成績，本次指定權重的實測原值為 6.2836743294m。

## 2. 先決定要做哪一件事

| 要做的事 | 使用流程 | 是否需要任務權重 |
|---|---|---|
| 新主機從 ImageNet 初始化開始跑完資料處理、訓練、Val、Test | 第 5 節的一鍵流程，版本 A | 不需要，程式下載 ImageNet 初始權重 |
| 核對既有 6.28m／3.19m 權重的推論結果 | 第 6 節 | 需要對應 `model.pt` |
| 重跑這兩份既有權重最後一次微調的訓練歷程 | 第 7、8 節 | 需要對應 `reproduction_start.pt` |

新主機一鍵從頭訓練的固定流程，和保存權重先前經過多輪微調的歷程，不是同一次執行。不能把「一鍵程式跑完」直接當成已重現指定的 6.28m 或 3.19m；要看新跑出的 `test/metrics.json`。保存權重則已用 GitHub 程式重新推論核對過。

## 3. 環境、下載與目錄

實測環境為 Linux、RTX 3090、Python 3.8、PyTorch 1.13.1、torchvision 0.14.1、CUDA 11.7。`requirements.txt` 固定：

| 套件 | 版本 |
|---|---|
| torch | 1.13.1 |
| torchvision | 0.14.1 |
| numpy | 1.24.4 |
| scipy | 1.10.1 |
| Pillow | 9.2.0 |

一鍵腳本接受 Python 3.8～3.10，並自行建立 `ver_code_only/.venv`。主機仍需先有 NVIDIA 驅動與可用 GPU。第一次執行要連網安裝套件及下載 ImageNet 權重。

```bash
git clone https://github.com/yuhongLee1203/uav-sat.git
cd uav-sat
```

下載並解壓 Bearing-UAV-90K，資料根目錄需保留：

```text
/data/Bearing_UAV_90K/
  citya/
  cityb/
  cityc/
  cityd/
  city_rsi/
```

不必把資料集複製到 GitHub 專案內。程式依附帶清單讀取影像，輸出目錄請放在資料集以外。以資料集相對路徑和影像 SHA256 核對內容，不靠主機原本的絕對路徑猜測資料。

模型權重：[Dropbox 下載連結](https://reurl.cc/nxQKNe)。GitHub 不放 `.pt`、影像或大型特徵快取。本機另外整理的位置是：

```text
vAll_weight/
  v43_90K_clean_MLE_6p2837/
    model.pt
    reproduction_start.pt
    METRICS.json
    PER_FRAME.csv
  v43_90K_MLE_3p1893/
    model.pt
    reproduction_start.pt
    METRICS.json
    PER_FRAME.csv
```

`model.pt` 是已重測的最終快照；`reproduction_start.pt` 是該快照最後微調階段使用的起始權重。它們是同一模型在不同訓練階段的權重，不是不同架構。6.28m 權重及兩份 `reproduction_start.pt` 是後來新整理的檔案，既有 Dropbox 壓縮檔不會自動更新；若壓縮檔缺少這些檔案，需一併取得本機新整理的版本，不能拿另一份 `model.pt` 代替。

### 權重辨識

| 用途 | SHA256 |
|---|---|
| 版本 A 最終 `model.pt` | `4bbc434b83d13f6c9f8130e9d570a609f0a3d263b034caaedf60634abd43bb40` |
| 版本 A `reproduction_start.pt` | `aa3605f0629da6f490a2e0bb09d775780f1de560430a8508bddf09d774b9e454` |
| 版本 B 最終 `model.pt` | `c38e5774ccadcc63fc51edcd6dc3e6ac9ccaafb4619760a6d1383378d89d1e20` |
| 版本 B `reproduction_start.pt` | `57f1abcf6662e2034c18f6f107166509355e4626177367adcf259cd883a42159` |

完整來源參數以 `assets/training_records/clean.json`、`test-trained.json` 為準。可用 `sha256sum 檔名` 核對。

## 4. 附帶哪些資料，以及怎麼形成訓練序列

`assets/dataset_manifest.json.gz` 保存影像清單、相對路徑、標註座標、frame ID、sequence 順序、已知起點、waypoint、地圖原點與衛星候選中心。它不包含影像本體。

| Split | 序列數 | 順序讀取的觀測數 | 真正計算指標的觀測數 |
|---|---:|---:|---:|
| Train | 505 | 55,423 | 55,423 |
| Validation | 16 | 1,920 | 1,024 |
| Test | 8 | 1,482 | 1,482 |

另外有 **80,273 張視覺預訓練影像**的清單。這是獨立統計的影像用途清單，與時序 Train 有重疊，不能把 80,273 和 55,423 當成互不重複的影像數直接相加。

資料準備過程：

1. 讀取附帶清單，把影像相對路徑接到使用者指定的資料根目錄。
2. 核對所需檔案存在，並計算 SHA256。缺檔或內容不同直接停止，不跳過影格。
3. 依清單建立每條有序序列。每筆保存影像、同一公尺座標系的 `xy` 及原 frame ID。
4. 每條序列保存 `known_start` 和固定 `waypoints`。參考路線是資料清單提供的幾何資訊；不是推論時每步讀 GT 後移動參考點。
5. 使用同一個共享 backbone 建立 Train、Val、Test query 特徵和每個城市的衛星特徵。
6. 快取每條序列的 `features`、`gt_xy`、`image_paths`、`frame_ids`、`known_start`、`waypoints`；有前文暖身的 Val 另外保存 `score_mask`。
7. 時序訓練打亂的是**整條序列的處理順序**，不打亂同一路徑內的影格。每條序列從自身起點重置狀態，依序處理到結尾。

這 505 條序列是目前附帶的自訂訓練清單，不能只下載官方資料後任意拿一條官方路線代替，也不是把不同城市座標直接串成一條連續飛行路線。完整序列名稱見 `assets/training_records/split_summary.json`。

八條 Test 固定為每城各兩條：

```text
citya/test_01  citya/test_02
cityb/test_01  cityb/test_02
cityc/test_01  cityc/test_02
cityd/test_01  cityd/test_02
```

版本 A 核對的是 Train／視覺預訓練與 Test 的影像**內容**交集為零，以及 Train 與 Val 評分影格無內容交集。不是只比對檔名。Val 的 1,920 筆中有 896 筆不計分的前文，用來傳遞狀態；只對 `score_mask=True` 的 1,024 筆評分。本流程不使用固定「每路線前70%、中間15%」或固定影格 guard gap 重建這份分割。

## 5. 版本 A：新主機從頭訓練的一鍵流程

```bash
bash ver_code_only/run_all.sh \
  --dataset-root /data/Bearing_UAV_90K \
  --output /work/triscope_clean \
  --gpu 0
```

`--gpu 0` 使用實體第 0 張卡；也可以指定 5 或 6。腳本會設定 `CUDA_VISIBLE_DEVICES`，子程式中的 `cuda` 對應該張卡。下文命令中的 `.venv/bin/python` 都是專案自動建立的環境。

一鍵流程按順序執行：

| 階段 | 程式 | 主要產物 |
|---|---|---|
| 01 資料核對與路徑對應 | `pipeline.py` | `manifest.json`、`dataset_check.json` |
| 02 ImageNet 初始化 | `initialize.py` | `initial.pt` |
| 03 視覺訓練 | `finetune_backbone.py` | `visual.pt`、`visual.pt.json` |
| 04 離線特徵建立 | `prepare.py` | `cache/*.pt`、`feature_contract.json` |
| 05 時序訓練 | `train.py` | `train/best.pt`、`latest.pt`、`history.json` |
| 06 Val | `validate.py` | `val/metrics.json`、`per_frame.csv` |
| 07 Test | `test.py` | `test/metrics.json`、`per_frame.csv` |

### ImageNet 在這裡的用途

Backbone 仍是 MobileNetV3-Small。ImageNet 只是它的初始預訓練權重；分類器被換成 Identity，輸出 576 維特徵。這不是額外加一個 ImageNet 模型或分類任務。兩個 query／satellite 分支共享這份 backbone，後續再做定位任務的訓練。

### 從頭跑的視覺訓練設定

| 項目 | 固定設定 |
|---|---|
| 隨機種子 | 初始化2401；視覺訓練2701 |
| Optimizer | AdamW，weight decay=0.001 |
| Epoch | 2 |
| Batch size | 32 |
| Backbone LR | 1e-5 |
| 視覺 MLP LR | 1e-5 |
| 可訓練 backbone | `network.features[9:]` |
| BN running statistics | 固定，不更新 |
| 正樣本 | 同城市、距離標註座標最近的衛星候選 |
| 損失 | 雙向 in-batch contrastive CE + 0.5×來源描述值保持損失 |
| Contrastive temperature | 0.07 |
| 鄰近負樣本處理 | 9m內的非對角配對從此batch負樣本排除 |
| UAV影像增強 | 0／90／180／270度旋轉；不改監督座標 |
| 梯度裁切 | norm=5 |

這裡的旋轉是**視覺預訓練影像增強**，與推論時修改參考位置的 jitter 不同。最後重跑特徵快取時讀原始 query 方向，不替 Test 隨機旋轉。

### 從頭跑的時序訓練設定

| 項目 | `config.json` 設定 |
|---|---|
| Optimizer | AdamW |
| 視覺參數 | 固定；讀取已建立的特徵快取 |
| 時序 LR | 1e-6 |
| Weight decay | 0.001 |
| 最多 epoch | 6 |
| TBPTT | 32 steps；路徑結尾不足32也更新一次 |
| 梯度裁切 | norm=1 |
| 序列處理 | 每epoch重新打亂序列順序，序列內依影格順序 |
| Random seed | 2401 |
| Early stopping | 至少3epochs；Val連續3次沒有改善後停止 |
| Checkpoint 選擇 | 非Test Val的short／context相對基準MLE比值之最大值最小 |
| 來源權重是否可保留為best | 可以，若繼續訓練沒有改善 |
| Test 是否參與 optimizer／checkpoint 選擇 | 不參與 |

Val 比較分數：先用初始化後的模型得到 `a_short` 和 `a_context`，每輪計算

```text
score = max(MLE_short / a_short, MLE_context / a_context)
```

分數降低才更新 `best.pt`，避免只改善短片段卻破壞長前文路徑。版本A的權重訓練不包含Test；歷史研究調整曾多次查看同一批Test，因此這份紀錄也不等於另外保留、從未查看過的新盲測集。若 `selected_epoch=0`，代表保留了起始權重，不能誤以為新訓練後的權重改善了 Test。

### 中斷與續跑

重新執行相同指令會檢查階段完成紀錄；已完成且產物完整的階段會略過。尚未完成的階段重新執行，**不是逐batch自動恢復 optimizer 的續訓**。若修改程式、設定或清單，要用新的 `--output`；`pipeline_contract.json` 會阻止把不同版本產物混在同一目錄。

## 6. 只核對保存權重的推論結果

若要核對既有數字，先下載對應 `model.pt`，用這份權重本身的 backbone 建立資料快取。不要把版本 A、版本 B 或新訓練出的 `visual.pt` 的快取混著用。

以下假設第5節已完成資料核對，得到 `/work/triscope_clean/manifest.json`。先準備環境並設定單卡：

```bash
export CUDA_VISIBLE_DEVICES=0
PY=ver_code_only/.venv/bin/python
```

版本 A：

```bash
$PY ver_code_only/prepare.py \
  --manifest /work/triscope_clean/manifest.json \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --output /work/check_clean/cache --device cuda

$PY ver_code_only/test.py \
  --data-dir /work/check_clean/cache \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/model.pt \
  --output /work/check_clean/test --device cuda
```

版本 B：

```bash
$PY ver_code_only/prepare.py \
  --manifest /work/triscope_clean/manifest.json \
  --checkpoint /models/v43_90K_MLE_3p1893/model.pt \
  --output /work/check_test_trained/cache --device cuda

$PY ver_code_only/test.py \
  --data-dir /work/check_test_trained/cache \
  --checkpoint /models/v43_90K_MLE_3p1893/model.pt \
  --output /work/check_test_trained/test --device cuda
```

兩者都要確認輸出的 `N=1482`。不要加 `--limit` 產生短段結果後當成完整成績。`prepare.py` 會對基本分割作內容稽核；為計算Test影像特徵進行forward，不代表用Test反向傳播訓練。

## 7. 版本 A 指定6.28m權重的實際最後微調階段

這份權重是在既有乾淨來源模型上繼續微調選出的，不是第5節一鍵預設6epoch執行的直接產物。其來源模型曾做過backbone／視覺投影微調；最後這一輪的backbone與視覺MLP均固定，只更新時序模型。

| 項目 | 實際紀錄 |
|---|---|
| Train | 505條、55,423筆 |
| Test內容是否出現在Train | 0筆 |
| 來源任務權重 | `reproduction_start.pt`，SHA256見第3節 |
| 所有時序分支LR | 1e-7，含variance head |
| 視覺MLP／Backbone更新 | 最後此輪均不更新 |
| 最多epoch | 4 |
| 最終保存的epoch | 2 |
| TBPTT／clip／weight decay | 32／1／0.001 |
| 最後MS／候選數 | 5×5、25候選、3iterations |
| 參考／狀態jitter | 0 |
| 最高速度硬上限 | 無 |
| Checkpoint選擇 | 只用非Test Val的short/context normalized minimax；起始模型也可保留 |

重跑最後這一輪：

```bash
$PY ver_code_only/prepare.py \
  --manifest /work/triscope_clean/manifest.json \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/reproduction_start.pt \
  --output /work/reproduce_clean/cache --device cuda

$PY ver_code_only/train_recorded.py \
  --version clean \
  --data-dir /work/reproduce_clean/cache \
  --checkpoint /models/v43_90K_clean_MLE_6p2837/reproduction_start.pt \
  --output /work/reproduce_clean/train --device cuda
```

此入口會先核對來源權重SHA256，最多跑4epochs、依Val選best，最後自動測試完整1482筆。`test_metrics.json` 是重跑的實際結果。若只想測試環境是否能訓練，可在另一個輸出目錄加 `--smoke`；smoke不算正式成績。

完整多輪微調歷史的直接來源、原始參數與上游checkpoint路徑保存在 `assets/training_records/clean.json`。上述命令核對的是**保存權重的最後微調階段**，不是從零重建所有歷史探索；要從ImageNet開始跑完整訓練，使用第5節。

## 8. 版本 B：Test資料如何加入訓練，完整過程

### 8.1 資料到底用了多少

早期有只選部分大誤差影格的嘗試，但目前提供的3.19m快照，最後一輪已擴大到全部Test。它的起始權重也已經有Test訓練接觸紀錄（來源紀錄包含先前74筆標註），所以不能只看最後新增哪些影格，就把這份權重說成只碰過那幾筆。

最後此輪資料組成：

```text
原Train：505條序列，55,423筆
Test：8條完整序列，1,482筆
每輪將這8條Test序列重複16次加入訓練清單
新增訓練觀測：1,482 × 16 = 23,712
每輪總觀測：55,423 + 23,712 = 79,135
每輪序列項目：505 + 8 × 16 = 633
不同Test觀測：仍是1,482筆，並沒有變成23,712筆不同影像
```

Test replay占每輪觀測更新數約29.96%，這和「Test中被選用的比例100%」是不同的分母，不能混為一談。

### 8.2 怎麼取、怎麼放進Train

1. 保留原始 `train.pt` 的全部505條序列，不刪除既有Train。
2. 讀取完整 `test.pt` 的8條序列，不挑選表現較好的Test子集來評分。
3. 複製每條Test序列的 `features`、`gt_xy`、原影像路徑、frame ID、已知起點和固定waypoint。
4. 以 `citya/training_exposure_all_test_01` 這類名稱標明它是加入訓練的序列；內容仍對應原Test路徑。
5. 設定 `training_label_mask` 全為True，代表最後這一輪的每個Test影格都可產生監督loss。
6. 將8條完整序列的清單重複16次，接在原Train後面。每個epoch將633個序列項目重新打亂；每條序列內仍按原影格順序讀取。
7. 每次開始一條序列都重新初始化GRU、Kalman及previous information。重複16次不等於讓狀態從上一輪Test尾端接回起點。
8. 這些Test影格在**訓練時**與Train一樣進入loss、反向傳播與optimizer更新；不是只把影像丟進forward、不更新參數。
9. 訓練後仍對原始8條完整Test依序推論、計算全部1482筆分數。推論輸入中移除當前／未來GT，GT只在預測完成後計算誤差。

概念上等同以下程式，實際可執行內容在 `train_recorded.py` 的 `build_training_routes()`：

```python
exposed = []
for route in test_routes:
    row = dict(route)
    city, name = row['name'].split('/', 1)
    row['name'] = city + '/training_exposure_all_' + name
    row['training_label_mask'] = torch.ones(len(row['features']), dtype=torch.bool)
    exposed.append(row)

training_routes = list(clean_train_routes) + exposed * 16
```

重複的是訓練清單，不需要真的在硬碟複製16份影像。每個序列項目仍以獨立重置的時序狀態進行訓練。

### 8.3 加入後監督什麼

- 當前GT位置監督GRU修正後的視覺量測、量測變異數NLL與Kalman posterior。
- 相鄰GT差分監督下一步位移、速度組合與轉向；最後一幀沒有下一幀時，不計該筆下一步位移監督。
- 最後5×5候選涵蓋標註座標時，加入最終MS座標loss。
- 即使第一次候選範圍沒有包含標註位置，也以 `measurement_recovery_weight=1` 保留量測位置的修正監督。
- 以 `aux_positive_ce_weight=0.1` 加入正候選CE：訓練時允許在loss計算中加入最近GT的正衛星描述值。這個額外正樣本只用來算訓練loss，不加入Test的18／25候選，也不當作推論輸入。
- 同時更新空拍與衛星視覺MLP；backbone在最後這一輪固定，讀取對應backbone快取。沒有新增或刪除主網路模組。

### 8.4 最後此輪的實際超參數與保存方式

| 項目 | 實際紀錄 |
|---|---|
| 來源 | 已有Test接觸紀錄的 `reproduction_start.pt` |
| 每epoch資料 | 79,135筆、633個序列項目 |
| GRU、projectors、correction、motion、heading LR | 3e-6 |
| Variance head LR | 1e-6 |
| UAV／satellite視覺MLP LR | 3e-6 |
| Backbone | 固定 |
| Optimizer／weight decay | AdamW／0.001 |
| TBPTT／gradient clip | 32／1 |
| Recovery loss權重 | 1.0 |
| 額外正候選CE權重 | 0.1 |
| 參考位置／狀態jitter | 0 |
| 最高速度硬上限 | 無 |
| 此份3.19m快照保存時點 | 最後此輪第3個epoch |
| 該快照LSR@3／LSR@15／MLE | 58.77%／99.53%／3.19m |

原始程式設定欄位曾寫 `epochs=24`，但實際正式訓練迴圈使用持續訓練及目標／停滯停止條件，不是單純固定24輪；本次分發的是中途固定保存的第3輪快照，不是後來繼續訓練的最終檔案。復現這個快照時，`train_recorded.py --version test-trained` 固定重跑此前3輪，不會無限訓練。

這份快照以1482筆訓練接觸資料的fitting分數選取：

```text
fit_score = max(
    MLE / 3.77,
    41.90 / max(LSR@3, 1e-9),
    1 + (100 - LSR@15) / 100
)
```

每個epoch實測後，分數降低才更新適配權重。3.77、41.90、100只是當時比較用的目標值，不會替換實際計算結果。因此版本B也不只是資料與版本A不同，**它還使用了這批訓練接觸資料的分數來選權重**。重跑成績請直接讀實際輸出的JSON。

### 8.5 重跑此份快照最後三輪

```bash
$PY ver_code_only/prepare.py \
  --manifest /work/triscope_clean/manifest.json \
  --checkpoint /models/v43_90K_MLE_3p1893/reproduction_start.pt \
  --output /work/reproduce_test_trained/cache --device cuda

$PY ver_code_only/train_recorded.py \
  --version test-trained \
  --data-dir /work/reproduce_test_trained/cache \
  --checkpoint /models/v43_90K_MLE_3p1893/reproduction_start.pt \
  --output /work/reproduce_test_trained/train --device cuda
```

原始的基本 `train.pt`、`val.pt`、`test.pt` 不會被覆寫；replay在訓練程式載入後建立。`data_usage.json` 保存基本分割與本輪真正加入訓練的數量。版本B不關閉基本分割稽核來假裝沒有交集，而是先確認原分割，再明確記錄後續加入的Test。

## 9. 兩版本共同的模型結構

| 模組 | 維度／實作 |
|---|---|
| 共享backbone | MobileNetV3-Small，移除classifier，576維 |
| UAV視覺MLP | 576 → 512 → 512，GELU，輸出L2正規化 |
| Satellite視覺MLP | 576 → 512 → 512，GELU，輸出L2正規化 |
| 分支1 | 3幀視覺特徵平均，512 → 128，GELU、LayerNorm |
| 分支2 | 一階差分，512 → 128，GELU、LayerNorm |
| 分支3 | 二階差分，512 → 128，GELU、LayerNorm |
| 分支4 | 衛星機率加權特徵，512 → 128 → 128，GELU、LayerNorm |
| 分支5 | 第一次MS位置，2 → 128 → 128，GELU、LayerNorm |
| 分支6 | Previous information，5 → 128 → 128，GELU、LayerNorm |
| 時序模組 | 6×128串接為768，GRUCell(768,256) |
| Correction head | 256 → 128 → 2 |
| Variance head | 256 → 128 → 2 |
| Motion head | 256 → 128 → 4 |
| Heading head | 256 → 128 → 1 |

四個head均有GELU中間層。`previous information` 是前一步Motion的4個輸出與Heading的1個輸出串接，固定5維，不是GT位置。

## 10. 每一步的推論與狀態傳遞

1. 每條路徑開始時，讀取已知起點與靜態waypoint；GRU hidden重置，Kalman位置設成已知起點。
2. 以Train統計的初始步長和參考路線方向初始化速度，不讀Test的逐幀步長。
3. 第一次候選搜尋中心使用前一步最終MS位置；第一幀用已知起點。方向由靜態路線幾何及前一步Heading估計得到。
4. 在原6×6網格的36點中選前向18個候選，計算cosine response、softmax與第一次MS。
5. 六個投影分支送入GRU，得到量測修正、正變異數、Motion與Heading。
6. 使用前一步Motion／Heading建立運動預測，再用當前GRU量測與變異數執行Kalman更新。
7. 以Kalman posterior位置建立完整5×5候選，重新計算當前UAV對這25個衛星候選的分數。
8. 以Kalman位置為seed做3次第二MS更新，輸出最終XY。
9. 傳給下一幀：GRU hidden、Kalman posterior及covariance、Motion4、Heading1、最近兩幀視覺特徵，以及最終MS位置。

Kalman保留的是其posterior state；下一步的候選中心保留的是最終MS位置。兩個量分工不同，不是用最終位置偷偷覆寫所有濾波狀態。

測試程式會在forward內放入不能讀取的GT物件檢查，GT只在推論之後加入逐幀CSV計算誤差。已知起點及清單附帶的靜態waypoint仍是提供給模型的參考條件，不應解讀成完全沒有外部地圖／路線資訊。

## 11. 地圖尺度、影像尺寸與匹配參數

| 項目 | 實際設定 |
|---|---|
| 四城衛星地圖尺度 | 0.25m／pixel |
| 衛星裁切 | 原地圖256×256pixel，物理覆蓋約64×64m |
| UAV影像 | 讀原始影像；目前快取契約為256×256 |
| Backbone輸入 | 224×224，bilinear、align_corners=False |
| 正規化 | ImageNet mean=(0.485,0.456,0.406)，std=(0.229,0.224,0.225) |
| Gallery候選中心 | 清單附帶的完整像素／公尺座標，約4.5m步距 |
| 允許搜尋的路線區域 | 距固定參考polyline≤60m的候選 |
| 路線方向lookahead | 12m |
| 第一MS | 6×6中前向18點，bandwidth=0.55，3iterations |
| 第二MS | 5×5完整25點，bandwidth=0.50，3iterations |
| 第二MS temperature | 0.07 |
| 第一匹配 temperature | City A=0.05、B=0.05、C=0.10、D=0.05 |

MS先將當前候選中心逐軸映射至[-1,1]，上述bandwidth是**正規化座標單位**，不能當成0.5公尺。地圖crop大小、候選中心間距、搜尋網格的點數也是三個不同概念。

特徵快取同時保存query和satellite的576維特徵，使用同一backbone。固定視覺模型的時序訓練不重複裁切或重跑backbone。版本B最後階段雖固定backbone，但視覺MLP仍更新，因此每步需用快取特徵重算MLP描述值；每輪驗證前重新綁定gallery描述值。

## 12. Kalman、運動量與單位

```text
state s = [x, y, vx, vy]                         維度4
H = [[1,0,0,0], [0,1,0,0]]                      2×4
F = [[1,0,1,0], [0,1,0,1], [0,0,1,0], [0,0,0,1]]
Q = diag(10,10,1,1) × qscale                    qscale=1
P0 = diag(16,9,16,16)
initial_speed = 5.564773055964487 m／frame
```

每次相鄰觀測用一個離散時間步，名義dt=1；不是把不等步距強制當作每步4m，也不是依真實時間戳直接換算成m/s。位置與修正量為m，速度為m/frame，加速度為m/frame²，Heading為radian。

Motion輸出4個量，組合成 `v = motion[0]+motion[2]`、`a = motion[1]+motion[3]`，以 `v+0.5*a` 和估計方向形成下一步位移；速度狀態使用 `v+a`。運動控制量可寫成 `xi = concat(previous_position+step, velocity) - F@previous_state`，預測為 `F@previous_state+xi`。

Variance使用 `softplus(raw)+1e-5`，再乘固定校準係數7.2044377771361425；結果是m²，組成Kalman的對角R，也進入對應NLL。Kalman增益依covariance求解，covariance使用Joseph更新，再作對稱化。

`Q`、`P0`和初始速度是模型初始化／噪聲設定，會影響估計，但不是最高速度硬上限。這兩份v43指定權重的推論沒有另外套用最高速度clip；也沒有使用參考點、座標原點或狀態jitter。

## 13. Loss與權重

令C表示GT是否落在第一次候選包圍範圍，Cf表示是否落在最後候選範圍。

| 項目 | 版本A最後微調 | 版本B最後微調 |
|---|---:|---:|
| Measurement Smooth-L1 | C×1.0 | C×1.0，候選外另加1.0×recovery |
| Gaussian NLL | 0.05，含候選外標註 | 0.05，含候選外標註 |
| Kalman posterior Smooth-L1 | 3.0 | 3.0 |
| Final MS Smooth-L1 | Cf×1.0 | Cf×1.0 |
| 下一步2D位移Smooth-L1 | 1.0 | 1.0 |
| Heading的1−cos誤差 | 1.0 | 1.0 |
| Motion合成步長Smooth-L1 | 0.1 | 0.1 |
| TBPTT區塊平均位移loss | 1.0 | 1.0 |
| 額外正衛星候選CE | 0 | 0.1 |
| 另外的Motion分量loss | 0 | 0 |
| Teacher／weight retention | 最後此輪為0 | 最後此輪為0 |

某一個額外loss的權重為0不等於整個Motion或Heading模組不使用；它們仍參與位移預測、其他運動loss與下一幀5維資訊。版本B原spec中也曾保留 `descriptor_retention=0.1` 欄位，但此最後階段沒有執行獨立visual epoch，因此不能把這個欄位當成每一步另外加上的loss。

## 14. 指標如何由逐幀結果算出

```text
error_t = sqrt((pred_x - gt_x)^2 + (pred_y - gt_y)^2)
MLE = mean(error_t)
LSR@3 = 100 × mean(error_t <= 3)
LSR@15 = 100 × mean(error_t <= 15)
```

所有座標都用同一城市的公尺座標系。八條Test直接合併所有1482筆誤差後求平均，不先把每城／每路徑平均再做等權平均。版本B評分也保留完整1482筆，不剔除參與訓練或誤差較大的影格。

## 15. 輸出檔案與交接核對

### 一鍵從頭訓練

| 路徑 | 內容 |
|---|---|
| `status.json` | 目前階段及是否全部完成 |
| `stages/*_command.json`、`*.log` | 每階段實際命令與日誌 |
| `pipeline_contract.json` | 程式／資料清單簽章 |
| `manifest.json`、`dataset_check.json` | 完整本機路徑、waypoint及資料核對 |
| `initial.pt`、`visual.pt` | 初始化與視覺訓練權重 |
| `cache/feature_contract.json` | backbone雜湊與特徵快取契約 |
| `train/best.pt`、`latest.pt` | Val最佳與最後一輪權重 |
| `train/history.json`、`finished.json` | 訓練與驗證紀錄 |
| `val/metrics.json`、`test/metrics.json` | 完整評估指標 |
| `val/per_frame.csv`、`test/per_frame.csv` | 每筆預測、GT與誤差 |
| `results.md` | 本次實際Val／Test總表 |

### 指定既有權重的最後階段重跑

`train_recorded.py` 輸出 `data_usage.json`、`training_settings.json`、`history.json`、`best.pt`、`latest.pt`、`test_metrics.json`、`test_per_frame.csv`、`finished.json`。版本B另保存最佳訓練接觸資料評分的逐幀結果。

交接時請一起保留：Git commit、資料集來源與影像SHA256、完整命令、權重SHA256、feature contract、每輪history、所選epoch、完整1482筆CSV、軟體／GPU環境。這樣才能區分「同權重推論重現」、「重新訓練後得到不同模型」和「訓練資料已含Test」三種情況。

## 16. 常見問題

- **為什麼換權重後不能直接沿用快取？** Backbone可能不同。快取的576維描述值必須和權重對應；程式會核對backbone SHA256，錯誤時重新執行prepare。
- **為什麼只看到6.28m，沒有得到3.19m？** 先確認資料條件、來源權重及最後訓練階段。純Train流程不會偷偷讀入Test進optimizer，也不保證重現用過Test的權重成績。
- **為什麼保存權重測試可重現，但從頭訓練未必完全相同？** 保存權重已固定所有參數；從頭流程有初始化、資料順序和GPU數值差異，而且不等於先前多輪微調的完整歷史。
- **如何確認不是短段測試？** 正式Test輸出N必須是1482，且未加`--limit`或`--smoke`。
- **已有ImageNet檔案但無法連網？** 從頭初始化使用torchvision權重下載／TORCH_HOME快取；可事先把對應原始權重放入該快取。測試已提供model.pt時不需要另外訓練ImageNet。
- **smoke是否可填成論文數據？** 不行。smoke只確認前向、反向、資料加入和輸出能執行；正式成績來自完整路徑評估。

## 17. 本次文件與程式核對

兩種最後微調入口均已以真實影像路徑及快取執行短段前向、反向、保存與評估測試；這些smoke不填入正式成績。共同engine另以兩份保存權重重新執行完整1482筆推論，正式重測紀錄見 `assets/training_records/reproduction_verification.json`。本次沒有把多輪完整從頭重訓偽稱為已再次完成。

# UAV–Satellite 定位程式與重測結果

| 資料夾 | 用途 |
|---|---|
| [ver_code_only](ver_code_only/README.md) | 目前使用的純模型預測程式；完整資料準備、訓練、調參、推論指令都在這裡。 |
| [v39_otherdata](v39_otherdata/README.md) | Bearing-UAV-90K歷史參考輔助版本。 |
| [v39_DirectFinalMS](v39_DirectFinalMS/README.md) | 嘉義資料集歷史參考輔助版本。 |

## 從哪裡開始

第一次接手直接讀 [訓練與推論操作手冊](ver_code_only/README.md)，依序準備環境、資料清單及特徵快取，再訓練或測試。手冊也說明哪些設定改了才會生效、如何加入新的Train路徑，以及如何明確選取Test路徑加入訓練。

| 已保存權重 | MLE (m) | LSR@3 (%) | LSR@15 (%) |
|---|---:|---:|---:|
| `v43_90K_clean_MLE_6p2837`：Test未參與訓練 | 6.28 | 21.46 | 95.34 |
| `v43_90K_MLE_3p1893`：Test曾參與訓練 | 3.19 | 58.77 | 99.53 |

3.19m權重實際用過全部1,482筆Test訓練；兩份權重推論時都不讀當前GT座標，使用已知起點與靜態waypoint。

- [四組權重的完整重測與原始數據](ver_code_only/reproduction/20261201/RESULTS.md)
- [6.28m權重的六張論文實驗表格](ver_code_only/reproduction/paper_tables_20261201/訓練測試分開_六項實驗.md)
- [論文表格結果目錄](ver_code_only/reproduction/paper_tables_20261201/README.md)

[權重下載（Dropbox）](https://reurl.cc/nxQKNe)。GitHub不包含權重、影像與大型特徵快取。6.28m權重及最後微調起點為後來新增整理檔案，舊Dropbox壓縮檔可能沒有，檔案需求見操作手冊。

[v43 兩份權重的六張論文實驗表格](ver_code_only/reproduction/paper_tables_20261201/README.md)（含逐幀原始數據與訓練紀錄，顯示兩位小數）。

## 碩士論文：全部12張表

- [訓練測試分開：6.28m權重的完整實驗與消融表](ver_code_only/reproduction/碩士論文完整實驗_20261201/訓練測試分開_完整實驗表格.md)
- [測試資料參與訓練：3.19m權重的完整實驗與消融表](ver_code_only/reproduction/碩士論文完整實驗_20261201/測試資料參與訓練_完整實驗表格.md)

兩份皆依碩士論文Table1–12排序，點進去可直接選表；包含新增單一模組、GRU狀態重置、第一次lattice、逐路徑，以及嘉義／KoSim資料集結果。

[論文12張表的完成核對與原始數據](ver_code_only/reproduction/碩士論文完整實驗_20261201/表格完成狀態.md)（含逐筆IT紀錄）。

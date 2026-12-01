# PDF (13) 主表對應

1. 主結果：本權重在90K1482筆Test；其他方法列為原論文引用資料，不冒充本次重跑。
2. 固定權重推論消融：去GRU／去Kalman／去FinalRefine／完整。去GRU使用初始Train速度的constant-motion、0轉向與固定正量測變異數；GRU所有heads均不執行。去Kalman直接使用量測位置。去Refine直接輸出posterior。
3. 同一完整路徑的4個階段座標，各自計算誤差。
4. 第二次搜尋中心visual、50/50blend、Kalman，其他設定相同；MS seed固定Kalman posterior，僅候選lattice中心改變。
5. 1、2幀版本從指定來源權重另行微調2epochs；3幀使用來源權重。GRU hidden保持跨幀。1幀差分為0；2幀二階差分為0。clean僅Train55423筆；test_trained沿用來源已含Test條件，另行微調Train+Test重複16次，不稱為獨立測試。checkpoint依非TestVal選擇。此表標示「分別微調」，不聲稱原論文完整訓練流程重現。
6. 最後lattice4/5/6/7/8，3iterations；第一次保持前向18候選。

IT為batch1、RTX3090、GPUtensor影像已載入之後，MobileNet到最終座標；地圖descriptor／corridor離線準備，不計讀檔與建庫。每條路徑首5幀作warmup，接續前64幀量測；GPU前後同步、perf_counter wall time。Table6僅final鄰域建立+rescoring+MS。timing獨立於完整1482筆精度pass。

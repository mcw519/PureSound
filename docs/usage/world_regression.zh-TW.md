# 聲學世界的失效搜尋與訓練資料

[English](world_regression.md) · [場景操作](world.zh-TW.md) · [開發路線圖](../architecture/acoustic_world_roadmap.zh-TW.md)

## 先確認失效事件

在 Playground 選擇增強模型，渲染後選擇目標講者、所有語音或近場區域。點選疑似失效片段會切到該模型的音軌並從事件起點播放。切換評分參考時，事件也會重新對應。

每個視窗長 1 秒，步距 0.5 秒，最後不足 0.25 秒的片段略過。參考音達 −55 dBFS 時，將收音與模型輸出投影至去直流的參考音。收音投影係數絕對值至少為 0.1，且投影幅度衰減至少 12 dB 時，標記疑似語音流失。扣除投影後，若處理前後殘留均達 −45 dBFS，且衰減不足 6 dB，標記疑似噪音殘留。參考音過弱時僅檢查整體殘留。

同類連續視窗合併為一個事件。`failure_thresholds`、`windows` 與 `failure_intervals` 均保存在各參考的報表中。門檻是複聽提示。參考未包含的講者、殘響或時間偏移也可能造成標記。

任一訊號去直流後沒有能量時，SI-SDR 與改善量均無法計算。若視窗內原始收音有可辨識的參考語音，輸出卻全程為零或固定值，視窗會標為 `speech_loss` 並設定 `speech_collapse`。合併後的事件以 `speech_collapse_windows` 記錄這類視窗的數量。

## 搜尋並重播

在專案根目錄使用已安裝的 16 kHz 增強模型。範例以 CPU 處理內建五秒場景，輸出目錄必須是新目錄。

```sh
python -m tools.search_world run-01 --preset approach --policy target --seed 42 \
  --budget 15 --threshold 3 --models noise-suppression-dpcrn-mamba-v2 noise-suppression-dpcrn-mamba-v3
```

- `room/map.svg` 並列顯示各版本。每個位置只渲染一次，模型各自收到相同輸入的副本並補償串流延遲。`room/map.json` 包含各點的輸出 SNR、最低分、失效區間寬度與無效幾何原因。
- 搜尋從 3×3 網格開始，沿相鄰位置平移整條收音軌跡。優先二分跨越門檻的線段，再處理差異至少 2 dB 的線段。預設細分到 0.25 公尺或耗盡預算。區間表示已取樣端點間的分界，可能漏掉網格之間的小區域。無效位置與無法評分的參考不算失效。
- `stress/extremes.json` 比較原朝向與反轉 180°，再搭配 0、6、12 dB 的目標衰減與干擾增益。預設保存最差的三個案例。這是有限候選搜尋。
- 低於門檻的位置與極端案例會存成 `.npz`，包含原始乾聲、場景、評分時渲染的輸入與參考、模型版本名稱、分數和雜湊。分享前請確認音訊授權。於 `room/map.json` 取出有 `case` 的檔名後重播，例如下列指令會選擇第一個已儲存的極端案例。

```sh
python -m tools.search_world replay.json --replay run-01/stress/stress-000.npz \
  --models noise-suppression-dpcrn-mamba-v2 noise-suppression-dpcrn-mamba-v3
```

重播直接用存下的輸入與參考評分，因此不論在哪台機器、哪一版渲染器上，`current` 與 `baseline` 都看到同一段音訊。重播也會重新渲染場景，在 `renderer_drift` 列出目前的渲染器版本，以及每條存下的音軌與新渲染結果相差的位準（相對該音軌的 dB，完全相同時為 `null`）。要改用目前的渲染器評分，請重新儲存案例。比對 `baseline` 與 `current` 時應保留原模型權重，並使用能唯一辨識版本的名稱。自訂場景可用 `tools.build_world_dataset.exported_case` 讀取下載的場景 ZIP，再以 `puresound.evaluation.world_search.search_room` 或 `search_extremes` 傳入名稱對應至函式的字典。函式接收單聲道陣列及取樣率，回傳對齊的等長音訊。

## 建立隔離資料集

儲存下列 `plan.json`。路徑相對於計畫檔。驗證與測試場景必須使用獨立錄音。相同說話人、錄音時段或其衍生場景請指定相同 `group`。內建範例一律歸為 `playground-samples`。程式會檢查群組、場景、乾聲與混音是否跨集合重複，無法自行辨識不同錄音中的同一說話人。

```json
{
  "version": "puresound.world-plan.v1",
  "seed": 42,
  "policy": "target",
  "entries": [
    {"split": "train", "package": "design.zip", "group": "session-a", "variants": 2},
    {"split": "train", "failures": "run-01/stress", "model": "noise-suppression-dpcrn-mamba-v2"},
    {"split": "validation", "package": "validation.zip", "group": "session-b"},
    {"split": "test", "package": "test.zip", "group": "session-c"}
  ]
}
```

```sh
python -m tools.build_world_dataset plan.json dataset-01 --workers 2
```

僅訓練集允許挖掘失效案例。選取指定版本輸出 SNR 低於 `threshold_db`（預設 3）或出現標記事件的樣本。每個原始場景另加指定數量的隨機變體，改動材質、種子、增益與朝向，保留群組。序列和多程序使用相同的預生成參數。所有案例成功後才發布。

`manifest.json` 記錄版本、集合、群組、音軌、雜湊及取樣數。每個案例含 `metadata.json` 與 float WAV，包括混音、乾聲、分軌和各參考。場景沿用 `DynamicSceneSpec` 的 v1 轉換與 v2 驗證，案例與資料集各自管理版本。路徑無空白時另寫 Kaldi 的 `wav2scp.txt` 與 `wav2ref.txt`，其中的絕對路徑僅適用於原位置。

## 重新訓練後比較

在既有單輸入單輸出訓練流程，把載入器交給共用 runner。範例沿用呼叫端的 `args` 和 `recipe`。

```python
from puresound.system.runner import run_training
from puresound.system.world_regression import world_loaders

train, valid = world_loaders("dataset-01", seed=42)
run_training(args, recipe, train, valid)
```

每批一筆完整音訊，適合接收 16 kHz 混音與乾淨參考、回傳對齊等長波形的 SISO 模型。需另備標註的訓練目標要自行提供對應資料。共用 runner 自動掛入回歸評估，開始與結束各跑一次相同的 test 集，在 Lightning 日誌目錄寫入 `world-regression.json`，列出每筆分數、有效筆數和平均變化。這些 test 結果僅供最終比較，調參應使用 validation。

World 訓練期間，搭配 `ConvEncDec` 的 `EncDecMaskBase` 會在音訊右側補零至完整分析框，重建後裁回原取樣數。短於一個分析窗的片段也適用。訓練結束時 callback 會還原原本設定。其他模型仍須回傳與輸入對齊、等長的波形。

每個指標的 `count` 只計入前後均有分數的配對。判讀 `mean_change` 時，請一併檢查 `before_unscored` 與 `after_unscored`，確認是否新增無法評分的輸出。

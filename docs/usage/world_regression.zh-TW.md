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
- `stress/extremes.json` 比較原朝向與反轉 180°，搭配 0、6、12 dB 三種壓力，預設保存最差的三個案例。`target` 會轉動並衰減目標講者，`speech` 則對所有講者做相同處理，其餘聲源提高相同的分貝數。
- `near` 會依講者與麥克風的移動，取渲染器各時刻的近場權重，以實際發聲能量加權平均得到 `w`。每個聲源整段共用一個增益，調整量為 `壓力 × (1 − 2w)` dB。近場語音減弱，遠場語音和噪音增強，只有 `w > 0.5` 的講者會轉向。全程無聲的講者維持原設定。同一場景中，若增益達到上下限或轉向未改變設定，重複的候選案例只評估一次。
- 低於門檻的位置與極端案例會存成 `.npz`，包含原始乾聲、場景、評分時渲染的輸入與參考、模型版本名稱、分數和雜湊。分享前請確認音訊授權。於 `room/map.json` 取出有 `case` 的檔名後重播，例如下列指令會選擇第一個已儲存的極端案例。

```sh
python -m tools.search_world replay.json --replay run-01/stress/stress-000.npz \
  --models noise-suppression-dpcrn-mamba-v2 noise-suppression-dpcrn-mamba-v3
```

v2 案例以存檔的輸入與三條參考音軌評分。比對 `baseline` 與 `current` 時，請保留原模型權重，並使用能唯一辨識版本的名稱。用 `--replay-mode` 或 Python 的 `replay(path, models, mode=...)` 選擇重建方式。

| 模式 | 重建方式與結果 |
| --- | --- |
| `stored` | 跳過場景解析與渲染，標為 `skipped`。 |
| `compare`（預設） | 評分後重建，比對結果為 `identical` 或 `changed`。若解析或渲染失敗，保留評分，標為 `failed` 並記錄錯誤。 |
| `strict` | 四條音軌的樣本數與 SHA256 都必須一致。若有差異或重建失敗，CLI 先寫出報告，再回傳結束碼 1。Python 會拋出 `RendererDriftError`，可從 `.report` 取得結果。 |

三種模式都會驗證 v2 案例，音檔損毀或模型評分失敗時會直接報錯。`baseline` 與 `current` 保留存檔音訊的版本，`renderer_drift` 記錄本次重建版本。舊案例可能缺少 `modal_model`、`device_policy` 或 `reference_policy`。只有版本號不同仍可通過嚴格比對。

請用 `renderer_drift.status` 和 `tracks` 判斷音訊是否完全相符。每條音軌列出 `stored_samples`、`current_samples`、`length_delta_samples`（本次減存檔）、兩份 little-endian float32 樣本的 SHA256 與 `sha256_match`。`error_db` 另列補零後的差值能量相對於存檔能量的分貝值，分母下限為 1e-12。差值為零時顯示 `null`，包含只在尾端加上靜音的情況。

重建時不使用快取。若原先用 `DynamicRenderCache` 評分，套用增益的運算順序可能不同。即使只有浮點捨入差異，也可能改變雜湊而使 `strict` 失敗。只需比較模型時可選 `stored`。

將 `evaluate_versions` 的結果直接傳給 `save_case`，即可存下實際評分的音訊，無須再次渲染。JSON 不包含音訊，若傳入從 JSON 讀回的報告，請用 `render=` 一併提供原始渲染結果。若要對重新渲染的音訊評分，請再次執行 `evaluate_versions(case, models)`。

自訂場景可用 `tools.build_world_dataset.exported_case` 讀取下載的場景 ZIP，再以 `puresound.evaluation.world_search.search_room` 或 `search_extremes` 傳入名稱對應至函式的字典。函式接收單聲道陣列及取樣率，回傳對齊的等長音訊。

新報告的 `reference_domain` 標明實際評分使用的聲學（`acoustic`）或裝置（`device`）參考。
兩者的 `reference_window_domain` 都是 `acoustic`。回歸案例只保存評分用的三條參考，
若要比對裝置處理前後的訊號，請使用完整的場景 ZIP 或資料集。

### 重播或升級 v1 案例

回歸案例和場景各自管理版本。v1 案例保存乾聲、歷史評分與輸入 SHA256，沒有原始混音
或參考音軌雜湊。`load_case(path)` 驗證場景與乾聲後回傳 `(case, historical_report, None)`。

使用預設的 `compare` 模式會重建一次混音，在模型推論前驗證輸入。成功時
`renderer_drift.status` 為 `input_verified`。由於無法驗證當時的參考音軌，即使模型
輸出相同，評分仍可能不同。`stored` 與 `strict` 需要 v2 保存的音訊。

```sh
python -m tools.search_world replay-v1.json --replay old/stress-000.npz \
  --models noise-suppression-dpcrn-mamba-v2
python -m tools.search_world upgraded.npz --upgrade old/stress-000.npz \
  --models noise-suppression-dpcrn-mamba-v2
```

`upgrade_case(source, destination, models)` 與 `--upgrade` 會把驗證過的輸入、目前的
參考音軌，以及指定模型重新計算的分數另存為 v2。原始報告保留在
`baseline.migration.original_baseline`，既有檔案不會被覆寫。若輸入雜湊不符，重播
與升級會在評分前停止。請核對原渲染器、設定與增益。

失效搜尋可混用 v1 和 v2 案例，依歷史分數篩選。建立資料集時會在渲染階段核對入選的
v1 原始混音雜湊，全部通過後才發布資料集。增強變體會刻意改變輸入，不沿用原始雜湊。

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

`manifest.json` 記錄版本、集合、群組、音軌、雜湊及取樣數。每個案例含 `metadata.json` 與 float WAV，包括混音、乾聲、分軌和各參考。訓練目標由 `reference` 欄位指定，沿用 `reference-{policy}`。啟用裝置時，額外的 `acoustic-reference-*` 可用於驗證聲學響應。場景沿用 `DynamicSceneSpec` 的 v1 轉換與 v2 驗證，案例與資料集各自管理版本。路徑無空白時另寫 Kaldi 的 `wav2scp.txt` 與 `wav2ref.txt`，其中的絕對路徑僅適用於原位置。

### 核對失效案例的重建結果

在 `manifest.json` 中，每筆挖掘出的案例都有 `regression`，記錄來源檔名、版本、
原始報告指紋、原渲染器資訊、篩選條件與可用的音訊雜湊。`renderer_drift` 記錄
實際用於訓練的重建結果。v2 原始案例沿用 Replay 的比對方式，即使只選一條參考
訓練，也會核對混音與全部三條評分參考。

預設遇到差異會警告、標記為 `changed`，並保留重建結果。可查看各軌的樣本數、
SHA-256 和 `error_db` 判斷差異幅度。若要連浮點捨入差異都拒絕，可使用
`build_dataset(..., strict=True)` 或以下指令。驗證失敗時不會發布資料集。

```sh
python -m tools.build_world_dataset plan.json dataset-01 --workers 2 --strict
```

v2 全部相符時標記為 `identical`。兩種模式都要求 v1 原始案例的混音雜湊一致
（`input_verified`），原始參考音軌無法驗證。增強變體保留來源資訊，標記為
`augmented`，不要求與原案例的音訊相同。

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

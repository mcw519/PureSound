# DPCRN 串流 ONNX

English: [dpcrn_onnx.md](dpcrn_onnx.md)

DPCRN 串流推論使用逐幀的 ONNX 模型。Python（或可攜式 SDK）負責音訊緩衝、固定的 Hann
STFT、overlap-add iSTFT 與狀態張量；ONNX Runtime 一次只跑一個 DPCRN 特徵幀。這是每一顆
已發布 checkpoint 的部署路徑——人聲隔離（`egs/voice_isolate/pretrained_ckpt/streaming/`）
與噪音抑制（`egs/noise_suppression/pretrained_ckpt/streaming/`）都是。

DPCRN 與 DPARN 繼承同一個 `Unet` 基底，所以 encoder/decoder 的逐步推進、狀態佈局、
特徵/遮罩/iSTFT 前端、匯出與 manifest 都是共用的（`puresound/streaming/base.py`）。
不同的是 bottleneck：DPCRN 的 intra 路徑沿頻率軸運算，不帶跨幀狀態；沿時間軸的 inter
路徑是唯一狀態要跨幀保留的運算子。

## 匯出、驗證、執行

`egs/voice_isolate/scripts/streaming_onnx.py` 替任何一個任務的 DPCRN checkpoint 驅動
函式庫：

```bash
# 把 checkpoint 匯出成逐幀 ONNX + JSON manifest
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/voice_isolate/config/infer_dpcrn.yaml \
    egs/voice_isolate/pretrained_ckpt/dpcrn_curriculum_v1.ckpt /path/to/model.onnx

# 離線與 ORT 串流的一致性（依延遲對齊、裁掉邊緣）
uv run python egs/voice_isolate/scripts/streaming_onnx.py verify \
    egs/voice_isolate/config/infer_dpcrn.yaml \
    egs/voice_isolate/pretrained_ckpt/dpcrn_curriculum_v1.ckpt \
    egs/voice_isolate/pretrained_ckpt/streaming/dpcrn_curriculum_v1.onnx \
    --input_audio speech.wav

# 檔案對檔案的串流推論，以及串流的 real-time factor
uv run python egs/voice_isolate/scripts/streaming_onnx.py infer <onnx> in.wav out.wav
uv run python egs/voice_isolate/scripts/streaming_onnx.py benchmark <onnx> --seconds 10
```

| 子指令 | 值得知道的旗標 |
| --- | --- |
| `export` | `--manifest_path`（預設放在 ONNX 旁邊）、`--opset`、`--dry-blend`（預設 0.9，人聲隔離的發布設定）、`--onset-guard` 搭配 `--guard-t-arm`、`--guard-t-forget`、`--guard-tau-dn`、`--guard-margin-db` |
| `verify` | `--input_audio`（預設：合成噪音）、`--seconds`、`--trim`、`--provider`、`--no-onset-guard` |
| `infer` | `--manifest_path`、`--provider`、`--no-onset-guard` |
| `benchmark` | `--seconds`、`--provider` |

**噪音抑制的 checkpoint 要用 `--dry-blend 1.0` 匯出**，那是它們的紀錄評分時的操作點；
預設的 0.9 會出貨一個閘門從沒量過的系統：

```bash
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/noise_suppression/config/infer_dpcrn.yaml \
    egs/noise_suppression/pretrained_ckpt/dpcrn_mamba_v2.ckpt \
    /path/to/dpcrn_mamba_v2.onnx --dry-blend 1.0
```

判斷新的匯出要用真實語音（`verify --input_audio`）。預設的白噪音探針是壓力訊號：它的
一致性數字反映的是某版本調變遮罩有多激進，而不是串流 graph 是否正確。

## 在 CPU 上跑得更快

每個已發布模型直接就能用：一個 `.onnx` 檔，由 ONNX Runtime 每次處理一個 10 ms 的 hop，
任何平台都能跑。在這之上還有四種選用的加速方式，都不會改變模型聽到的內容或回應的延遲：

| 加速方式 | 是什麼 | 適合 | 平台 | 怎麼用 |
|---|---|---|---|---|
| [frame block](#檔案與大-chunk-的-frame-block) | 一次算 16–32 個 hop 的第二張圖 | 整個檔案、大段音訊 | 任何 CPU | 模型旁放著 `.block.onnx` 就會自動使用 |
| [`flash`](#flashint8-權重) | 權重改成 int8 的同一個模型 | 大多數 x86 CPU 上的即時串流 | 任何 CPU | `--variant flash` |
| [native SSM](#native-ssm雜訊抑制) | 替 Mamba 層編譯的運算核心 | 雜訊抑制 | Linux、macOS | 編譯程式庫，設定 `PURESOUND_ORT_SSM_LIBRARY` |
| [native frame](#apple-silicon-原生-dpcrn-單-hop) | 一次算完整個 hop 的編譯程式庫 | 即時串流 | Apple Silicon、macOS 14 以上 | 編譯程式庫，設定 `PURESOUND_DPCRN_FRAME_LIBRARY` |

哪一種在某台機器上最快，實際量最準。`stream` 列是即時串流，`clip` 列是整個檔案：

```bash
uv run puresound models benchmark
```

### 檔案與大 chunk 的 frame block

輸入已經全部到齊時（例如處理檔案），就不必一個 hop 一個 hop 等。六個預設（浮點）DPCRN
模型各附一張 `<model>.block.onnx`，一次呼叫就算完一整塊 hop：人聲分離 32 個、雜訊抑制 16 個。
結果跟逐個 hop 計算相同（只差浮點捨入）。repository runtime 與 Python SDK 在 CPU 上只要等著的
輸入夠一整塊就會使用它。開頭、短的 chunk 和結尾仍逐 hop 計算，所以每次送 10 ms 的即時串流不受影響。
附屬圖缺少或跟模型不符時，runtime 會改用逐幀圖。

在 Apple M4、單執行緒下，處理檔案快了 1.8–2.4 倍：

| 模型 | 每塊 hop 數 | 加速 |
|---|---:|---:|
| VI v8 / curriculum-v1 / curriculum-v2 | 32 | 2.32× / 2.42× / 2.42× |
| NS Mamba v1 / v2 / v3 | 16 | 2.03× / 2.10× / 1.83× |

- **部署**：`.onnx`、它的 `.json` manifest 與 `.block.onnx` 要一起提供。Web SDK 只有在你傳入時
  才會使用（`frameBlock`，見 [Web SDK](../../../sdk/web/README.zh-TW.md)）。
- **比較**：載入模型前設定 `PURESOUND_ORT_FRAME_BLOCK=off`，就會每個 hop 分開算。結果的
  metadata 裡 `frame_block_hops` 是由 block 處理的 hop 數。
- `flash` 版本沒有 block 圖。

### `flash`：int8 權重

每個 DPCRN 模型另附一個 `flash` 版本：同一個模型，但 LSTM 與矩陣權重存成 8 位元整數。
輸出跟浮點版差千分之幾，辨識出的字詞沒有可量測的差別，下載檔小 40–50%。

快不快要看 CPU：

- **大多數 x86 CPU**：即時串流比較快。在 GitHub 的機器上依 CPU 型號快 5–27%。
- **Apple M4**：不會比較快。ONNX Runtime 會把浮點矩陣運算交給 M4 的矩陣運算單元，int8 用不到它。
- **整個檔案**：常常比預設版慢，因為 `flash` 沒有 frame block。

### native SSM（雜訊抑制）

雜訊抑制模型裡有一層 Mamba。每個模型旁的 `.native.onnx` 把這一層換成單一的融合運算子，
由你自己編譯的小型 C++ 程式庫提供。在 Apple M4 上省下 7–11% 的時間；在 Linux x86 機器上，
即時串流快了約 11%。需要 C++17 編譯器（Linux 用 `g++`、macOS 用 `clang++`），不會下載任何東西：

```bash
uv run python -m puresound.streaming.native.build --output build/libpuresound_ssm.so
export PURESOUND_ORT_SSM_LIBRARY="$PWD/build/libpuresound_ssm.so"
```

同一份編譯結果可以用在任何 C 函式庫相容的 x86-64 Linux 主機上，載入時才選 AVX2 或 AVX-512；
在 arm64 上使用 NEON。

- **對輸出的影響**：融合運算子的浮點加總順序不同，會有極小的數值差異。
- **一定要用它**：程式庫載入失敗時要直接報錯、不要退回一般圖，就明確要求：
  `StreamingOrt(onnx, provider="cpu", native_library=..., native_ssm="required")`。

### Apple Silicon 原生 DPCRN 單 hop

在 Apple Silicon 上，即時串流可以完全不經過 ONNX Runtime。這個程式庫一次呼叫就算完浮點 VI 與
NS 模型的一整個 10 ms hop。它用替這些模型手寫的運算核心和 Apple 的 Accelerate 框架，並從同一個
`.onnx` 檔讀權重。需要 macOS 14 以上和 Xcode 命令列工具：

```bash
uv run python -m puresound.streaming.native.build --dpcrn-frame --output build/libpuresound_dpcrn.dylib
export PURESOUND_DPCRN_FRAME_LIBRARY="$PWD/build/libpuresound_dpcrn.dylib"
```

接著用 `load_model(..., provider="cpu").open_stream()` 開串流，每次送一個 hop；完整範例在
[README](../../../README.zh-TW.md#apple-siliconm-系列-mac)。輸出跟 ONNX Runtime 的差距在一致性檢查的
容許範圍內，量到的最大差距是 3×10⁻⁷。它會把每個 hop 拆給兩顆核心同時算。

Apple M4 上每個 hop 的處理時間（中位數，ms；ONNX Runtime 用單執行緒）：

| 模型 | ONNX，浮點 | ONNX，`flash` | native frame |
|---|---:|---:|---:|
| NS Mamba v1 | 2.60 | 2.71 | 1.08 |
| NS Mamba v2 | 2.66 | 2.76 | 0.98 |
| NS Mamba v3 | 3.75 | 3.61 | 1.38 |
| VI v8 | 2.81 | 2.35 | 1.29 |
| VI curriculum-v1 | 2.12 | 2.35 | 1.42 |
| VI curriculum-v2 | 3.23 | 3.19 | 1.19 |

重現方式（VI 的數據改用 `--task voice_isolation`）：

```bash
uv run python model_zoo/benchmark_dpcrn_realtime.py --task noise_suppression \
    --library build/libpuresound_dpcrn.dylib --int8 --repeats 3 --seconds 6
```

要注意的地方：

- 獨立的 Python 與 Web SDK 不會用這個程式庫。
- 開啟 PCS、onset guard，或每次送超過 160 個取樣點時，程式庫只算模型，前後的 STFT 由 Python 處理。
- `--vi-frame` 與 `PURESOUND_VI_FRAME_LIBRARY` 是同一個程式庫的舊名稱。

### 實際會用哪一種

同時設定多個程式庫時，CPU session 只會選一條路徑：

1. **native SSM**：設定了 `PURESOUND_ORT_SSM_LIBRARY`，而且模型有 `.native.onnx`（也就是雜訊抑制模型）。
   這時 frame block 和 native frame 都不會用到。雜訊抑制要用 native frame，請取消這個變數。
2. **否則就是逐幀圖**，有兩種形式：
   - 在 Apple Silicon 上設定了 `PURESOUND_DPCRN_FRAME_LIBRARY`，單一 hop 用 native frame；
   - 否則用 ONNX Runtime，一次一個 hop。

   兩種情況下，等著的輸入夠一整塊時都會由 frame block 接手。

沒有設定任何程式庫時，`load_model` 一律跑一般的 `.onnx`（加上 frame block），所以使用模型不需要編譯任何東西。

### 用這些選項匯出自己的 checkpoint

已發布的檔案就是用下列 `export` 旗標產生的，相容的自訂 checkpoint 也可以照用：

| 旗標 | 產生 |
|---|---|
| `--optimization portable` | 適合 CPU 的逐幀圖（batch 固定為 1），只用標準 ONNX 運算子 |
| `--optimization cpu --native-library <lib>` | 同上，再加上 `.native.onnx`（只適用 Mamba 模型） |
| `--frame-block-hops 16`（或 `32`） | `.block.onnx`（需要有 look-ahead 的浮點圖，且沒有輔助頭或 deep-filter 輸出） |
| `--quantize int8` / `int8-per-channel` | `flash` 的 int8 圖；per-channel 讓每個輸出通道有自己的 scale，寬的 VI 模型需要它 |

```bash
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/noise_suppression/config/infer_dpcrn_mamba_wide.yaml \
    egs/noise_suppression/pretrained_ckpt/dpcrn_mamba_v3.ckpt \
    /path/to/v3.onnx --dry-blend 1.0 --optimization cpu \
    --native-library build/libpuresound_ssm.so --frame-block-hops 16
```

匯出時會先拿每張附屬圖跟逐幀圖比對，才寫出檔案。int8 只檢查輸出是有限值、且在寬鬆的範圍內，
並把量到的誤差寫進 manifest。這個範圍跟品質無關，所以 int8 匯出在發布前要重新評分。
要重新匯出並驗證整個 catalog（同時更新 SHA256）：

```bash
uv run python model_zoo/reexport.py --native-library build/libpuresound_ssm.so
uv run python sdk/web/tools/build_assets.py
```

## 支援的設定

`validate_streaming_dpcrn_config` 在匯出前檢查 recipe，任何不符都丟 `ValueError`：

- `dataset.target_sample_rate: 16000`
- `ConvEncDec` encoder，Hann 窗、`sr: 16000`、`fmax: 8000`、`trainable: False`、
  `win_length <= fft_length`、`hop_length > 0`
- `features.feats_type: complex`、`drop_stft_first_bin: True`、`trainable: False`，
  不用 `include_specaug`
- `DPCRN` backbone，`input_dim == fft_length // 2`，`norm_type` 為 `cLN` / `iLN` /
  `bN2d` 之一，`skip_conv: False`，每個 down layer 都是 `stride_t: 1` 與
  `dilation_t: 1`。允許 `bN2d`，是因為 `BatchNorm2d` 在 `eval()` 下對每個（頻率、時間）
  位置套用固定的 running statistics，不帶跨幀狀態。

逐幀模型另外要求複數遮罩。它支援 inter 路徑為 LSTM 或 Mamba 區塊（`inter_type: mamba`
或 `mamba_context`）、bottleneck 的感知分帶、attention intra 路徑，以及 deep-filter
殘差頭。它拒絕 `inter_type: lstm+mamba`——那個並聯分支需要 manifest 佈局裡沒有的狀態
埠——而不是只匯出 LSTM 分支。

有兩種情況只會警告：非零的 `delay`（look-ahead，有支援，見下），以及
`transpose_delay: True`，它讓 decoder 用到未來的幀而破壞串流一致性。請維持
`transpose_delay: False`。

## Look-ahead：future-buffering 怎麼運作

**因果（`delay=[0,0,0]`）**：逐幀 graph 與離線模型一致，**零**額外延遲——除了 down/up
卷積快取與 inter 路徑的狀態，沒有別的狀態。

**Look-ahead（某些 down layer 的 `delay > 0`，例如 `[1,1,1]`）**：離線 DPCRN 透過右側
補零讓每個 down layer 看到 `delay[i]` 個未來幀。因果的逐幀模型不能往前看，所以它把**自己
的輸出延後**同樣的幀數，並把離線路徑「在未來」看到的東西存成額外狀態。串流輸出就是延後了
的離線結果。

`DpcrnStreamingState` 在因果的 `down_caches` / `up_caches` / `h_states` /
`c_states` 之外，用三塊額外狀態實現這件事：

- **`skip_caches`**——需要的 U-Net skip 連接各有一條 FIFO。第 `k` 個 down layer 的累積
  look-ahead 是 `cum[k] = sum(delay[:k+1])`，主路徑最後延後 `D = cum[-1]` 幀。從第 `k`
  層分出來的 skip 在分岔處只延後了 `cum[k]` 幀，所以它要先經過額外 `D - cum[k]` 幀的
  FIFO 才和主路徑相會；否則兩者指的是不同的離線幀。`D - cum[k] == 0` 的層不需要
  （`skip_delay_layers` 列出需要的層）。
- **`noisy_cache`**——遮罩所作用的 noisy 頻譜的 `D` 幀延遲線，讓（晚了 `D` 幀才出來的）
  遮罩與它相乘的頻譜指的是同一幀。
- **`counter`**——一個幀索引，在最初 `D` 幀期間閘住 inter 路徑的狀態
  （`warmup_frames = D`）。因果 down 路徑最初 `D` 個輸出幀是沒有離線對應的啟動暫態，所以
  模型在管線把它們排空前把下一個 inter 狀態歸零；少了這道閘，第一次真正的更新會從被污染的
  狀態開始，毀掉整條串流。

有 deep-filter 殘差頭時，`df_cache` 保存濾波器要讀的、已對齊的 noisy 低頻帶最近幾幀。

演算法延遲是 `model.streaming_delay`（等於 `model.bottleneck_delay`）幀，記在 manifest
的 `streaming_delay_frames`：已發布的 `[1,1,1]` look-ahead 是 3 幀，hop 160 下為 30 ms。
**任何離線與串流的比較都必須先依這個幀數重新對齊、並裁掉兩端**，否則延遲本身會被讀成誤差；
`verify` 兩件事都會做。`test/streaming/test_dpcrn_streaming.py` 收著因果、look-ahead、
Mamba、分帶、attention 與 deep-filter 各變體的一致性測試。

這個數字是 graph 加上的 look-ahead。一個樣本還得等它周圍的分析窗到齊，它所在的 hop 才會
輸出，所以逐幀 runtime 的輸入到輸出延遲介於 look-ahead + 窗長 − hop 到 look-ahead + 窗長
之間：已發布的幾何（30 ms look-ahead、32 ms 窗、10 ms hop）是 52–62 ms。裝置預算請以上限
為準。

## ORT runtime

`StreamingDpcrnOrt` 就是共用的 `puresound.streaming.StreamingOrt`：runtime 完全由
manifest 驅動（`processor: stft_frame_ort`，每個狀態張量都依名稱讀回），所以一個類別就
服務兩種 backbone 與每一種 inter 路徑。

```python
from puresound.streaming import StreamingOrt

runtime = StreamingOrt("model.onnx", provider="auto")   # manifest：旁邊的 model.json
runtime.reset()
out = runtime.process_samples(chunk)      # 任意 chunk 大小
tail = runtime.flush()
```

- **`reset(batch_size=1)`** 依 `manifest["state_shapes"]` 把每個狀態張量填零，並清空輸入
  緩衝與 overlap-add 累加器。波形串流只支援 batch size 1。
- **`process_samples(samples)`** 把樣本接到輸入緩衝後面，只要有完整的一個窗，就取一個
  STFT 幀、連同狀態送進 session、存下新狀態、對該幀做 iSTFT 並 overlap-add，每消耗一幀
  輸出一段 `hop_length`。任意 chunk 大小的輸出都與一次呼叫相同。非有限值的輸入樣本視為靜音：
  狀態是遞迴的，一個 NaN 會讓之後每個樣本都壞掉，直到 `reset`。
- **`flush()`** 持續餵零幀直到模型的 look-ahead 排空，串流總長恰為
  `輸入長度 + streaming_delay_frames * hop_length`：完整的輸入、晚這麼多樣本。之後
  overlap-add 只有部分覆蓋的剩餘部分對應到補零，直接丟棄。
- `provider` 可以是 `auto`（CUDA、再 CPU）、`cpu`、`cuda`、`coreml`，或 `mps`
  （CoreML 的別名）。`auto` 不選 CoreML：逐幀圖每次呼叫只跑一個 hop，在 Apple M4 上
  catalog 裡每個 DPCRN 用 CoreML 都比單一 CPU 執行緒慢 1.7–4.7 倍。明確指定 `coreml`
  仍會使用它。

## runtime 套用的 graph 後處理

追蹤出來的 graph 只含模型，後面什麼都沒有。所以兩個會形塑部署輸出的階段是**記在 manifest
裡、由 runtime 套用**的，讓只跑 graph 的部署跑的就是被評測過的系統。沒有該鍵就表示該階段
關閉。

### `recommended_inference`：dry blend

```json
"recommended_inference": {
  "dry_blend": 0.9,
  "suppression_ceiling_db": -20.0,
  "note": "out = 0.9*enhanced + 0.1*input, with the input latency-aligned ..."
}
```

`out = dry_blend * enhanced + (1 - dry_blend) * input`，輸入延後 `streaming_delay_frames`
讓兩者指同一幀。它不增加延遲，並把衰減上限封在 `20*log10(1 - dry_blend)`——0.9 時是
−20 dB——所以一個回報在這附近的殘留量到的是 blend，不是模型。
`StreamingOrt(..., postprocess_overrides={...})` 可以逐請求更改它。

### `onset_guard`：保護講話者的第一秒

```json
"onset_guard": {
  "t_arm_s": 1.0, "t_forget_s": 5.0, "tau_up_s": 0.05, "tau_dn_s": 2.0,
  "margin_db": 8.0, "floor_win_s": 2.0, "floor_rise_db_per_s": 3.0,
  "init_s": 0.2, "hangover_s": 0.2, "min_run_s": 0.1, "snap": 0.001,
  "note": "out = input, bit for bit, until a talker has been heard for 1 s ..."
}
```

由 `export --onset-guard` 寫入。串流狀態會把最後聽到的人當成前景，所以第一位講話者的第一
秒——以及停頓後下一位近講者的第一秒——可能被當成前景更換而遭衰減。在講話者被聽到持續
`t_arm_s` 的語音（高於追蹤中的噪音底 `margin_db`）之前，輸出是
`g*input + (1 - g)*enhanced` 且 `g = 1`，也就是逐位元的輸入；之後以時間常數 `tau_dn_s`
釋放給模型，安靜 `t_forget_s` 後重新上膛，保護下一次起音。它用第一秒的壓制深度換取更少的
漏字；要停在這個取捨的哪裡是產品決策（`puresound/system/onset_guard.py`）。

執行時每個 hop 的成本是一個幀能量、一個移動最小值的底噪追蹤與一步一階積分器：沒有 FFT、
沒有模型狀態、沒有任何學習出來的東西。

**一個 hop 的延遲規則。** 幀能量橫跨兩個 hop，所以 guard 的第 `t` 幀要等輸入 hop `t + 1`
到達才決定，而輸出 hop `m` 需要輸入幀 `m - streaming_delay_frames` 的增益。輸出 hop `m`
時 runtime 已收到 `m*hop_length + win_length` 個樣本，所以只要

```
streaming_delay_frames + win_length//hop_length - 2 >= 0
```

套用的增益就**正好**是離線 guard 算出的那一個，而且不增加延遲；runtime 以
`runtime.onset_guard_lookahead_hops` 暴露這個值。在 512/160 的幾何下，look-ahead 與因果的
匯出都成立——光是分析窗就涵蓋了這個延遲。窗長短於兩個 hop 又是零延遲 graph 時，會以
`ValueError` 拒絕，而不是給出錯的那一幀的增益。

guard 套用在 dry blend **之後**，因為它必須能還原整個輸入，而不只是 `1 - dry_blend` 的
輸入——這也是 `SISO.forward` 離線時的順序。請求可以拒用 manifest 記錄的 guard
（`StreamingOrt(..., onset_guard_overrides={"enabled": False})`，或 `infer` / `verify`
的 `--no-onset-guard`），也可以替換個別旋鈕。`verify` 會對它的離線參考套用同一個 guard，
所以它的一致性數字仍是 graph 自己的。

## 輔助頭

帶 `vad_head` 與/或 `background_vad_head` 的 backbone 會把它們匯出成旁路輸出
（`vad_logit`、`background_vad_logit`），列在 manifest 的 `extra_output_names`；每個頭各自
增加狀態埠。啟用它們不會改變音訊。logit 描述的是計算它的那個 bottleneck 幀，它**領先**輸出
音訊 `streaming_delay_frames`；要把它對齊到輸出的使用者必須自己算進這一段。
`StreamingOrt(..., collect_extras=True)` 會保留它們，`drain_extras()` 回傳並清空，讓長串流
維持有界。recipe `egs/voice_isolate/config/infer_dpcrn_heads.yaml` 用來載入帶這些頭的
checkpoint。

`dist_head` 刻意不匯出：它是整句 pooling 的，沒有逐幀的意義，仍只是訓練用的輔助項。

## 函式庫 API

```python
from puresound.streaming import (
    StreamingDpcrnOrt,              # 共用的 ORT runtime
    export_streaming_dpcrn_onnx,    # config + ckpt -> onnx + manifest
    load_streaming_dpcrn_model,     # torch 逐幀模型（StreamingDpcrnFrameModel）
    validate_streaming_dpcrn_config,
)
```

`export_streaming_dpcrn_onnx(config, ckpt, onnx, manifest=None, opset_version=17,
postprocess=IDENTITY, onset_guard=None)` 用 TorchScript exporter 追蹤逐幀模型，拿 ONNX 的
輸出（以及每個旁路輸出）對照 PyTorch 逐幀模型，並寫出 manifest：取樣率、FFT/窗/hop、輸入
輸出與狀態名稱、狀態形狀、`streaming_delay_frames`、`extra_output_names`、偏好的
provider，以及上述的 graph 後處理區段。

## 可攜式 SDK

只需要推論的部署使用 [`sdk/python`](../../../sdk/python/README.zh-TW.md) 裡的獨立 SDK，
它只依賴 NumPy 與 ONNX Runtime，可直接載入這些匯出（`processor: stft_frame_ort`）：

```python
from puresound_streaming import PureSoundStreamingRuntime

runtime = PureSoundStreamingRuntime("model.onnx", "model.json", provider="auto")
enhanced = runtime.process_samples(audio_float32)
tail = runtime.flush()
```

它帶有 dry blend 與 onset guard 的 NumPy 版本；`test/streaming/test_sdk_runtime.py`
把它與函式庫的 runtime 釘成逐位元相同。

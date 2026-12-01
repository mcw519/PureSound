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

## 檔案與大 chunk 的 frame block

部署時將原始 `.onnx`、manifest JSON 和同目錄的 `.block.onnx` 一起提供給 runtime。
repository runtime 與 Python SDK 在 CPU 上會等模型完成啟動，再於**本次已到的樣本**足以涵蓋整個
block 時使用 companion。VI v8、curriculum-v1、curriculum-v2 每個 block 為 32 hops，NS
Mamba v1、v2、v3 為 16 hops。NS 將 projection 和 depthwise convolution 一起運算，再按時間順序
推進 Mamba state。runtime 驗證兩張圖的 SHA256 和 ports，companion 不可用時沿用逐幀 graph。

分析窗、look-ahead 與逐包輸出時機維持原值。每 10 ms 送 160 samples 的串流會走單 hop，
無需累積更多音訊。repository runtime 若已選到 NS 原生 SSM session，會優先使用該路徑。
`flash` variant 使用各自的逐幀 graph。

```bash
uv run puresound infer noise-suppression-dpcrn-mamba-v3 \
    --input audio=input.wav --provider cpu --output audio=output.wav
```

要比較逐幀基準，在載入 Python runtime 或 SDK 前設定 `PURESOUND_ORT_FRAME_BLOCK=off`。
repository runtime 在實際跑過 block 時會回報 `frame_block_hops`。[Python SDK](../../../sdk/python/README.zh-TW.md)
也公開這個計數。[Web SDK](../../../sdk/web/README.zh-TW.md) 透過 `frameBlock` 明確傳入 companion 的 URL 或 bytes。

自訂 checkpoint 可以在 `egs/voice_isolate/scripts/streaming_onnx.py export` 加上
`--optimization portable --frame-block-hops 16`，VI 的已發布設定則是 `32`。
匯出器會先比對頻譜、recurrent state 和快取，再發布 companion。這個選項需要固定 batch 的 FP32
look-ahead graph，且沒有 auxiliary 或 deep-filter outputs。

### Apple M4 實測

音檔測試包含 waveform processing 與 flush，已排除 session 建立。逐幀 graph 用 1 個 ORT thread，
block graph 最多用 4 個。VI 用 18 秒音訊計時 5 輪，NS 用 20 秒音訊計時 4 輪，交替後端順序。

| FP32 模型 | Block 大小 | 相對逐幀的中位加速 |
|---|---:|---:|
| VI v8 | 32 hops | 2.32× |
| VI curriculum-v1 | 32 hops | 2.42× |
| VI curriculum-v2 | 32 hops | 2.42× |
| NS Mamba v1 | 16 hops | 2.03× |
| NS Mamba v2 | 16 hops | 2.10× |
| NS Mamba v3 | 16 hops | 1.83× |

## Apple Silicon 原生 DPCRN 單 hop

repository runtime 在 macOS 14 以上可從同一個函式庫載入 VI FP32 或 NS DPCRN-Mamba
v1–v3 的原生單幀算子。建置後設定 `PURESOUND_DPCRN_FRAME_LIBRARY`，再透過
`load_model(..., provider="cpu").open_stream()` 開啟串流。

```bash
uv run python -m puresound.streaming.native.build --dpcrn-frame --output build/libpuresound_dpcrn.dylib
export PURESOUND_DPCRN_FRAME_LIBRARY="$PWD/build/libpuresound_dpcrn.dylib"
```

VI 仍可用既有 `--vi-frame`、`PURESOUND_VI_FRAME_LIBRARY` 與 `benchmark_vi_realtime.py`。
啟用新路徑時，若同時指定 `PURESOUND_ORT_SSM_LIBRARY` 且既有 native SSM 載入成功，NS 會優先用它。
取消設定該變數即可使用新路徑。

NS v1–v3 和 curriculum-v2 在每次最多 160 samples 時，可在一次原生呼叫中完成 STFT、模型和
overlap-add。兩個 task 共用 CNN、intra LSTM、FFT 和狀態管理；NS 的 Mamba 算子融合 projection、
depthwise convolution、FP32 state update 與 readout。開啟 PCS、onset guard 或送入大 chunk 時，
沿用頻譜路徑。原生函式庫不可用時由標準 ONNX 處理，獨立 Python 和 Web SDK 也使用標準 ONNX。

以下指令以 10 ms 固定節拍比較 NS 原生整幀、既有 native SSM 和標準 ONNX。

```bash
uv run python -m puresound.streaming.native.build --output build/libpuresound_ssm.dylib
uv run python model_zoo/benchmark_dpcrn_realtime.py --task noise_suppression \
    --library build/libpuresound_dpcrn.dylib --reference-library build/libpuresound_ssm.dylib \
    --repeats 3 --seconds 12
```

### NS 與 VI 的 PyTorch、ONNX、原生版比較

Apple M4 上使用 PyTorch 2.14.0 和 ONNX Runtime 1.26.0，各模型跑三輪、每輪 6 秒。
以 16 kHz 單聲道 FP32 每 10 ms 送 160 samples，
同一模型的三條路徑共用音訊和發布設定，輪替執行順序。計時涵蓋 STFT、模型、overlap-add
和後處理，排除載入、flush、等待送包和每輪前 40 hops。每個模型、每條路徑計時 1,680 hops。

- **PyTorch** 從相同 checkpoint 載入 eager FP32 單幀模型，使用與 ONNX 相同的音訊串流處理。
- **標準 ONNX** 使用發布的 FP32 逐幀 graph。PyTorch 與 ONNX 都設定 1 個 intra-op thread。
- **原生優化** 使用 Apple Silicon DPCRN frame。NS 三款和 VI curriculum-v2 走原生 PCM，
  VI v8 和 curriculum-v1 走原生頻譜算子。

原生版和標準 ONNX 的波形必須通過 `atol=2e-6`、`rtol=2e-5` 的容差檢查。
PyTorch 另記錄最大波形差和超出這個容差的樣本數。

三個後端欄位均為中位數 / P99，單位為 ms。

| 模型 | PyTorch | 標準 ONNX | 原生優化 | 原生相對 PyTorch | 原生相對 ONNX |
|---|---:|---:|---:|---:|---: |
| NS Mamba v1 | 4.61 / 9.46 | 3.51 / 5.22 | 1.00 / 1.99 | 4.61× | 3.51× |
| NS Mamba v2 | 5.03 / 7.62 | 2.71 / 4.65 | 1.11 / 1.93 | 4.54× | 2.44× |
| NS Mamba v3 | 5.58 / 9.11 | 3.42 / 5.57 | 1.51 / 2.78 | 3.70× | 2.27× |
| VI v8 | 4.61 / 7.30 | 2.50 / 4.28 | 1.41 / 2.78 | 3.26× | 1.77× |
| VI curriculum-v1 | 4.21 / 7.33 | 2.99 / 4.18 | 1.57 / 2.48 | 2.68× | 1.90× |
| VI curriculum-v2 | 5.24 / 8.99 | 3.00 / 4.78 | 1.20 / 2.80 | 4.36× | 2.50× |

全部路徑都在第 4 包輸出第一個 hop，維持 480 samples 的 look-ahead。六款原生版與 ONNX 的波形
都在容差內，最大絕對差為 `2.98e-7`。VI v8 的 PyTorch 波形與 ONNX 最大絕對差為 `1.03e-5`，
每輪 96,480 個輸出樣本（含 flush）中有 154 個超出容差。其他五款的 PyTorch 波形都在容差內。

```bash
for dpcrn_task in noise_suppression voice_isolation; do
    uv run python model_zoo/benchmark_dpcrn_realtime.py --task "$dpcrn_task" \
        --library build/libpuresound_dpcrn.dylib --pytorch --repeats 3 --seconds 6
done
```

### INT8 即時串流對照

使用 Model Zoo 發布的 `flash` 動態 INT8 ONNX graph。Apple M4 和 ONNX Runtime 1.26.0
以每 10 ms 送 160 samples 的方式，比較標準 FP32 ONNX、`flash` INT8 ONNX 和原生 FP32。
同一模型使用相同音訊、輪替三種後端，每條路徑跑三輪各 6 秒，扣除暖機後計時 1,680 hops。
兩個 ONNX graph 都用 1 個 intra-op thread。

延遲欄位為中位數 / P99，單位為 ms。加速比以中位數計算。

| 模型 | 標準 FP32 ONNX | `flash` INT8 ONNX | 原生 FP32 | 原生相對 INT8 |
|---|---:|---:|---:|---:|
| NS Mamba v1 | 2.60 / 4.55 | 2.71 / 4.91 | 1.08 / 1.94 | 2.51× |
| NS Mamba v2 | 2.66 / 4.66 | 2.76 / 4.88 | 0.98 / 1.92 | 2.80× |
| NS Mamba v3 | 3.75 / 5.60 | 3.61 / 5.72 | 1.38 / 2.75 | 2.62× |
| VI v8 | 2.81 / 4.05 | 2.35 / 4.35 | 1.29 / 2.43 | 1.82× |
| VI curriculum-v1 | 2.12 / 3.88 | 2.35 / 4.47 | 1.42 / 2.43 | 1.66× |
| VI curriculum-v2 | 3.23 / 5.68 | 3.19 / 5.32 | 1.19 / 2.66 | 2.67× |

三種路徑都在第 4 包輸出第一個 hop，維持 480 samples look-ahead。各模型的 INT8 波形
相對標準 FP32 ONNX 的最大絕對差介於 `2.12e-3` 和 `1.28e-2`。

```bash
for dpcrn_task in noise_suppression voice_isolation; do
    uv run python model_zoo/benchmark_dpcrn_realtime.py --task "$dpcrn_task" \
        --library build/libpuresound_dpcrn.dylib --int8 --repeats 3 --seconds 6
done
```

### NS 單 hop 實測

Apple M4、ONNX Runtime 1.26.0，三輪各 12 秒。每 10 ms 送 160 個 samples，輪替三種後端的先後順序，
排除啟動和每輪前 40 個 hop。每個模型、每條路徑各計時 3,480 個 hop。下表的延遲
比較既有 native SSM 與新原生 PCM。

| NS 模型 | 中位數 ms | 相對既有 SSM 的加速 | 相對標準 ONNX 的加速 | P99 ms |
|---|---:|---:|---:|---: |
| Mamba v1 | 2.22 → 0.92 | 2.42× | 2.89× | 4.07 → 1.89 |
| Mamba v2 | 2.42 → 1.05 | 2.31× | 2.68× | 4.16 → 1.95 |
| Mamba v3 | 3.22 → 1.43 | 2.25× | 2.46× | 5.04 → 2.71 |

三輪分開算時，相對既有 SSM 的中位加速範圍為 v1 1.50–2.59×、v2 2.23–2.63×、v3 1.94–2.39×。
各後端都在第 4 包輸出第一個 hop、維持 480 samples 的 look-ahead，
對照標準 ONNX 或既有 SSM 的最大波形絕對差為 `1.79e-7`。

v3 另跑三輪各 12 秒，與原有 native SSM 和另一種 worker 交接方式輪替。沿用的原生 PCM
中位數快 2.34×，單輪為 2.20–2.40×，P99 由 4.97 ms 降至 2.81 ms。交接試驗允許呼叫端接手
尚未開始的工作，P99 為 2.76 ms。runtime 沿用原有 worker 交接。

### VI 既有量測

選用的 curriculum-v2 原生路徑在兩組 Apple M4 的 10 ms 長測中，相對 portable ONNX 的中位加速為
1.67–1.80×。相對上一版 Native PCM，每條路徑計時 5,920 個 hop，P99 由 3.01／3.15 ms 變為
3.06／3.21 ms。後續的 FP32 recurrent GEMV 原地累加試驗每條路徑計時 9,840 個 hop，
與選用版本的最大波形絕對差為 `1.19e-7`。runtime 沿用原有 recurrent GEMV。

## DPCRN 與 DPCRN-Mamba 的 CPU 優化

匯出時加上 `--optimization portable`，固定 batch=1，讓兩個 recurrent block
沿用 frequency-major 排列，整張圖仍使用標準 ONNX 運算子。`cpu` 會再匯出旁邊的
`model.native.onnx`，使用融合 FP32 Mamba state update／readout 的運算子。
兩條路徑沿用 checkpoint 與 state ports，不增加時間緩衝。標準主圖支援 intra LSTM
搭配單層 inter LSTM、`mamba` 或 `mamba_context`。單幀 inter LSTM 將所有頻率位置
一起計算，合併 input／hidden projection 並使用標準 ONNX gate 運算；intra 的
雙向頻率 recurrence 沿用原本訓練公式。native companion 選項適用於 Mamba inter。

在 Linux 或 macOS 上編譯 library，再匯出：

```bash
uv run python -m puresound.streaming.native.build \
    --output /path/to/libpuresound_ssm.so
uv run python egs/voice_isolate/scripts/streaming_onnx.py export \
    egs/noise_suppression/config/infer_dpcrn_mamba_wide.yaml \
    egs/noise_suppression/pretrained_ckpt/dpcrn_mamba_v3.ckpt \
    /path/to/v3.onnx --dry-blend 1.0 --optimization cpu \
    --native-library /path/to/libpuresound_ssm.so
uv run python egs/voice_isolate/scripts/streaming_onnx.py benchmark \
    /path/to/v3.onnx --provider cpu --native-ssm required \
    --native-library /path/to/libpuresound_ssm.so \
    --input_audio puresound/web/static/samples/noisy-speech.wav \
    --warmup 2 --repeats 3
```

編譯需要 C++17 compiler（`CXX`，未設定時 Linux 用 `g++`、macOS 用 `clang++`），不下載
依賴。在 x86-64 上以基線指令集編譯，載入時才依 CPU 選用 AVX2 或 AVX-512 kernel，同一份
build 可用於任何 C library 相容的 x86-64 Linux 主機。在 arm64（Apple Silicon 或 aarch64
Linux）上以 NEON 為基線；在 Apple M4 上跑 NS v1–v3，native companion 的端到端時間比
標準主圖少 7–11%。重新編譯以原子替換寫入，執行中的 session 仍使用原本載入的檔案。融合 kernel 會重排 FP32 加總，因此允許微小數值差異。
主 ONNX 不需要 compiler 或 custom library；瀏覽器／WASM 使用主圖，manifest
透過既有 web asset builder 準備。

```python
from puresound.streaming import StreamingOrt

runtime = StreamingOrt("/path/to/v3.onnx", provider="cpu",
                       native_library="/path/to/libpuresound_ssm.so",
                       native_ssm="required")
print(runtime.execution_path, runtime.native_ssm_enabled)
```

`native_ssm="auto"`（預設）在 CPU session 指定 library 後選用 native companion，
`off` 跳過這個 companion，`required` 則在無法使用時拋錯。未另外啟用 Apple Silicon 整幀路徑時，
載入失敗或關閉 native SSM 就由標準主圖處理。
也可透過 `PURESOUND_ORT_SSM_LIBRARY` 指定 library，供 Python facade／web server 使用。
推論不會觸發編譯。部署時一起放置主 ONNX、JSON 與旁邊的 native ONNX；manifest
不記錄機器專屬的 library 絕對路徑。CPU 優化 manifest 建議單執行緒，可用
`intra_op_num_threads` 或 CLI `--threads` 覆寫。

benchmark 會列出實際 graph、native 狀態、執行緒數、中位 RTF 與各輪結果。
計時包含 STFT、模型、overlap-add 與 flush，排除模型載入與暖機。v3 的算法延遲仍為
52–62 ms。model zoo 的六個 DPCRN 串流發布模型都預設使用標準 ONNX 優化圖，三個 NS
Mamba 模型另外附有 native companion。`load_model` 未指定 library 時使用主圖，
透過 `PURESOUND_ORT_SSM_LIBRARY` 指向本機編譯產物後，CPU session 可選用 native。

重新匯出並驗證整個 catalog，同步更新 SHA256：

```bash
uv run python model_zoo/reexport.py --native-library /path/to/libpuresound_ssm.so
uv run python sdk/web/tools/build_assets.py
```

### int8 量化

`export --quantize int8`（需搭配 `--optimization portable` 或 `cpu`）會把主圖與 native
companion 中 LSTM 與矩陣乘法的權重存成 int8，activation 在執行時才量化。匯出仍先嚴格驗證
浮點圖；int8 圖只檢查輸出有限且在合理範圍內，量到的誤差寫進 manifest 的 `quantization`。
這個範圍不代表品質：int8 輸出會隨圖或 kernel 的任何變動而改變，所以每次 int8 匯出都要
重跑閘門。`--quantize int8-per-channel` 讓權重的每個輸出通道有自己的 scale：運算子與大小相同，擬合更細；
寬的 voice-isolation 圖需要它才能留在界線內。catalog 裡每個 DPCRN 模型都以 `flash` variant
發布 int8 圖（`--variant flash`）。int8 的速度取決於 CPU 和模型。Apple M4 的逐 hop 結果
列於 [INT8 即時串流對照](#int8-即時串流對照)。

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

## 附註

- ONNX 模型只處理特徵幀；音訊的 STFT 與 iSTFT 刻意放在 graph 之外。
- runtime 的波形串流只支援 batch size 1。

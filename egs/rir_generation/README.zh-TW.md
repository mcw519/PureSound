# RIR 生成工具

English: [`README.md`](README.md)

本目錄提供近距／遠距語音增強所需的房間脈衝響應（RIR）生成、稽核、檢視與發佈工具。
演算法與架構細節見 [`docs/algorithms/audio/rir_realism_algorithm.zh-TW.md`](../../docs/algorithms/audio/rir_realism_algorithm.zh-TW.md)。

> **執行環境：** 請從 repo 根目錄以 `PYTHONPATH=. .venv/bin/python`（或
> `uv run python`）執行，確保已安裝套件與原生擴充 ABI 一致。

## 單一 bank item 的格式

每個項目包含一個五聲道 32-bit float WAV 與同名 JSON sidecar：

| 聲道 | 標籤 | 預設距離範圍 |
|---:|---|---|
| 0 | `near_0` | 近場講者，預設 `0.35–0.95 m` |
| 1 | `near_1` | 近場講者，預設 `0.35–0.95 m` |
| 2 | `far_0` | 遠場講者，預設 `2.05–5.5 m` |
| 3 | `far_1` | 遠場講者，預設 `2.05–5.5 m` |
| 4 | `far_2` | 遠場講者，預設 `2.05–5.5 m` |

五個聲道是同一個房間內的**獨立聲源→麥克風路徑**（不是同步麥克風陣列；陣列與
BRIR 請用 `render_spatial_rir.py`）。JSON sidecar 是資料契約的一部分（記錄
`channel_map`、距離、位準政策、聲速與出處），請勿將 WAV 與其分離。`train`、
`validation`、`test` 依房間與聲學空間切分，確保同一房間永不跨資料集外洩。

## 主要入口與選項

| 用途 | 工具 | 預設高頻 backend | 說明 |
|---|---|---|---|
| 完整建庫（生成 + QC + 發佈） | `generate_m6_bank.py` | `path-events-m4` | 訓練 bank 推薦入口（預設 `--scene-version v1`） |
| 個別生成或自訂 manifest | `generate_hybrid_rir.py` | `pyroomacoustics` | 底層產生器（可選 `--emit-m6-manifest`） |
| 麥克風陣列、FOA、BRIR | `render_spatial_rir.py` | `path-events-m4` | 同步空間響應 |

### 選擇 `--rir-algorithm`（`v2` 與 `legacy`）

- **`--rir-algorithm legacy`**（預設）：維持既有 bank 的逐位元組重現行為
  （`pytard*` 需透過 `PURESOUND_PYTARD_ROOT` 指定外部 pytARD checkout）。
- **`--rir-algorithm v2`**（新 bank 推薦）：啟用內建連續模態低頻求解與 `1/r`
  單位單極子校準、分頻兩側共用相干早場、對齊安全寬頻分數延遲、逐路徑 ISO 9613-1
  空氣吸收、依漫射損失擬合的邊界先驗、實測語音指向性 `speech_human`（搭配
  PathEvent）、逐場景自動長度規劃（`--duration` 視為下限）與 v2 QC。

## 生成訓練用 RIR bank

### 推薦的 CPU 指令（`v2`）

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/generate_m6_bank.py \
  --output-dir egs/rir_generation/exp/rir_realism/v2_bank \
  --rir-algorithm v2 \
  --backend path-events-m4 \
  --low-backend pytard-material \
  --n-rooms 1000 \
  --rir-per-room 4 \
  --num-workers 8 \
  --qc-workers 8 \
  --seed 1337 \
  --sample-rate 16000 \
  --duration 1.6 \
  --mic-placement table=0.5 free=0.35 wall=0.15
```

會在 `--output-dir` 下建立兩個目錄，且永不覆寫既有發佈目錄：

```text
<output-dir>/
├── path-events-m4_bank/       # WAV/JSON 項目、manifest、split 索引與 QC 報告
└── path-events-m4_release/    # 經稽核的 calibrated／peak-normalized variant 與 recipe
```

若執行中斷，使用相同參數重新執行即可續跑（`generate_m6_bank.py` 預設開啟 `--resume`）：
續跑僅跳過任務身分、WAV/JSON 雜湊、場景雜湊與 `rir_algorithm`/`rir_v2_render_revision`
完全相符的項目，且拒絕將不同渲染器版本的檔案混入同一個目錄。

### 常用場景與擺位參數

| 參數 | 預設（`generate_m6_bank.py`） | 說明 |
|---|---|---|
| `--scene-version` | `v1` | `v1`（`RoomSceneV2` 材質優先）或 `v0`（指定寬頻 RT60） |
| `--room-type` | `mixed` | `mixed`、`office`、`meeting_room`、`classroom` 或 `living_room`（限 `v1`） |
| `--near-dist`、`--far-dist` | `0.35 0.95`、`2.05 5.5` | 真實三維距離範圍（m）；例如 `--far-dist 1.10 3.5` 可補齊中距空缺 |
| `--mic-placement` | `free=1` | `free`、`table`、`wall`、`ceiling` 的抽取權重（`table` 須搭配 `--rir-algorithm v2` 與 PathEvent backend） |
| `--mic-surface-offset` | `0.01 0.25` | 麥克風離桌面或牆面／天花板的對數均勻距離範圍（m） |
| `--mic-height`、`--source-height` | `0.65 1.35`、`1.1 1.8` | 麥克風與講者高度範圍（m） |
| `--source-directivity` | `speech_human`（`v2` + PathEvent）／`speech_cardioid` | `omnidirectional`、`speech_cardioid` 或 `speech_human` |
| `--source-facing` | `0.35 90`（`v2`）／無 | 距離小於 `WITHIN_M` 時將講者口部限制於朝向麥克風 `MAX_DEG` 圓錐內 |
| `--duration` | `1.6` | `legacy` 為固定長度；`v2` 為逐場景最短長度（自動延長以涵蓋 T30 與 10 dB 餘裕） |

### 低頻帶 GPU 加速

僅低頻模態求解器使用 GPU；高頻帶固定在 CPU 執行。建議每張 GPU 分配一個 worker：

```bash
uv pip install cupy-cuda12x

PYTHONPATH=. .venv/bin/python egs/rir_generation/generate_m6_bank.py \
  --output-dir <out> \
  --rir-algorithm v2 \
  --n-rooms 1000 --rir-per-room 4 \
  --num-workers 2 --gpu-devices 0,1 \
  --low-backend pytard-cupy-material \
  --qc-workers 8 --seed 1337 --sample-rate 16000 --duration 1.6
```

### 快速冒煙檢查

由於 `train`、`validation`、`test` 三個切分皆不可為空，建議至少設定 12 間房：

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/generate_m6_bank.py \
  --output-dir /tmp/rir_smoke \
  --rir-algorithm v2 --n-rooms 12 --rir-per-room 1 --num-workers 1 --duration 1.6
```

### 成對 A/B 對照（`path-events-m4` vs `pyroomacoustics`）

```bash
for backend in path-events-m4 pyroomacoustics; do
  PURESOUND_M6_PILOT_ROOMS=100 \
  bash egs/rir_generation/phases/m6_bank/scripts/generate_m6_training_pilot.sh \
    "$backend" <pilot-root>
done
```

## 匯入實測 RIR 與建立混成發佈版本

公開實測語料多將 `t = 0` 設於直達到達時刻。`ingest_measured_m6_variant.py` 會將
ISO 3382-1 起始點對齊到 `floor(d / c · fs)`、隔離不合格聲道，並輸出供
`build_m6_variant_release.py` 使用的乾淨 bank：

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/ingest_measured_m6_variant.py \
  --source <corpus-view>/items \
  --bank <out>/measured_bank \
  --pruned-bank <out>/measured_pruned \
  --workers 8 --code-revision "$(git rev-parse --short HEAD)" \
  --report <out>/measured_ingest.json

PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_variant_release.py \
  --source-bank <synthetic-qc-bank> \
  --output-dir <out>/release \
  --measured-bank <out>/measured_pruned \
  --qc-workers 8
```

完成後即可解鎖 `real_native` 與 `mixed_calibrated_real` 訓練配方。

## 發佈評估與上線認證

使用保留實測房間（不與任何發佈 variant 共用房間）評估發佈版本：

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/evaluate_m6_release.py \
  --release <release> \
  --throughput-report <ev>/throughput.json \
  --acceptance-reference-bank <heldout-measured-pruned> \
  --output-report <ev>/evaluation.json
```

執行三階段認證流程以產生核准簽章與上線決策報告（`evaluate` → `approve` → `attest`）：

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_evidence.py \
  --release <release_1> --evidence-root <ev> \
  --generation-audit <bank>/rir_bank_generation_audit.json --pass evaluate

PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_evidence.py \
  --release <release_1> --evidence-root <ev> --pass approve \
  --synthetic-bank <bank> --measured-bank <measured_pruned> \
  --rebuild-release <release_2> --approver-id "<核准人>" --qc-workers 8

PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/phases/m6_bank/scripts/build_m6_evidence.py \
  --release <release_2> --evidence-root <ev> --pass attest \
  --generation-audit <bank>/rir_bank_generation_audit.json \
  --reviewer-id "<審查人>" --participants 24 --report <ev>/summary.json
```

Exit code `0` 代表可上線；`3` 代表仍有條件未滿足。未傳入 `--listening-responses`
時，聽測報告僅為 `contract_fixture` 乾跑，不計入真人實證條件。

## 在訓練中使用 bank

若使用以物理直達樣本為時間錨點的裁窗與對齊，請在 YAML 中設定
`augmentation_reverb.rir_algorithm: v2`，並將 `pregenerated` 指向發佈版本的對應
`split`（不可指向未切分的 bank 根目錄）：

```yaml
augmentation_reverb:
  used: true
  rir_algorithm: v2
  simulator:
    used: true
    source_level: true
    pregenerated:
      used: true
      bank_type: release
      folder: <output-dir>/path-events-m4_release
      recipe_id: synthetic_calibrated
      split: train
      usage_role: train
      require_production: false
```

純 symlink 難度分級 view（`build_bank_view.py`）與公開實測語料轉換
（`real_rir_to_bank.py`，支援 ACE、BRUDEX、dEchorate、DiffRIR、openSLR-28 與
BUT ReverbDB）之完整指令見
[`egs/voice_isolate/DATA_SETUP.zh-TW.md`](../voice_isolate/DATA_SETUP.zh-TW.md) §3–4。

## 檢視與視覺化

| 工具 | 用途 |
|---|---|
| `render_spatial_rir.py` | 麥克風陣列、FOA 與選用 BRIR 渲染 |
| `plot_rir.py` | 波形、Schroeder 衰減曲線、影像路徑與低頻壓力場動畫 |
| `inspect_bank.py` | 單一 RIR 目錄的 metadata 統計分佈 |
| `compare_bank_acoustics.py` | 跨 bank 的 DRR、C50、RT60 與頻譜比較 |
| `compare_modal_acoustics.py` | 低頻模態峰值、間距與 $Q$ 值統計比較 |
| `compare_analytic_acoustics.py` | 移動音源渲染器（`legacy` vs `v2`）對解析直達聲的比較 |

低頻壓力場動畫範例：

```bash
PYTHONPATH=. .venv/bin/python egs/rir_generation/plot_rir.py low-field \
  --rir <bank>/room_000349/room_000349_000000.wav \
  --backend pytard --channel 0 --t-ms 80 --gif
```

### 解析直達聲驗證（`legacy` vs `v2`）

不需要實測 RIR 的另一種比較依據。`compare_analytic_acoustics.py` 以各個
`rir_algorithm` 經 `render_dynamic_scene` 渲染多音訊號，只保留直達聲
（`max_order=0`、無晚期混響），再由 `puresound.audio.rir.validation` 與解析解
比對：每個音在發射時刻 τ（解 `|s(τ) − m| = c (t − τ)`）的相位不變，振幅依
`1/r` 與 ISO 9613-1 空氣吸收衰減。

- **移動音源：** 1、4、5.5、7 kHz，音源以 1 m/s 從 4 m 直線走近到 0.5 m，
  檢查分數延遲與都卜勒。參考解採用與渲染器相同的空氣吸收設定（`legacy`
  沒有空氣吸收）。`lag` 是延遲（取樣點），`overall` 與各頻率欄位是 SNR
  （dB），`ripple` 是渲染／參考包絡比的最大峰對峰值（dB），內插造成的振幅
  顫動會在這裡現形。兩端的包絡都經過相同的帶通與 Hilbert 轉換，因此參考解
  本身的 ripple 低於 0.002 dB；兩個渲染器約 0.01 dB 的值來自它們 32-tap
  windowed-sinc 讀取的殘差。
- **靜態音源：** 1、4、6、7 kHz，距離 3.37、4.00、4.01 m，延遲的小數部分
  分別為 0.73、0.02、0.49 取樣點；各頻率相對 `1/r` × ISO 9613-1 的位準誤差
  （dB）檢查分數延遲造成的高頻損失與空氣吸收。

```bash
PYTHONPATH=. .venv/bin/python egs/rir_generation/compare_analytic_acoustics.py \
  --output egs/rir_generation/exp/analytic_acoustics.json
```

目前結果（CPU 上數秒）：

| `rir_algorithm` | 移動 SNR (dB) | 移動 ripple (dB) | 靜態最大誤差 (dB) |
|---|---:|---:|---:|
| `legacy` | 69.2 | 0.009 | +0.33（7 kHz、4 m） |
| `v2` | 49.7 | 0.010 | 0.00 |

兩者共用同一套傳播時間映射與 32-tap windowed-sinc 讀取：關掉空氣吸收後，
`v2` 與 `legacy` 逐位元相同（腳本會印出差值）。`legacy` 的 SNR 就是這個讀取
的上限；它的靜態誤差來自缺少逐路徑空氣吸收，距離越遠越大。`v2` 的移動 SNR
受限於空氣吸收 FIR 只在整數公尺設計、中間線性內插，靜態位準則與
ISO 9613-1 一致。若出現退化，會表現為 SNR 下降、`lag` 不為零，或 `ripple`
明顯高於 0.01 dB。

### 同場景對照圖（`pyroomacoustics` vs `path-events-m4`）

重現下方圖表（同場景、`16 kHz / 1.6 s`、`calibrated`）：

```bash
for backend in pyroomacoustics path-events-m4; do
  PYTHONPATH=. .venv/bin/python egs/rir_generation/generate_hybrid_rir.py \
    --output-dir /tmp/readme_assets/$backend --n-rooms 1 --rir-per-room 1 \
    --sample-rate 16000 --duration 1.6 --scene-version v1 --room-type mixed \
    --output-mode calibrated --low-backend pytard-material \
    --high-backend $backend --seed 1423 --record-realized-metrics
done
```

![Matched Pyroomacoustics versus M4 overview](assets/overview.png)

![Matched scene reflection paths](assets/paths_ch2.png)

![Low-frequency modal pressure-field animation](assets/field_ch2.gif)

### 試聽樣本

同一句乾語音經同一 `path-events-m4` 房間的近場與遠場聲道卷積（兩段濕訊號共用相同
縮放增益，可直接聽出距離造成的 DRR 與音色變化）：

| 檔案 | 內容 |
|---|---|
| [`m4_sample_dry.wav`](assets/m4_sample_dry.wav) | 原始乾聲 |
| [`m4_sample_near_near_0.wav`](assets/m4_sample_near_near_0.wav) | 經 `near_0`（`0.45 m`） |
| [`m4_sample_far_far_2.wav`](assets/m4_sample_far_far_2.wav) | 經 `far_2`（`3.89 m`） |
| [`m4_sample_rir.wav`](assets/m4_sample_rir.wav) | 五聲道 RIR 本體 |

```bash
PYTHONPATH=. .venv/bin/python \
  egs/rir_generation/tools/audition/build_readme_sample.py \
  --rir /tmp/readme_assets/path-events-m4/room_000000/room_000000_000000.wav
```

## 目錄佈局

```text
egs/rir_generation/
├── generate_hybrid_rir.py       # 單筆／自訂混合 RIR 產生器
├── generate_m6_bank.py          # 一鍵建庫、QC 與發佈打包
├── render_spatial_rir.py        # 陣列／FOA／BRIR 渲染
├── plot_rir.py                  # 診斷繪圖與模態場動畫
├── inspect_bank.py              # Metadata 統計檢查
├── compare_*_acoustics.py       # 跨 bank 與解析解比較
├── assets/                      # 本文件連結之圖檔與音訊樣本
├── examples/                    # 可重現建庫範例配方
├── tools/                       # 輔助腳本（試聽、symlink view、實測語料轉換）
└── phases/                      # 各階段驗證腳本與設定
    └── m6_bank/scripts/         # QC、發佈、匯入、證據鏈與對照腳本
```

## 相依套件

- **完全內建（`--rir-algorithm v2`、`analytic*`、`path-events-m3`、`path-events-m4`）：**
  直接於標準 PureSound 環境執行，不需額外下載外部求解器。
- **選用相依項目：**
  - `pyroomacoustics`：僅 `--backend pyroomacoustics`／`--high-backend pyroomacoustics` 需要。
  - [pytARD](../../puresound/third_party/README.zh-TW.md) checkout（`PURESOUND_PYTARD_ROOT`）：
    僅 `legacy` 模式的 `pytard*` 低頻 backend 需要。
  - `h5py`：僅 `real_rir_to_bank.py scan dechorate|brudex` 需要。
  - `cupy-cuda12x`：選用 CUDA 加速（`pytard-cupy*`）。

```bash
pip install pyroomacoustics                    # 僅 pyroomacoustics backend 需要
pip install h5py                               # 僅 dechorate / brudex 匯入需要
uv pip install cupy-cuda12x                    # GPU 低頻加速（選配）
git clone https://github.com/gpuard/pytARD.git /path/to/pytARD
export PURESOUND_PYTARD_ROOT=/path/to/pytARD   # 僅 legacy pytard* 需要
```

## 延伸閱讀

- [`docs/algorithms/audio/rir_realism_algorithm.zh-TW.md`](../../docs/algorithms/audio/rir_realism_algorithm.zh-TW.md) — 模組架構與物理總覽。
- [`docs/algorithms/audio/hybrid_rir.zh-TW.md`](../../docs/algorithms/audio/hybrid_rir.zh-TW.md) — 混成低／高頻渲染與分頻。
- [`docs/algorithms/audio/rir_bank_v2.zh-TW.md`](../../docs/algorithms/audio/rir_bank_v2.zh-TW.md) — Bank manifest、QC、驗收與發佈契約。
- [`docs/algorithms/audio/rir_bank.zh-TW.md`](../../docs/algorithms/audio/rir_bank.zh-TW.md) — 訓練端 loader。

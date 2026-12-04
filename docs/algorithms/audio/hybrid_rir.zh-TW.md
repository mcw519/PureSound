# Hybrid RIR 渲染 — `puresound.audio.rir.render.hybrid`

English version: [hybrid_rir.md](hybrid_rir.md)

`generate_hybrid_rir` 透過低頻波動／模態求解器與高頻幾何求解器分別渲染每個聲源的
脈衝響應，再經因果分頻器合併為單一 RIR。模組分工見
[RIR 實作指南](rir_realism_algorithm.zh-TW.md)。

## 為什麼分兩段

低頻時房間呈現離散駐波模態，幾何聲學（影像源與射線追蹤）無法表示它們，而波動或
模態求解器能直接求解。高頻時模態密度已高到足以使用幾何聲學，而波動網格的運算量
大致隨最高頻率的三次方成長。混成渲染器只讓各求解器負責其準確且負擔得起的頻段。

## 使用方式

```python
from puresound.audio.rir.contracts import HybridRIRConfig
from puresound.audio.rir.render.high_frequency import PathEventFDNHighFrequencyBackend
from puresound.audio.rir.render.hybrid import generate_hybrid_rir
from puresound.audio.rir.render.low_frequency import GpuARDPytARDBackend
from puresound.audio.rir.scene.sampling import sample_material_first_rir_scene

config = HybridRIRConfig(
    sample_rate=16000,
    duration=1.6,
    output_mode="calibrated",
    rir_algorithm="v2",
)
scene = sample_material_first_rir_scene(config, seed=1337)
rir, metadata = generate_hybrid_rir(
    config,
    scene=scene,
    low_backend=GpuARDPytARDBackend(material_modal_damping=True),
    high_backend=PathEventFDNHighFrequencyBackend(),
)
# rir: torch.float32 [num_sources, num_samples]; metadata: JSON-safe dict
```

任何實作 `simulate(scene, config) -> np.ndarray [num_sources, samples]` 的物件皆
符合 `RIRBackend` 介面（`render/backend.py`）。傳入 `RoomSceneV2` 時，聲源數必須等於
`config.num_sources` 且只能有一個接收器；多接收器陣列請使用
[空間渲染器](spatial_rir.zh-TW.md)。對 `RoomSceneV2` 而言，實際聲速取自
`scene.environment.sound_speed_m_s`，而非 `HybridRIRConfig.sound_speed`。

## 設定參數

`HybridRIRConfig`（`puresound.audio.rir.contracts`）同時包含場景抽樣範圍與渲染參數：

| 欄位 | 預設值 | 說明 |
|---|---|---|
| `rir_algorithm` | `"legacy"` | `"v2"` 啟用物理渲染管線；`"legacy"` 保留既有 bank 的重現行為 |
| `sample_rate` | 48000 | 輸出取樣率，Hz |
| `duration` | 1.5 | 輸出長度，s |
| `low_fmin_hz`、`low_fmax_hz` | 20、1000 | 低頻 backend 負責的目標頻段，Hz |
| `crossover_hz` | 1000 | Linkwitz–Riley 分頻點，Hz |
| `match_crossover_energy` | `True` | 當兩頻段聲源規約不同時，在分頻點附近將低頻段縮放至高頻段位準 |
| `crossover_match_band_hz` | `None` | 能量匹配量測頻帶；`None` 表示 `[0.7, 1.3] × crossover_hz` |
| `crossover_match_target_db` | 0.0 | 匹配頻帶內低／高頻 RMS 的目標比值，dB |
| `crossover_match_gain_range` | `(1e-4, 8.0)` | 低頻匹配增益的上下限 |
| `preserve_source_convention_at_crossover` | `True` | 低頻 backend 已具備相同 `1/r` 聲源壓力尺度時略過 RMS 縮放 |
| `tail_fade_ms` | 20 | 響應尾端的 raised-cosine 平方淡出長度，ms |
| `output_mode` | `"peak_normalized"` | `"peak_normalized"` 或 `"calibrated"` |
| `normalize_peak` | 0.98 | `output_mode="peak_normalized"` 時的目標峰值 |
| `calibrated_reference_source_spl_db` | 94 | 計算 `RoomSceneV2` 換能器增益的 1 m 參考聲壓位準，dB |
| `record_realized_metrics` | `False` | 逐聲道執行並寫入 `analyze_rir` 聲學指標 |
| `num_near_sources`、`num_far_sources` | 2、3 | 總聲道數為兩者之和 |

## 渲染演算法（`rir_algorithm="v2"`）

### 1. 低頻段與單位單極子校準

低頻 backend 渲染每個聲源聲道後，`clip_rir_before_physical_arrival` 會將嚴格早於
`floor(d / c · fs)` 的樣本清零，去除有限模態截斷產生的前驅振鈴。

使用 `GpuARDPytARDBackend`（CPU 或 CuPy）時：

- **連續模態求值。** 直接在連續的聲源與接收座標（裁切於房內邊界）計算矩形房間的
  餘弦特徵函數，不再離散化至體素中心。每軸保留模態數目標涵蓋
  `max(low_fmax_hz, 2 × crossover_hz)` 且受內部 Nyquist 頻率（`low_sample_rate / 2 − 1`）
  限制，取 `div_axis = min(wanted, nyquist) + 1`，不再受舊版空間 CFL 上限約束。
  三維頻率達到或超過內部 Nyquist（`ω Δt ≥ π`）的模態與空間均勻的 `(0, 0, 0)` 模態會被
  排除（在封閉 Neumann 腔體中，速度脈衝會使零頻模態產生非物理的線性聲壓斜坡
  `4πc²n / (fs²V)`）。
- **激發與投影。** 求解器在 `t = 0` 注入單位速度脈衝（`PYTARD_EXCITATION_POLICY =
  "puresound.pytard.green_delta.v1"`），各模態權重乘以 `dt · r · sinc(ω_d dt / π)` 與
  正規化因子 `8 · Π div / V`。CPU 處理單位脈衝且不擷取壓力場時，`_project_modal_impulse_fft`
  將阻尼正弦按時間分段投影至 4 倍補零 IFFT 網格，並在最接近 FFT bin 處做 16 項泰勒
  展開（每單位模態權重截斷誤差低於 `2 × 10⁻¹⁵`）；一般激發序列、近重根、壓力場擷取或
  CuPy 執行則使用精確的時域模態遞迴。
- **物理聲壓尺度換算。** 當 `calibrate_output=True` 時，訊號經 `resample_poly` 重取樣
  至 `config.sample_rate` 後乘上 `4πc² / fs_output`，使其直達振幅對應幾何聲學的 `1/r`
  單位單極子壓力規約（`direct_path_source_convention_matched: True`）。未啟用材質
  阻尼時，可選擇自幾何到達 `round(d / c · fs)` 起套用指數 RT60 衰減包絡。

### 2. 高頻段

高頻 backend 渲染與輸出等長的各聲源聲道：

- **PathEvent backend（`path-events-m3`、`path-events-m4`）。**
  - *分數延遲：* `arrival_safe_sinc` 對直達聲以及落在直達 bin 後 15 個樣本內的反射，
    採用 40-tap 因果動量約束 FIR（`causal_wideband_kernel`）；更晚的反射採用 32-tap
    Kaiser 窗 sinc（`β = 6.0`），確保任何前振鈴都不會早於 `floor(d / c · fs)`。
  - *邊界相位先驗：* `material_absorption_relaxation_models` 將牆面吸收與向外透射
    相加作為漫射反射能量損失，透過 Paris 關係與倍頻帶擬合建立被動單極點導納模型
    （`FirstOrderRelaxationAdmittance`）。
  - *空氣吸收：* `make_path_air_absorption_filter` 針對每條路徑的實際傳播距離，在相鄰
    1 m 最小相位 ISO 9613-1 濾波器間線性內插；`path-events-m4` 的 FDN 晚場衰減則同時
    計入材質損耗與每秒大氣衰減。
- **Pyroomacoustics backend（`pyroomacoustics`）。** 裁切前移除固定的分數延遲核心
  延遲 `frac_delay_length // 2`，執行 `clip_rir_before_physical_arrival`，再套用事後
  家具衰減斜坡與散射點（`obstacles.py`）。

### 3. 換能器增益（`RoomSceneV2`）

兩個頻段皆逐聲道乘以：

```text
g_ch = 10^((L_src − L_ref + G_rx) / 20)
```

其中 `L_src` 為聲源的 `power_db_spl_at_1m`，`L_ref` 為
`calibrated_reference_source_spl_db`，`G_rx` 為接收器的 `calibration_gain_db`。

### 4. 聲源規約保留與能量匹配

當低頻 backend 回報 `direct_path_source_convention_matched=True` 且
`preserve_source_convention_at_crossover=True` 時，已校準的 `1/r` 低頻位準會原樣保留；
若 `match_crossover_energy=True`，metadata 仍會計算並寫入
`unapplied_low_band_rms_gain_by_channel` 作為診斷資訊。若未共用規約或關閉保留旗標，
`match_low_band_to_high_band` 會在 `effective_crossover_match_band`（預設
`[0.7, 1.3] × crossover_hz`）對**尚未經過分頻濾波**的兩支輸入取相同帶通 RMS 比值，
在夾限後縮放低頻輸入。

### 5. 相干早場共用與 Linkwitz–Riley 分頻器

- **相干早場共用。** 當 `GpuARDPytARDBackend`（`amplitude=1.0`、規約相符、未套用
  RMS 縮放）搭配 `PathEventHighFrequencyBackend` 渲染 `RoomSceneV2` 時，
  `_share_coherent_early_field` 會將 PathEvent 的寬頻相干早場聲壓同時送入分頻器兩側——
  區間延續至 FDN 轉換起點（純 `path-events-m3` 則為直達後 16 ms），前提是 `max_order`
  足以涵蓋 sinc 支撐落入該區間的所有鏡像源（`shoebox_order_within_radius`）。對於無家具、
  全向收發且 FDN 轉換區間無階數遺漏或牆邊／牆角排除路徑的房間，兩側在整個轉換窗內共用
  加權相干聲壓 `gP`：低頻輸入為 `gP + (1 − g)M`，高頻輸入為 `gP + D`（`M` 為模態
  聲壓，`D` 為漫射 FDN 訊號）；其餘情況則以 4 ms raised-cosine 權重平滑切回 `M`。
  每個聲道的共用方式與回退原因記於 `bands.low.coherent_early`。
- **四階 Linkwitz–Riley 分頻器。** 兩頻段分別經過兩級因果二階 Butterworth（`sosfilt`）
  低通與高通後相加。因果 LR4 對相同輸入相加精確為全通響應，因此共用的相干早場聲壓能
  無失真通過。分頻直接採用物理到時，不做啟發式相位擬合（避免把短窗內的有限模態頻寬
  誤判為延遲），並於尾端淡出前將 `interference_db_at_crossover_by_channel` 寫入 metadata。

### 6. 尾端淡出與輸出校準

最後 `tail_fade_ms` 乘上終止於零的 raised-cosine 平方窗。`output_mode="peak_normalized"`
將所有聲道同比例縮放至 `max |h| = normalize_peak`；`"calibrated"` 不做正規化，振幅完整
保留聲壓位準、距離衰減與跨房間音量差異。

## Backend 一覽

| CLI 名稱 | 類別 | 說明 |
|---|---|---|
| `pytard` | `GpuARDPytARDBackend` | CPU 模態求解器搭配寬頻 RT60 包絡 |
| `pytard-material` | 同上，`material_modal_damping=True` | 由表面材質導出逐模態阻尼（[模態阻尼](modal_damping.zh-TW.md)）；需 `RoomSceneV2` |
| `pytard-cupy`、`pytard-cupy-material` | `GpuARDPytARDCuPyBackend` | 使用 CuPy 的 GPU 版本 |
| `analytic`、`analytic-material` | `AnalyticModalLowFrequencyBackend` | 輕量級矩形模態探針，供測試與快速驗證 |
| `analytic-impedance` | `ImpedanceModalLowFrequencyBackend` | 依明確邊界 JSON 求解複數阻抗模態（[阻抗量測](impedance_measurements.zh-TW.md)） |
| `pyroomacoustics` | `PyroomacousticsHighFrequencyBackend` | 影像源加射線追蹤（20,000 rays）；須透過 `set_rng_seed` 才能逐位元組重現 |
| `path-events-m3` | `PathEventHighFrequencyBackend` | 相干 PathEvent，含邊界濾波、指向性、空氣吸收與物件可見性 |
| `path-events-m4` | `PathEventFDNHighFrequencyBackend` | PathEvent 早場加 multiband FDN 晚場（[晚場耦合](rir_late_coupling.zh-TW.md)） |

`v2` 的 `pytard*`、`analytic*` 與 `path-events-*` backend 皆完全內建於 PureSound，不需
額外下載外部求解器；`legacy` 的 `pytard*` 則須設定 `PURESOUND_PYTARD_ROOT` 指向
[pytARD](../../../puresound/third_party/README.zh-TW.md) checkout。

## 因果性與 Metadata

每個階段皆保證嚴格早於 `floor(d / c · fs)` 的樣本為零並保留到達樣本本身：低頻在因果
低通前截斷、PathEvent 核不早於直達 bin、FDN 保留轉換前所有樣本，消費端亦可透過
`RIRArray.violates_causality` 驗證。讀取既有 RIR 檔案的物理聲速請使用
`resolve_sound_speed(metadata)`（優先取 `scene.environment.sound_speed_m_s`，缺少時
回退至 `config.sound_speed`）。與剛壁影像源及波動參考解的比對驗證位於
`test/rir/test_rir_modal_reference.py`、`test/rir/test_rir_crossover_phase.py` 與
`test/rir/test_rir_directional_early_field.py`。

## 舊版相容行為（`rir_algorithm="legacy"`）

預設 `rir_algorithm="legacy"` 保留既有 RIR bank 的位元一致重現：

| 項目 | `v2` | `legacy` |
|---|---|---|
| 低頻模態求解 | 連續餘弦特徵函數、`4πc² / fs` 單極子校準、無空間 CFL 限制 | 體素 DCT-II 網格（須 `PURESOUND_PYTARD_ROOT`）、空間 CFL 上限、峰值校準（`calibration_peak`） |
| 分頻能量匹配 | 規約相符時略過；否則於未濾波輸入上量測 | `match_crossover_energy=True` 時一律套用，於 LR 濾波後訊號上量測 |
| 早場共用 | 規約相符時分頻兩側共用 PathEvent 相干早場 | 低／高頻各自獨立輸入 |
| PathEvent 分數延遲 | `arrival_safe_sinc`（40-tap 因果 FIR + 32-tap Kaiser sinc） | 三階因果前向 Lagrange |
| Pyroomacoustics 對齊 | 移除固定 `frac_delay_length // 2` 延遲後於 `floor(d / c · fs)` 截斷 | 估計中位數峰值跨檻偏移後截斷 |

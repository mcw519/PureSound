# RIR 實作指南

English version: [rir_realism_algorithm.md](rir_realism_algorithm.md)

本頁把房間脈衝響應（RIR）生成堆疊對應到實作它的模組，並連到各階段的詳細說明頁面。
指令與配方見 [RIR 生成指南](../../../egs/rir_generation/README.zh-TW.md)；套件分層與
import 邊界見 [RIR 套件佈局](rir_package_layout.zh-TW.md)。

## 管線

```text
RoomSceneV2（尺寸、表面材質、環境、換能器、物件）
  ├─ 低頻 backend（模態／波動）                               ─┐
  ├─ 高頻 backend（PathEvent [+ FDN] 或影像源／射線追蹤）      ─┤
  └─ 因果截斷、規約／能量檢查、LR4 分頻器                       ◄┘
       ├─ 選用：麥克風陣列、FOA、BRIR（空間渲染器）
       └─ 32-bit float WAV + JSON sidecar → manifest → QC → release → loader
```

| 階段 | 模組 | 參考文件 |
|---|---|---|
| 資料契約、`HybridRIRConfig`、陣列介面 | `puresound.audio.rir.contracts` | [Hybrid RIR](hybrid_rir.zh-TW.md) |
| 場景 schema、材質目錄、抽樣 | `puresound.audio.rir.scene` | [Scene schema](rir_scene_v2.zh-TW.md) |
| 空氣吸收、阻抗、波動參考解 | `puresound.audio.rir.physics` | 見下；[阻抗先驗](impedance_priors.zh-TW.md)、[模態驗證](modal_validation.zh-TW.md) |
| 相干反射路徑 | `puresound.audio.rir.path_events` | 見下；[PathEvent 設計取捨與限制](path_event_audit.zh-TW.md) |
| Backend、分頻、耦合、空間組裝 | `puresound.audio.rir.render` | [Hybrid RIR](hybrid_rir.zh-TW.md)、[晚場耦合](rir_late_coupling.zh-TW.md)、[Multiband FDN](multiband_fdn.zh-TW.md)、[空間 RIR](spatial_rir.zh-TW.md) |
| 聲學指標與歸因分解 | `puresound.audio.rir.metrics` | [RIR 指標](rir_metrics.zh-TW.md)、[歸因分解](rir_attribution.zh-TW.md) |
| 實測房間校準 | `puresound.audio.rir.calibration` | [量測活動](rir_measurement_campaign.zh-TW.md) |
| Bank 格式、QC、發佈與訓練 loader | `puresound.audio.rir.bank` | [RIR bank 格式](rir_bank_v2.zh-TW.md)、[Bank loader](rir_bank.zh-TW.md) |

訓練階段只會 import `puresound.audio.rir.bank.loader`；生成、QC 與發佈打包都在離線完成。

## 場景表示

`RoomSceneV2` 以物理成因而非指定 RT60 描述房間：七個倍頻帶的表面材質頻譜
（125 Hz – 8 kHz）、面積加權的牆面區塊（窗戶、門）、環境條件（溫度、相對濕度、
氣壓與推導聲速）、換能器姿態／指向性／SPL，以及室內的垂直柱體物件。各倍頻帶的
Sabine 預測 RT60 由有效邊界損失導出。詳見 [Scene schema](rir_scene_v2.zh-TW.md)。

## 物理基礎元件

- **大氣傳播（`physics/propagation.py`）。** 依溫度、相對濕度與氣壓計算 ISO 9613-1
  空氣衰減（dB/m）。`minimum_phase_air_absorption_filter` 設計因果最小相位 FIR
  （預設從 129-tap 線性相位原型取 65 taps）。`make_path_air_absorption_filter`
  在相鄰 1 m 濾波器間線性內插以套用至每條路徑的實際距離（`v2` PathEvent 渲染使用）；
  `apply_air_absorption` 則依直達距離對整個聲道濾波。`air_adjusted_rt60_s` 將邊界衰減
  與傳播損耗合併：`60 / (60 / RT60 + a(f) · c)`。
- **邊界阻抗（`physics/impedance/`）。** 被動有理導納模型
  （`FirstOrderRelaxationAdmittance`）、保留相位的先驗、阻抗管換算、量測匯入與擬合、
  可分離三維 Robin 特徵值求解。詳見[阻抗先驗](impedance_priors.zh-TW.md)與
  [阻抗量測](impedance_measurements.zh-TW.md)。
- **波動參考解（`physics/wave/`）。** 用來驗證模態 backend 與校準共用自由場 `1/r`
  聲源規約（`source_convention.py`）的三維交錯網格 FDTD 參考求解器。詳見
  [模態驗證](modal_validation.zh-TW.md)。

## PathEvent 路徑事件

`puresound.audio.rir.path_events` 明確保存每條幾何路徑——傳播距離、分數延遲、依序
經過的牆面、入射角餘弦、複數聲壓增益頻譜與選用的頻率相依頻帶增益——使傳播延遲
與邊界相位不會被重複計算：

| 步驟 | 模組 | 行為 |
|---|---|---|
| 鏡像源格點 | `generator.py` | 枚舉至 `max_order` 階的有序 shoebox 鏡像並計算角度相依複數邊界增益；`v2` 中當麥克風在物件頂面上方 0.30 m 內時，會額外加入頂面鏡像反射（`receiver_support_reflector`） |
| 邊界相位先驗 | `schema.py` | `material_absorption_relaxation_models` 建立被動單極點 `FirstOrderRelaxationAdmittance`：`v2` 透過 Paris 關係擬合漫射倍頻帶損耗，`legacy` 則使用法向入射端點 |
| 物件可見性與遮擋 | `geometry.py`、`occlusion.py` | 嚴格線段與垂直柱體相交測試（`puresound.closed_vertical_prism_segment_visibility.v1`），或選用連續的 Fresnel–Kirchhoff 三分之一倍頻帶屏風衰減（`occlusion_model="fresnel_kirchhoff"`） |
| 交互作用 | `interactions.py` | 物件穿透與有界刀緣繞射；`legacy` 將一階牆面反射拆分為 `(1 − s)` 鏡面與 `s / N` 散射分支，而 `v2` 維持牆面鏡面反射，把擴散傳輸交由 FDN 處理 |
| 指向性 | `directivity.py` | 一階壓力指向性（`cardioid`、`hypercardioid`、`figure_eight`）以及 Monson et al. (2012) 實測語音倍頻帶指向性（`speech_human`） |
| 頻帶濾波器 | `band_filter.py` | 將 `PathEvent.band_gain` 轉成 128-tap 因果最小相位 FIR |
| 路徑渲染 | `renderer.py`、`fractional_delay.py` | `v2` 使用 `arrival_safe_sinc`（近直達窗採 40-tap 因果 FIR，其餘採 32-tap Kaiser sinc），`legacy` 使用前向 Lagrange；搭配被動數位邊界濾波器與逐路徑空氣吸收 |

設計細節與選用選項見 [PathEvent 設計取捨與限制](path_event_audit.zh-TW.md)；移動聲源的
渲染見[移動聲源渲染](dynamic_scene.zh-TW.md)（`render/dynamic.py`）。

## 低頻 backend

`puresound.audio.rir.render.low_frequency`：

| Backend | 類別 | 模型 |
|---|---|---|
| `pytard`、`pytard-cupy` | `GpuARDPytARDBackend`、`GpuARDPytARDCuPyBackend` | 積分保留的矩形房間餘弦模態（`v2` 採連續座標求值與 `4πc² / fs` 單位單極子校準；`legacy` 採體素 DCT 與峰值校準），並可套用全域 RT60 衰減包絡 |
| `pytard-material`、`pytard-cupy-material` | 同上，`material_modal_damping=True` | 以房間表面材質導出的逐模態衰減取代全域 RT60 包絡（[模態阻尼](modal_damping.zh-TW.md)） |
| `analytic`、`analytic-material` | `AnalyticModalLowFrequencyBackend` | 具互易性的輕量級矩形特徵函數模態探針，供測試與快速驗證使用 |
| `analytic-impedance` | `ImpedanceModalLowFrequencyBackend` | 依明確六面牆導納設定求解的複數阻抗 Robin 模態 |

## 高頻 backend

`puresound.audio.rir.render.high_frequency`：

| Backend | 類別 | 模型 |
|---|---|---|
| `pyroomacoustics` | `PyroomacousticsHighFrequencyBackend` | 依有效邊界頻譜執行 shoebox 影像源與隨機射線追蹤；移除固定濾波延遲（`v2`）或中位數直達偏移（`legacy`）後，以事後方式套用家具遮蔽斜坡與散射點（`obstacles.py`）。僅在 `set_rng_seed` 同時固定 NumPy 與 libroom 時具決定性 |
| `path-events-m3` | `PathEventHighFrequencyBackend` | 決定性渲染至 `max_order` 階的相干 PathEvent，含因果邊界濾波、指向性、交互作用與空氣吸收 |
| `path-events-m4` | `PathEventFDNHighFrequencyBackend` | 以 PathEvent 渲染早場，並耦合至決定性 multiband FDN 晚場（[晚場耦合](rir_late_coupling.zh-TW.md)、[Multiband FDN](multiband_fdn.zh-TW.md)） |

## 混成組裝

`render/hybrid.py::generate_hybrid_rir` 串接低頻與高頻渲染：裁去 `floor(d / c · fs)`
之前的數值前驅（`render/crossover.py`）、套用 `RoomSceneV2` 換能器增益、在 `v2` 規約
相符時讓分頻點兩側共用相干早場聲壓、通過因果四階 Linkwitz–Riley 分頻器相加、套用
尾端淡出，並輸出 `calibrated` 或 `peak_normalized` 的 float32 RIR。詳見
[Hybrid RIR](hybrid_rir.zh-TW.md)。

同步麥克風陣列、一階 Ambisonics（FOA）與雙耳房間脈衝響應（BRIR）則由
`render/spatial.py` 獨立提供（[空間 RIR](spatial_rir.zh-TW.md)）。

## Policy 字串

各階段將版本化的 policy 字串寫入 item metadata，使每條 RIR 都能追溯其確切的物理模型：

| Policy | 適用範圍 |
|---|---|
| `rir_scene.v2`、`puresound-materials.v1` | 場景 schema 與材質目錄 |
| `puresound.iso9613_1.minimum_phase_direct.v2`、`puresound.iso9613_1.minimum_phase_path.v1` | 直達距離與逐路徑空氣吸收 FIR |
| `puresound.causal_forward_lagrange.v1`、`puresound.causal_wideband_least_squares.v1`、`puresound.path_event_arrival_safe_sinc.v1` | PathEvent 分數延遲核 |
| `puresound.material_absorption_relaxation_prior.v1`、`puresound.diffuse_absorption_relaxation_prior.v3` | 被動單極點邊界導納先驗 |
| `puresound.closed_vertical_prism_segment_visibility.v1`、`puresound.fresnel_kirchhoff_screen.v1` | 物件可見性與連續遮擋 |
| `puresound.dynamic_geometric_fdn.v2.1` | 移動聲源渲染器 |
| `puresound.pytard.green_delta.v1` | 模態求解器脈衝激發 |
| `puresound.multiband_fdn.v2`、`puresound.path_event_fdn_coupling.v1` | Multiband FDN 與早／晚場耦合 |
| `puresound.spatial_room_rir.v1`、`puresound.spatial_late_field.v1`、`puresound.ambisonic_binaural_decoder.v1` | 空間陣列、FOA 與 BRIR 渲染 |
| `puresound.rir_bank.v2`、`puresound.m6_split.sha256_acoustic_space.v1`、`puresound.rir_bank_qc.physical.v1`、`puresound.rir_bank_qc.physical.v2`、`puresound.rir_bank_release.v1` | Bank manifest、空間互斥切分、QC 與發佈 |
| `puresound.measured_time_origin.iso3382_onset_to_geometric_arrival.v1` | 實測 RIR 時間原點對齊 |

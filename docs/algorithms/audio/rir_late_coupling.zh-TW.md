# PathEvent–FDN 晚場耦合 — `puresound.audio.rir.render.coupling`

English version: [rir_late_coupling.md](rir_late_coupling.md)

把單一聲道的相干 PathEvent 早場接到 [Multiband FDN](multiband_fdn.zh-TW.md)
晚場尾段。它是 `PathEventFDNHighFrequencyBackend`（`path-events-m4`）的核心，也由
[空間渲染器](spatial_rir.zh-TW.md) 共用於同步麥克風陣列。Policy 字串：
`PATH_EVENT_FDN_COUPLING_POLICY = "puresound.path_event_fdn_coupling.v1"`。

## 為什麼要耦合早場與 FDN

影像源列舉能精確描述可檢視的直達與早期反射，但在高階之後路徑逐漸稀疏並停在
`max_order`。相對地，FDN 能以固定計算成本產生密集且呈指數衰減的漫射尾段，但沒有
特定早期幾何結構。耦合在混合時間之前完整保留 PathEvent 早場，之後平滑切換為
能量匹配的 FDN 響應。

## API 介面

```python
from puresound.audio.rir.render.coupling import couple_path_event_rir_with_fdn

result = couple_path_event_rir_with_fdn(
    path_event_rir,
    sample_rate,
    direct_sample,
    target_rt60_s_by_hz,
    *,
    mixing_time_s=0.024,
    transition_duration_s=0.016,
    delay_line_count=16,
    seed=0,
    filter_order=4,
    directional_decay=None,
    rir_algorithm="legacy",
    complete_until_sample=None,
)
# result: PathEventFDNCouplingResult(
#   rir, coherent_component, diffuse_component,
#   early_weight, late_weight, design, metadata
# )
```

`direct_sample` 為幾何直達樣本索引；`target_rt60_s_by_hz` 將倍頻中心頻率（Hz）
對應至目標 RT60（s）。

## 耦合演算法（`rir_algorithm="v2"`）

1. **轉換窗（`transition_samples`）。** 中心位於 `n_c = n_d + round(t_mix · fs)`、
   寬度 `W = max(2, round(t_trans · fs))`、起點 `n_s = max(n_d + 1, n_c − W // 2)`
   （僅在超出尾端時往左移；若 RIR 短到在 `n_d` 之後放不下轉換窗則拋出例外）。
2. **等功率交叉淡變（`equal_power_transition_weights`）。** 在 `[n_s, n_e]` 內取
   `w_e = cos φ` 與 `w_l = sin φ`（`φ ∈ [0, π/2]`），滿足 `w_e² + w_l² = 1`；
   `n_s` 之前為 `w_e = 1, w_l = 0`，`n_e` 之後為 `w_e = 0, w_l = 1`。
3. **FDN 激發。** 依 `target_rt60_s_by_hz`、`mixing_time_s` 與 `seed` 設計決定性
   [Multiband FDN](multiband_fdn.zh-TW.md)，並以 `h_pe · w_e` 驅動：讓直達與早期反射
   成為 FDN 狀態的種子，而轉換點之後稀疏的影像路徑不會持續注入相干梳狀染色。
4. **逐頻帶能量目標（`complete_path_tail_energy_target`／回退）。**
   影像源在最低 FDN 倍頻帶以下會累積近直流能量（該部分不屬於任何 FDN 頻帶且會被
   混成分頻器濾除），因此 `v2` 在最低倍頻帶下緣 `f₁ / √2` 以上為每個 FDN 頻帶獨立
   計算目標能量與增益：
   - `H` 為截止頻率 `f₁ / √2`、階數 `filter_order` 的因果 Butterworth 高通濾波器；
     `P_b` 為 FDN 的功率互補分割濾波器（`Σ_b |P_b|² = 1`）。
   - 當呼叫端傳入不早於 `n_e` 的 `complete_until_sample`（`n_k ≥ n_e`）時，所有
     受 `max_order` 省略的影像路徑皆在 `n_k` 或之後才開始，因此 `P_b H h_pe` 在
     `[n_s, n_k)` 內是完整的影像源總和。目標能量直接累計 `[n_s, n_k)`，並將 `n_k`
     前最後 `50 ms`（`W` 個樣本）的能量 `E_w` 依該頻帶衰減率
     `α_b = 6 ln(10) / (RT60_b · fs)` 精確指數延續至結尾剩餘的 `R` 個樣本：

     ```text
     E_continuation = E_w · (1 − e^{−α_b R}) / (e^{α_b W} − 1)
     ```

   - 若未提供 `n_k` 或 `n_k < n_e`（例如最高階數在交叉淡變結束前就已開始漏掉路徑），
     則改用 `extrapolated_path_tail_energy_target`：累計已渲染 `P_b H h_pe` 至最後
     一個有效事件（於未濾波的 `h_pe` 上定位以免濾波振鈴移動視窗）並以 `RT60_b` 外推
     至結尾，同時在 metadata 記錄 `path_tail_fallback`。
5. **逐頻帶正根求解（`_band_energy_preserving_gains`）。** 令高通後的相干早場為
   `c = H (h_pe · w_e)`、頻帶相干部分為 `c_b = P_b c`、高通後的頻帶 FDN 尾段為
   `f_b = H (FDN_b · w_l)`，對每個頻帶求解正二次根 `g_b`：

   ```text
   ‖c_b‖² + 2 g_b ⟨c, f_b⟩ + g_b² ‖f_b‖² = E_b
   ```

   Metadata 會記錄各頻帶能量項與整體 `relative_energy_error`。
6. **合成輸出。** `h = h_pe · w_e + Σ_b g_b (FDN_b · w_l)`。在 `n_s`（含）之前的每個
   樣本皆與原始 `h_pe` 完全一致（`pre_transition_max_abs_error`）。

## 方向性射線能量傳輸（`render/directional_decay.py`）

單一 Sabine RT60 假設房間混合均勻且呈單指數衰減；然而當吸音集中於部分表面（例如
高吸音地板／天花板配低吸音側牆）時，水平掠射射線衰減得比斜向射線慢得多，晚期會
呈現多斜率衰減曲線。

在 `v2` 中，對於**無物件、收發皆全指向且啟用牆面散射**（`include_scene_interactions=True`）
的矩形房間，`PathEventFDNHighFrequencyBackend` 會從每個聲源發射 2,048 條打亂的
Sobol 射線（涵蓋 62.5 Hz 至 Nyquist 的 25 個對數頻點）來估計房間平均能量包絡
（`estimate_directional_decay`）：

- **牆面反射與互易漫射核。** 射線以入射角餘弦 `μ` 撞擊歸一化導納 `Y(f)`、散射
  係數 `s(f)` 的牆面時，反射功率比例為 `R = |(μ − Y) / (μ + Y)|²`；其中 `1 − s`
  做鏡面反射，`s` 依漫射核 `s R(μ_i) R(μ_o) / (π R̄)`（`R̄ = 2 ∫₀¹ μ R(μ) dμ`）
  散射至出射方向（以無複數除法的拒絕法抽樣）。該核積分恰好等於 `s R(μ_i)` 且
  滿足入射／出射互易對稱；每條射線保留功率 `R`，並在啟用空氣吸收時依實際行進距離
  套用 ISO 9613-1 衰減。
- **系統重抽樣與頻帶積分。** 當有效射線數低於初始數量一半時，系統重抽樣會在精確
  守恆總能量的前提下重新配置射線。全向單位單極子功率密度 `4πc / (V · fs)` 透過
  `fdn_band_power_weights` 積分進中心頻率 ≥ `crossover_hz` 的 FDN 頻帶。
- **包絡成形（`apply_directional_decay`）。** 對分頻點以上的有效頻帶，依混合時間
  區塊中心計算載波對數功率包絡，在轉換後以平滑 `sin²` 斜坡調整至射線傳輸目標功率，
  並將修正量在 `first_center / √2` 處做高通濾波，避免能量洩漏至低頻帶。

## 在 `PathEventFDNHighFrequencyBackend` 中的使用方式

`PathEventFDNHighFrequencyBackend` 繼承自 `PathEventHighFrequencyBackend` 並自動
配置耦合參數：

- **目標 RT60。** 在 `v2` 透過 `scene.predicted_octave_rt60_s(include_transmission=True)`
  取得（計入牆面吸收與向外透射），再以 `air_adjusted_rt60_s` 加入大氣衰減，並保留
  低於 Nyquist 且 ≥ `max(minimum_fdn_center_hz, 0.5 × crossover_hz)`（預設 500 Hz）
  的倍頻帶。
- **完整鏡像界限。** `complete_until_sample = ⌊r / c · fs⌋ − 15`，其中 `r` 為超過
  `max_order` 的最近鏡像距離（`shoebox_first_image_above_order_distance`，若有桌面
  反射則取接收點與鏡像點之較小距離），扣除 windowed sinc 半寬 16 個樣本的支撐偏移。
- **決定性逐聲道種子。** 由 `(fdn_seed, scene_id, source_index)` 的 BLAKE2b 雜湊
  產生，使同一房間不同聲源保有獨立但完全可重現的晚期尾段。

`generate_hybrid_rir.py` 提供 `--fdn-mixing-time-ms`（預設 24）、`--fdn-transition-ms`
（預設 16）、`--fdn-delay-lines`（預設 16）與 `--fdn-seed`（預設 20260731）。

## 舊版模式（`rir_algorithm="legacy"`）

選擇 `rir_algorithm="legacy"` 時：

- `predicted_octave_rt60_s` 只計入吸收（不含向外透射）。
- 耦合僅對未分頻的整段轉換後尾段求解單一純量增益 `g`（以最後渲染事件呼叫
  `extrapolated_path_tail_energy_target`），不使用 `complete_until_sample` 或方向性
  射線成形。

## 驗證

- `test/rir/test_rir_late_coupling.py`：驗證轉換前精確保留、逐頻帶與全頻帶能量
  匹配、完整區間與交叉淡變內回退行為、長 RT60 外推、射線傳輸能量守恆與多斜率衰減，
  以及隨機種子決定性。
- `test/rir/test_hybrid_rir.py`：完整後端耦合與 metadata 序列化驗證。

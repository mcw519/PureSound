# PathEvent 設計取捨與模型限制

English version: [path_event_audit.md](path_event_audit.md)

本頁說明 `puresound.audio.rir.path_events` 的演算法設計細節、物理假設與可選模型，
由靜態 PathEvent backend（`path-events-m3`、`path-events-m4`）、
[空間渲染器](spatial_rir.zh-TW.md) 與[移動聲源渲染器](dynamic_scene.zh-TW.md) 共用。

## 1. 分數延遲（Fractional-delay）核

`path_events/renderer.py`、`path_events/fractional_delay.py`。

渲染抵達於連續延遲 `τ · fs = N + μ` 的路徑時，必須在「嚴格因果支撐（`N` 之前為零）」
與「近 Nyquist 的平坦幅度／線性相位響應」之間取得取捨：

| 方法 | 支撐起點 | 特性 | 使用情境 |
|---|---|---|---|
| `"lagrange"`（三階） | `N` | 嚴格前向因果支撐；高於 `~0.4 × Nyquist` 時高頻衰減與漣波隨 `μ` 變動 | `legacy` 靜態 PathEvent 預設 |
| `"causal_wideband"`（40 taps） | `N` | 約束前四階矩的因果最小平方 FIR，於接近 Nyquist 處平滑轉向全通目標；穩定控制分頻帶內的振幅與相位 | `"arrival_safe_sinc"` 中的近直達路徑 |
| `"windowed_sinc"`（32 taps，Kaiser `β = 6.0`） | `N − 15` | 所有小數延遲 `μ` 在 `0.875 × Nyquist` 以內誤差皆低於 ±0.01 dB；對稱核會在 `N` 前產生 15 個樣本前振鈴 | 移動聲源渲染器，以及 `"arrival_safe_sinc"` 的較晚反射 |
| `"arrival_safe_sinc"` | `≥ N_direct` | 對直達聲與 `N − N_direct < 16` 的早反射使用 `"causal_wideband"`，之後的所有反射切換為 `"windowed_sinc"` | `v2` 靜態 PathEvent（`PathEventHighFrequencyBackend`、`PathEventFDNHighFrequencyBackend`） |

`arrival_safe_sinc` 確保整條 RIR 在幾何直達 bin `N_direct` 之前嚴格為零，同時讓
直達後至少 16 個樣本起的所有反射享有 windowed sinc 的平坦高頻響應（由
`test/rir/test_rir_path_band_effects.py` 驗證）。

## 2. 聲源與接收端指向性

`path_events/directivity.py`。

- **一階壓力指向性**（`cardioid`、`speech_cardioid`、`hypercardioid`、
  `figure_eight`）：與頻率無關的實數增益 `α + (1 − α) · (forward · direction)`。
  其中 `speech_cardioid`（`α = 0.5`）在講者正後方於全頻帶形成 `-∞ dB` 零點。
- **實測語音指向性**（`speech_human`）：採用 Monson, Hunter & Story (JASA 2012,
  Table I) 於 125 Hz – 8 kHz 量測的水平面倍頻帶指向性表（每 15° 內插並對嘴軸作
  軸對稱延伸），透過 `PathBandGain` 與 128-tap 因果最小相位 FIR 實現
  （`path_events/band_filter.py`）。

所有 PathEvent backend 皆支援上述指向性；`PyroomacousticsHighFrequencyBackend` 僅支援
一階指向性並拒絕 `speech_human`。在 `generate_hybrid_rir.py --rir-algorithm v2`
搭配 PathEvent 高頻 backend 時，`--source-directivity` 預設為 `speech_human`。

## 3. 物件遮擋、繞射與支撐面反射

`path_events/geometry.py`、`path_events/interactions.py`、`path_events/occlusion.py`。

室內物件（`SceneObject` 垂直柱體）可選用兩種互斥的交互模型：

| 選項 | 行為 | 限制 |
|---|---|---|
| `include_scene_interactions=True`（靜態預設） | 硬可見性測試將穿過物件的反射標為不可見（`visible=False`）；直達聲被遮擋時改為生成直穿穿透路徑（`√Πτ`）與最多兩條最短垂直邊緣繞射路徑（於 1 kHz 計算 `0.5 √(1 − α − τ) / √(1 + v²)`） | 陰影邊界有步階跳變；未計入物件頂緣繞射，且繞射係數不隨頻率變化 |
| `occlusion_model="fresnel_kirchhoff"`（移動聲源預設、靜態選用） | 對每條路徑的每段線段依 Babinet 矩形屏風公式計算 Fresnel–Kirchhoff 繞射損耗，對各三分之一倍頻帶內能量平均後作為連續 `PathBandGain` | 將物件簡化為薄矩形屏風；不含物件側面反射，且在約 250 Hz 以下會高估小物件的遮蔽損耗 |

**接收端支撐面反射（`receiver_support_reflector`）。** 在 `v2` 靜態 PathEvent 中，
當接收端位於某物件頂面上方 `0.30 m` 內時，所有最後一段從 `z_max` 以上落入物件投影
範圍內的到達路徑，都會額外對頂面產生一次鏡像反射。該頂面視為無限局部反應平面
（導納由 `min(1, α + τ)` 推導），因此對第一 Fresnel 區 `√(λ · h / sin θ)` 大於
桌面的低頻會較有限面積波動解高估。

## 4. 邊界導納先驗與牆面散射

`path_events/schema.py`、`path_events/interactions.py`。

- **邊界相位先驗。** 材質目錄僅提供純量吸收與透射頻譜，無法唯一決定反射相位。
  `material_absorption_relaxation_models` 建構被動、因果單極點導納先驗
  （`FirstOrderRelaxationAdmittance`）：
  - `v2` 將 `min(1, α + τ)` 視為漫射入射能量損失，以 Paris 公式（於局部反應理論上限
    `α ≈ 0.9512`、`y ≈ 0.6382` 處截斷）初始化端點，並以 48 點 Gauss–Legendre 積分
    在材質各倍頻中心擬合角積分損耗。
  - `legacy` 則直接依正入射 `1 − α − τ` 設定端點實數導納，並將鬆弛頻率設為
    `reference_frequency_hz`。
- **牆面散射。** 在 `v2` 中，`generate_scene_shoebox_path_events` 保持 PathEvent 的
  牆面反射為純鏡面（`include_scattering=False`），讓相干早場保留完整能量，並由
  `PathEventFDNHighFrequencyBackend` 在晚場射線傳輸與 FDN 階段處理漫射散射。在
  `legacy` 中，`include_scattering=True` 會把一階牆面反射拆為 `(1 − s)` 鏡面與 `N` 個
  `(s / N)` 散射分支，對高階反射則只乘以 `Π(1 − s_i)` 而略去其漫射份額。

## 5. 反射階數與 FDN 目標完整性

`path_events/geometry.py`、`render/coupling.py`。

有限的 `max_order` 僅在最接近的未枚舉鏡像距離 `r`（位於 `max_order + 1` 階殼上，
由 `shoebox_first_image_above_order_distance` 求得）之內才是完整鏡像總和。若以過低的
`max_order`（例如 `0` 或 `1`）呼叫 `couple_path_event_rir_with_fdn`，轉換點之後幾乎
沒有路徑可估計晚場目標。`v2` 的 `PathEventFDNHighFrequencyBackend` 會傳入
`complete_until_sample`，使各頻帶目標僅對確定完整的區間積分並以該帶 RT60 解析延續；
移動聲源渲染器則無論 `max_order` 為何，一律由二階路徑場（`LATE_FIELD_ORDER = 2`）
計算晚場能量。

上述行為由 `test/rir/test_rir_path_band_effects.py` 與
`test/rir/test_rir_path_events.py` 測試固定。

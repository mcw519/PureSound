# RIR 場景架構 — `puresound.audio.rir.scene`

English version: [rir_scene_v2.md](rir_scene_v2.md)

`RoomSceneV2`（schema 字串 `rir_scene.v2`）以物理成因——房間幾何、表面材質、
大氣環境、換能器與家具——描述矩形房間，而非預先指定 RT60。衰減時間、聲速與聲源
位準皆由這些成因導出，使每條渲染出的 RIR 都能追溯到可序列化的物理場景。

## 資料型別

| 型別 | 欄位（單位） |
|---|---|
| `MaterialSpectrum` | `center_frequencies_hz`（遞增）、`values`、可選 `uncertainty_std`；`at(f)` 於 `log2(f)` 上線性內插並於端點外保持常數 |
| `SurfaceMaterial` | 值域 `[0, 1]` 的 `absorption`、`scattering`、`transmission` 頻譜；`provenance`；可選 `impedance_real`、`impedance_imag`（Pa·s/m） |
| `SceneSurface` | 六個邊界之一（`west`、`east`、`south`、`north`、`floor`、`ceiling`）；頂點座標（m）；基底 `material_id`；`patches` |
| `SurfacePatch` | 面積加權之窗、門或局部表面：`role`、`area_fraction`（`[0, 1)`）、`material_id` |
| `EnvironmentConfig` | `temperature_c`（−50..60）、`relative_humidity_percent`（0..100）、`pressure_pa`、`sound_speed_m_s` |
| `Pose` | `position_m` `[x, y, z]`、`orientation_ypr_deg` `[yaw, pitch, roll]` |
| `TransducerConfig` | `kind`（`"source"`／`"receiver"`）、`pose`、`directivity_id`、`calibration_gain_db`、`power_db_spl_at_1m`（聲源必填）、`array_id`、`channel_index` |
| `SceneObject` | 垂直柱體物件：`footprint` 多邊形（m）、`z_min`、`z_max`、`material_id`、寬頻 `absorption`、`scattering`、`transmission` |
| `RoomSceneV2` | `scene_id`、`room_type`、`dimensions_m`、`surfaces`、`materials`、`environment`、`sources`、`receivers`、`objects`、`catalog_version` |

建構時會強制驗證：剛好包含六個具名邊界、patch 面積比例總和嚴格小於 1、所有
材質索引皆存在、所有物件位於房內，且沒有換能器位於物件內部。

## 導出物理量

- **聲速。** 未明確提供 `sound_speed_m_s` 時，以
  `c = 331.3 + 0.606 · T + 0.0124 · RH` m/s 計算（`T` 為 °C，`RH` 為 %）。
- **等效邊界材質（`effective_boundary_materials`）。** 含 patch 的牆面會依面積
  加權化為單一等效材質：吸收、散射與透射取面積加權平均（不確定度取平方和開根號），
  複數阻抗則透過並聯表面導納混合：

  ```text
  Y_eff = Σ_i  a_i / Z_i          （a_i = 面積比例）
  Z_eff = 1 / Y_eff               （實部截於 ≥ 0）
  ```

  若任一表面或 patch 缺少複數阻抗，等效阻抗維持為 `None`。
- **倍頻帶預測 RT60（`predicted_octave_rt60_s`）。** 逐倍頻帶的 Sabine 估計
  （夾於 `[0.02, 20]` s）：

  ```text
  RT60(f) = 24 ln(10) · V / (c · Σ_b S_b · loss_b(f))
  ```

  其中 `V` 為體積、`S_b` 為牆面積；啟用 `include_transmission=True` 時（`v2` 的
  模態阻尼與 FDN 晚場採用）`loss_b(f) = min(1, α_b(f) + τ_b(f))`，否則僅取
  `α_b(f)`。Sabine 公式假設擴散聲場且不含家具吸音，因此僅作為 metadata 與
  晚場目標，當吸音集中於單一表面時會與實際衰減有所差異。
- **相容性 `rt60`。** 取 500 Hz 與 1 kHz 吸收預測之中位數，供原本面向
  `HybridRIRScene` 的介面讀取。
- **換能器增益（`transducer_channel_gains`）。** 每個聲源為
  `10^((power_db_spl_at_1m − reference_spl_db + receiver_calibration_gain_db) / 20)`，
  用於 `calibrated` 模式混成輸出。

## 材質目錄與相關聯擾動

`puresound.audio.rir.scene.materials`（`MATERIAL_CATALOG_VERSION = "puresound-materials.v1"`）
收錄七個倍頻帶（`125 Hz – 8 kHz`）的常見裝修材質頻譜（磚牆、石膏板、木襯板、
玻璃、木門、亞麻地板、地毯、窗簾、天花板吸音板、家具）。吸收係數改編自
Pyroomacoustics 資料庫；散射、透射與不確定度為工程先驗，且不從吸收係數編造阻抗。

`ROOM_TYPE_RECIPES` 定義 `office`、`meeting_room`、`classroom` 與 `living_room`
四種房型的牆、地、天花材質權重。`sample_materialized_shoebox` 抽樣基底材質、加入
窗戶（牆面積 6–22%）與木門（另一牆面積 2.5–7.5%），並在 logit 空間進行相關聯擾動：

```text
logit(α') = logit(α) + s · (0.22 · z_room + ε_level + ε_slope · u(f))
```

其中 `z_room ~ N(0, 1)` 由同房所有表面共用，`ε_level ~ N(0, 0.18)` 與
`ε_slope ~ N(0, 0.12)` 逐材質抽取，`u(f)` 跨頻帶介於 `[-1, 1]`，`s` 為
`material_variation_scale`（散射使用一半的 `z_room` 項）。

## 場景抽樣

`sample_material_first_rir_scene(config, seed=...)` 先透過 `sample_hybrid_rir_scene`
抽取房間幾何、換能器座標與家具，再由 `upgrade_hybrid_scene_to_v2` 補上材質、環境
（`18–25 °C`、`30–70 % RH`、`98–103 kPa`）以及聲源音壓位準（每房 `N(70, 2)` dB SPL
加上每聲源 `N(0, 1.5)` dB）。

- **三維距離球殼。** `sample_source_in_horizontal_shell` 以麥克風到聲源的真實**三維
  歐氏距離**約束 `near_distance_range`（`0.35–0.95 m`）與 `far_distance_range`
  （`2.05–5.5 m`），與 `channel_map["distance_m"]` 完全一致。若允許的聲源高度無法
  在 `max_dist` 內觸及麥克風（例如較高房間內把麥克風放在天花板而近場距離上限過短），
  則拋出 `ValueError`。
- **麥克風擺放（`mic_placement_weights`、`mic_surface_offset_range`）。** 控制麥克風
  位置：`free`（預設，懸空於 `mic_height_range`）、`table`（下方放置桌面並讓麥克風
  置於其上）、`wall` 或 `ceiling`。離桌面或牆面的距離由 `mic_surface_offset_range`
  （`[0.01, 0.25]` m）以對數均勻抽樣；純 `free` 設定不消耗額外亂數。在
  `generate_hybrid_rir.py` 中，同一房間的所有 `table` 擺位共用同一張桌子，且允許
  講者探身進入桌緣 `0.3 m` 內；使用 `table` 時必須搭配 `--rir-algorithm v2` 與
  PathEvent 高頻 backend（`path-events-m3` 或 `path-events-m4`）以渲染桌面反射。
- **近場講者朝向（`source_facing`）。** 設為 `(within_m, max_deg)`（在
  `generate_hybrid_rir.py --rir-algorithm v2` 中預設 `0.35 90`）時，距離麥克風小於
  `within_m` 的講者其口部軸向會在朝向麥克風的 `max_deg` 圓錐內均勻抽樣，且不改變
  場景其餘部分所消耗的亂數。

在 `generate_hybrid_rir.py` 中，`--scene-version v0` 產生由目標 RT60 驅動的
`HybridRIRScene`，而 `--scene-version v1`（`generate_m6_bank.py` 的預設）則產生
`RoomSceneV2`。

## Backend 如何使用 `RoomSceneV2`

| Backend | 讀取的場景資訊 |
|---|---|
| `pyroomacoustics` | 等效牆面吸收／散射頻譜、環境溫濕度與聲速、一階聲源指向性；家具經 `obstacles.py` 做事後遮蔽處理 |
| `path-events-m3` | 明確影像源路徑、被動邊界先驗、聲源／接收指向性（含 `speech_human`）、桌面支撐反射（`v2`）、物件可見性／穿透／繞射與逐路徑空氣吸收 |
| `path-events-m4` | 上述所有 PathEvent 早場特徵，加上依 `predicted_octave_rt60_s` 與空氣吸收驅動的 multiband FDN 晚場（`v2` 在無物件全向房間中另啟用方向性射線能量成形） |

限制：鞋盒幾何渲染將表面 patch 視為面積加權平均而非獨立幾何多邊形，且只有 PathEvent
與空間渲染器支援接收端指向性。

## 序列化

`to_json()` 與 `from_json()` 可無損轉換 `RoomSceneV2`。`to_metadata()` 額外附加
供 QC 與 bank loader 讀取的相容欄位（`room_dim`、`rt60`、`mic_pos`、`source_pos`、
`source_labels`、`source_distances`、`channel_map`）。`load_room_scene(mapping)`
則解析 `rir_scene.v2` 並原樣保留舊版字典。

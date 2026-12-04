# RIR bank 格式 — `puresound.audio.rir.bank`

English version: [rir_bank_v2.md](rir_bank_v2.md)

本頁為 RIR bank 格式（manifest schema `puresound.rir_bank.v2`）的權威規格：目錄
結構、房間互斥切分、決定性生成、逐項品質控管（QC）、發佈打包、實測 RIR 匯入與
上線升級條件。訓練端讀取介面見 [RIR bank loader](rir_bank.zh-TW.md)；CLI 操作步驟見
[RIR 生成指南](../../../egs/rir_generation/README.zh-TW.md)。

所有核心保證——訓練與測試房間永不混用、項目內容與生成時完全一致、未通過 QC 的項目
不得進入訓練——皆在 manifest 與發佈檔內透過雜湊驗證與 fail-closed 機制強制執行。

## 目錄結構

```text
<bank>/
├── rir_bank_manifest.json              # 唯一可信來源與 SHA-256 索引
├── rir_bank_generation_audit.json      # 生成紀錄
├── rir_bank_qc_summary.json            # QC 政策與通過／隔離統計
├── indexes/{train,validation,test}.jsonl
├── qc/items/<item_id>.json             # 逐項 QC 報告
├── qc/candidate_indexes/{split}.jsonl  # 各 split 通過 QC 的項目索引
├── qc/quarantine/index.jsonl           # 被隔離項目與失敗原因
└── room_000000/room_000000_000000.{wav,json}
```

每個項目由 32-bit float WAV 與同名 JSON sidecar 組成。雜湊一律對排序後的
canonical JSON（不允許 NaN）及 `canonicalize_float_wav_header` 計算，確保相同內容
產生完全一致的摘要。

## Manifest

`RIRBankManifest` 記錄下列資訊：

| 欄位 | 內容 |
|---|---|
| `bank_id`、`release_status` | Bank 識別碼與狀態（`"draft"`、`"candidate"` 或 `"production"`） |
| `split_policy` | `BankSplitPolicy`：切分策略 ID、seed、各 split 比例 |
| `generator` | `BankGeneratorProvenance`：產生器 ID 與版本、`code_revision`、`config_sha256`、`task_plan_sha256`、seed |
| `renderer_profiles` | `BankRendererProfile`：低／高頻 backend、場景 schema、設定雜湊、`evidence_tier`（`"development"`、`"empirical_candidate"`、`"production_approved"`）以及選用的核准／校準報告雜湊 |
| `items` | 逐項 `RIRBankItem`（含 `item_id`、`room_id`、`acoustic_space_id`、`scene_id`、`split`、`generation_seed`、`origin`、`renderer_profile_id`、`signal_variant`、`level_policy`、WAV/JSON 路徑與 SHA-256、`scene_sha256`、音訊標頭、`qc_status` 及報告路徑／雜湊） |
| `split_indexes` | 各 split JSONL 索引的路徑、SHA-256 與筆數 |
| `manifest_sha256` | 其餘所有欄位 canonical JSON 的 SHA-256 |

## 房間互斥切分

切分以**聲學空間（acoustic space）**而非個別 item 為單位
（`puresound.m6_split.sha256_acoustic_space.v1`）：

```text
u = int(SHA-256(policy_id ‖ seed ‖ acoustic_space_id)[:8]) / 2^64
split = u < f_train 則 train；u < f_train + f_val 則 validation；否則 test
```

預設比例為 `0.8 / 0.1 / 0.1`。對合成房間而言，`acoustic_space_id` 僅對房間層級屬性
（尺寸、表面、材質、大氣環境、物件）取雜湊，不包含聲源與麥克風座標，因此同一房間
渲染出的所有項目必定落於同一個 split，不受 bank 大小或生成順序影響。若排程導致
任一 split 為空，生成將拒絕啟動。

`audit_rir_bank_manifest` 驗證 manifest 雜湊、各 split 非空且符合策略、各 split 間
房間與聲學空間互斥、檔案與標頭相符、sidecar 身分與 `scene_sha256` 一致、`task_plan_sha256`
吻合；若狀態為 `"production"`，則額外要求已核准的 renderer profile、通過的 QC 與乾淨
（非 dirty）的程式碼修訂版。

## 生成與長度規劃

- `generate_hybrid_rir.py --emit-m6-manifest` 在生成完成後寫出並稽核 manifest、
  split 索引與生成紀錄；`generate_m6_bank.py` 則一次串接生成、QC 與發佈打包。
  所有影響內容的參數皆進入 `config_sha256`，相同參數可完全重現相同的 `manifest_sha256`。
- **逐場景時長規劃（`--rir-algorithm v2`）。** 生成 `v2` bank 時，`--duration` 代表
  每筆項目的**最低長度**。生成器依每個場景配置：
  `latest_direct_s + (50 / 60) × longest_predicted_rt60_s + tail_fade_ms`，
  其中 `longest_predicted_rt60_s` 取所有有效倍頻帶予測的最大值（使用 `*-material`
  低頻 backend 時一併納入最長有限模態 RT60）。50 dB 預算涵蓋 T30 擬合終點的 −35 dB、
  `v2` QC 要求的 10 dB 擬合後餘裕，以及 5 dB 衰減曲率緩衝。
- **續跑安全檢查。** `--resume` 僅在現存項目的任務身分、WAV/JSON 雜湊、場景雜湊與
  音訊標頭完全吻合時才會略過重算；若輸出目錄內含有不同 `rir_algorithm` 或
  `rir_v2_render_revision` 產生的項目，程式會直接報錯拒絕混用。

## 逐項品質控管（QC）

`run_rir_bank_qc` 依 `RIRBankQCPolicy`（`legacy` 採 `puresound.rir_bank_qc.physical.v1`，
`v2` 採 `puresound.rir_bank_qc.physical.v2`）檢查每個項目，並標記為 `pass`、`fail`
（送入隔離區）、`not_evaluable` 或 `not_applicable`：

- **結構檢查：** 檔案存在且雜湊相符；JSON 可讀且身分與 `scene_sha256` 吻合；音訊可讀、
  形狀吻合、有限且達最低能量；峰值符合 `level_policy`（`peak_normalized` 與
  `native_measured` 須滿足 `|peak| ≤ 1`，`calibrated` 須有限）；`channel_map`
  完整無重複；聲速為正有限值。
- **逐聲道物理檢查：**
  - `prearrival_energy`：`floor(d / c · fs)` 之前的峰值不得超過該聲道峰值的
    `maximum_prearrival_relative_peak`（`1e-7`）；
  - `direct_arrival_timing`：偵測起始點與 `d / c` 偏差在 `1 ms` 以內；
  - `insufficient_tail_energy`：`50 ms` 之後須保有最低能量比例；
  - `implausible_spectral_tilt`：頻譜斜率須在 `±18 dB/octave` 以內；
  - `implausible_t20`：外推 RT60 須在 `[0.02, 20]` s 內、擬合 `R² ≥ 0.70` 且達
    全頻／倍頻帶涵蓋率（`v2` 另要求 T20/T30 擬合終點後至少尚有 `10 dB` 實測衰減餘裕）；
  - `insufficient_late_echo_density`：Abel 歸一化晚期回音密度 `≥ 0.40`。
- **資訊紀錄：** 近／遠場 DRR 落差；`spatial_pair_metrics` 固定為 `not_applicable`，
  因多聲道項目代表同房多個聲源而非同步麥克風陣列。

製作峰值正規化發佈版本時，會自動沿用來源 bank 記錄的 QC 政策。

## 發佈打包

`build_m6_variant_release(source_bank, output, measured_bank_root=None, ...)` 從已
通過 QC 的 bank 建立不可變發佈目錄（`rir_bank_release.json`，schema
`puresound.rir_bank_release.v1`），且拒絕寫入已存在的目錄：

| Variant | 內容 |
|---|---|
| `synthetic_calibrated` | 已 QC 合成 bank 的完整複本（`variants/calibrated/`） |
| `synthetic_peak_normalized` | 相同項目每組乘上單一共用縮放因子使 `max |h| = 0.98`（`variants/peak_normalized/`） |
| `measured_native` | 有提供時納入已通過 QC 的實測 bank（`variants/measured_native/`） |

| Recipe | 包含 Variant | 預設 Origin 權重 |
|---|---|---|
| `synthetic_calibrated` | `synthetic_calibrated` | `synthetic: 1.0` |
| `synthetic_peak_normalized` | `synthetic_peak_normalized` | `synthetic: 1.0` |
| `real_native` | `measured_native` | `real: 1.0` |
| `mixed_calibrated_real` | `synthetic_calibrated` + `measured_native` | `synthetic: 0.5`, `real: 0.5` |

未提供 `measured_bank_root` 時，`real_native` 與 `mixed_calibrated_real` 會標示為
`blocked`。`audit_m6_variant_release` 從母體重新推導子 variant 驗證一致性，並於發佈
目錄旁寫入快取（`.m6_release_audit_cache.json`）。

## 實測 RIR 匯入

公開實測語料常將 `t = 0` 設於直達到達時刻而非發聲時刻，直接送入 bank 會因缺少
傳播延遲而未通過 `prearrival_energy`。`bank/measured_ingest.py`（`build_measured_m6_bank`）
依 `puresound.measured_time_origin.iso3382_onset_to_geometric_arrival.v1` 進行對齊：

1. 找出 ISO 3382-1 起始點（第一個高於峰值下 `20 dB` 且高於噪音底 `20 dB` 的樣本）。
2. 平移波形使起始點落在依公開距離算出的 `floor(d / c · fs)`（含極短淡入邊界），並將
   幾何到時之前的區段靜音。
3. 若發現明顯高於噪音的 `earlier_arrival`、靜音移除超過 1% 總能量（`removed_energy`）、
   `weak_direct_path` 或位移量不合理（`implausible_shift`），則整筆拒收而不強行修補。

未提供量測溫濕度的語料一律標記為假設 `20 °C / 50 % RH`（聲速記於 `scene.environment`），
並通過與合成 bank 相同的 QC 閘門。

## 實測房間驗收與上線升級

技術上合規的 bank 狀態為 `candidate`。升級至 `production`（`evaluate_m6_release` +
`build_m6_production_decision`）須具備：

1. **`empirical` 層級受控聽測：** 至少 20 位真人受試者，含隱藏參考音與降級錨點（未附
   真人回覆時僅為 `contract_fixture`，不計入實證）。
2. **房間互斥的下游模型訓練與評估。**
3. **保留實測房間驗收（`compare_bank_to_measured_reference`）。** 透過
   `--acceptance-reference-bank` 傳入未出現在任何發佈 variant 內的已 QC 實測 bank。
   驗收以**實體房間中位數**為樣本（避免同房多聲道重複計數），並將合成房間篩選至與
   實測房間重疊的區間（`volume_m3` 容許 `1.5×`、中頻 `mid_t20_s` 容許 `1.25×`）。
   在 `250, 500, 1000, 2000 Hz` 四個倍頻帶上（距離並以 Sabine 臨界距離
   $r_c = \sqrt{24\ln(10)\,V / (16\pi \cdot 343 \cdot T_{20})}$ 歸一化分箱）評估四道閘門：
   - *各頻帶殘響時間：* T20 比值 `250/1000`、`500/1000`、`2000/1000`（±15% 容許值）。
   - *直達與清晰度隨距離變化：* 逐倍頻帶扣除擴散場基準後的殘差 `DRR + 20 log10(d / r_c)`
     （±3 dB）與 Barron–Lee 清晰度殘差
     `C50 − 10 log10(((d / r_c)^(-2) + 1 − e^(-6 ln(10)·0.05/T20)) / e^(-6 ln(10)·0.05/T20))`
     （±2 dB）。
   - *衰減曲線形狀：* `T30 / T20 − 1`（±0.05）與 `EDT / T20`（±15%）。
   - *早期反射結構：* `mixing_time_ms / sqrt(volume_m3)` 與
     `late_normalized_echo_density`（±25%）。

   當房間中位數差異的 95% bootstrap 信賴區間落在容許值內，且超出合成 95% 覆蓋範圍
   （加計容許值）的實測房間數未顯著高於隨機預期時為 `pass`；若實測房數少於 3 間或
   合成房數少於 5 間則為 `not_evaluable`。四道閘門必須全部通過。
4. **於 QC 前完成簽章的 `production_approved` renderer profile**、四個 recipe 皆為
   `ready`、固定乾淨的程式碼修訂版，以及聲學／ML／發佈簽核證據包。

`PreGeneratedReleaseBank(..., require_production=True)` 會拒絕任何缺乏有效已核准
憑證的發佈目錄。

## 發佈檢查清單

1. 在乾淨的 git 修訂版上以固定配方生成或續跑 bank。
2. 執行 manifest 稽核與逐項 QC。
3. 從通過 QC 的合成 bank（與篩除後的實測 bank）建立發佈版本。
4. 確認實測語料的授權與來源合規。
5. 收集真人聽測、下游評估與保留實測房間驗收證據。
6. 訓練與評估一律從發佈 recipe 或切分後的 view 載入對應 split，不得直讀未切分根目錄。

各步驟指令見 [RIR 生成指南](../../../egs/rir_generation/README.zh-TW.md)。

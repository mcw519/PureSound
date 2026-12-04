# 材質推導之低頻模態阻尼

English version: [modal_damping.md](modal_damping.md)

`puresound.audio.rir.render.low_frequency.modal_damping` 直接從六面邊界的頻率相依
損失計算矩形房間每個模態的衰減率，而非套用單一寬頻 RT60 包絡。啟用材質阻尼時，
pytARD 與 analytic 低頻 backend 都會使用此模組。

## 使用方式

搭配材質優先場景（`--scene-version v1`、`RoomSceneV2`）並選用 `*-material` 低頻
backend：

```bash
PYTHONPATH=. .venv/bin/python egs/rir_generation/generate_hybrid_rir.py \
  --output-dir <out> --scene-version v1 --rir-algorithm v2 \
  --low-backend pytard-material --high-backend path-events-m4
```

在 Python 中對 `GpuARDPytARDBackend`、`GpuARDPytARDCuPyBackend` 或
`AnalyticModalLowFrequencyBackend` 傳入 `material_modal_damping=True` 即可啟用。未開啟
時（`pytard`、`pytard-cupy`、`analytic`），求解器先渲染無損模態，再於直達到達時刻
起套用單一寬頻 RT60 指數衰減包絡。

`--material-modal-loss-scale`（`material_modal_loss_scale`，預設 `1.0`）提供所有
模態衰減率的統一倍數，僅供靈敏度診斷；未選擇 `*-material` backend 時 CLI 會拒絕
非預設值。

## 物理模型（`diffuse_sabine`）

$L_x \times L_y \times L_z$ 矩形房間的剛性牆聲壓特徵函數為：

$$\phi_n(x,y,z) = \cos\frac{n_x\pi x}{L_x}\cos\frac{n_y\pi y}{L_y}\cos\frac{n_z\pi z}{L_z}, \qquad \omega_n = \pi c \sqrt{\left(\frac{n_x}{L_x}\right)^2 + \left(\frac{n_y}{L_y}\right)^2 + \left(\frac{n_z}{L_z}\right)^2}.$$

`material_modal_decay_rates(scene, nx, ny, nz, omega_rad_s, sound_speed,
loss_scale=1.0, rir_algorithm="v2")` 在每個模態頻率 $f_n = \omega_n / (2\pi)$ 上以
$\log_2 f$ 線性內插各邊界之等效吸收與向外透射頻譜（端點頻帶外保持常數），得邊界損失
比例 $l_i = \min(1, \alpha_i + \tau_i)$。

在 `rir_algorithm="v2"`（`diffuse_sabine`）中，所有模態皆依自身頻率的擴散場 Sabine
振幅衰減率衰減：

$$A(f_n) = \sum_{i=1}^{6} S_i\,l_i(f_n), \qquad P_n = \sum_{\text{軸}} \frac{l_- + l_+}{L_{\text{軸}}/2} = \frac{2 A(f_n)}{V}$$

$$\gamma_n = \frac{s_\text{loss}\,c\,P_n}{16} = \frac{s_\text{loss}\,c\,A(f_n)}{8V}, \qquad \mathrm{RT60}_n = \frac{\ln 1000}{\gamma_n}, \qquad Q_n = \frac{\omega_n}{2\gamma_n}.$$

其中 $V = L_x L_y L_z$ 為房間體積，$cA/(4V)$ 為擴散場 Sabine 能量衰減率，聲壓振幅
衰減率為能量衰減率的一半。所有模態一律採用 $L_{\text{軸}}/2$ 的擴散參與度（不因索引為
零而對該對牆面損失減半），是因為帶有家具與牆面區塊的房間會混合各方向能量，且如此能讓
低頻衰減與分頻點上方 FDN 採用的 Sabine 速率保持連續。

為確保每個模態遞迴維持欠阻尼，$\gamma_n$ 上限夾為 $0.95\,\omega_n$；近直流模態
（$\omega_n \le 10^{-7}\text{ rad/s}$）不加阻尼。阻尼從發聲時刻（$t = 0$）起作用。

## pytARD 中的精確阻尼遞迴

啟用材質阻尼時，`solve_modal_ard` 對各個解耦模態座標

$$\ddot q_n + 2\gamma_n\dot q_n + \omega_n^2 q_n = f_n$$

以時間步長 $\Delta t$ 的精確離散極點求解：

$$r_n = e^{-\gamma_n\Delta t}, \qquad \omega_{d,n} = \sqrt{\max(\omega_n^2 - \gamma_n^2, 0)},$$

$$a_{1,n} = 2 r_n \cos(\omega_{d,n}\Delta t), \qquad a_{2,n} = -r_n^2.$$

`v2` 對單位速度脈衝直接給出精確取樣脈衝響應
$r_n^{k}\sin(k\omega_{d,n}\Delta t)/\omega_{d,n}$（透過 `impulse_gain = dt * r_n *
sinc(omega_d * dt / pi)`）；`legacy` 則使用前向階躍輸入係數
$b_n = (1 - a_{1,n} - a_{2,n}) / \omega_n^2$。由於阻尼已內建於模態遞迴，不會再套用
`apply_rt60_decay_envelope`，metadata 並記錄 `global_rt60_envelope_applied: false`。

## Analytic 模態探針

`AnalyticModalLowFrequencyBackend`（預設 `num_modes_per_axis=5`、`max_modes=256`、
`physical_mode_coupling=True`）列舉各軸索引 `0..num_modes_per_axis` 中頻率落於
`[low_fmin_hz, low_fmax_hz]` 的非直流模態，並以聲源與接收端之互易特徵函數值加權：

$$A_n \propto (2-\delta_{n_x0})(2-\delta_{n_y0})(2-\delta_{n_z0})\;\phi_n(\text{source})\,\phi_n(\text{receiver})\;\frac{f_1}{f_n}.$$

括號內為餘弦模態體積範數的倒數。各模態於幾何直達時刻以零相位起振（不產生前驅振鈴），
並於該時刻疊加 $1/\max(d, 0.1)$ 的直達脈衝。

## Metadata 與舊版模式

`material_modal_damping_metadata` 記錄啟用模型（`v2` 為 `diffuse_sabine`，`legacy` 為
`surface_participation_sabine`）、`material_modal_loss_scale`、保留模態的 RT60 與
$Q$ 之最小／中位／最大值以及逐模態明細。在 `v2` 中，`generate_hybrid_rir` 亦會記錄
`direct_travel_decay_db_at_max_modal_rt60`（`60 · (d / c) / RT60_max`），表示最慢模態
在直達飛行時間內的衰減量。

使用 `rir_algorithm="legacy"`（`surface_participation_sabine`）時：

- 牆面損耗僅計入吸收（$l_i = \alpha_i$，不計向外透射）。
- 軸向體積範數於索引為 0 時取 $I = L$、否則為 $L/2$，且 $\gamma_n = s_\text{loss}\,c\,P_n / 8$；
  因此軸向與切向模態對零索引牆面只計一半損失，而斜向模態的振幅衰減率為擴散 Sabine
  速率的兩倍。

## 驗證與限制

- **測試覆蓋：** `test/rir/test_rir_modal_reference.py` 驗證 `v2` Sabine 衰減與透射計入；
  `test/rir/test_rir_scene_v2.py` 驗證表面選擇性與縮放係數；`test/rir/test_hybrid_rir.py`
  驗證 analytic 探針之模態節點、因果性與互易性；`test/rir/test_fdtd_reference.py` 以獨立
  三維 FDTD 驗證低頻共振頻率與 $Q$ 值。
- **物理限制：** 純量吸收／透射模型不含反射相位、入射角相依性以及家具引發的模態耦合。
  複數邊界阻抗與相位請改用 `ImpedanceModalLowFrequencyBackend`
  （見[阻抗量測](impedance_measurements.zh-TW.md)）。

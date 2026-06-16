# CLAUDE.md

FSIA-INR — feature-space neural data assimilation for 3D ionospheric Ne reconstruction.

## Commands

All commands run from `FSIA_INR18/`:

```bash
python main_fsia.py                                  # train
python plot_fsia.py                                  # standalone viz
python isr_evaluation/main_isr_eval.py               # ISR validation (Jicamarca + Poker Flat)
python -m inr_modules.mdia.fsia_model                # model self-test

# One-time GIRO preprocessing (before first run)
python inr_modules/mdia/preprocess_giro.py \
    --giro_dir D:/c_shuju/GIRO_hmf2 \
    --output_dir D:/c_shuju/GIRO_hmf2/processed
```

**Run number**: edit `save_dir` on `main_fsia.py:52`. Current = **run67** (run66 磁赤道伪迹约束已 revert，当前基于 run65 架构状态).

---

## Architecture (run64/65 current)

**核心范式**：神经化集合卡尔曼滤波（Neural ETKF）+ FY/COSMIC 双源融合

```
公式: Ne_fused = Ne_bkg + tanh(FusionDecoder(h_decode_mod, alt_n, delta_alt_n)) × gate

四路特征编码 → NeuralETKFLayer:
    f_iri    [B,64]: iri_align_net(cat(h_iri[128], delta_alt_iri, NmF2_IRI_n)) = 130D → 64D
    h_FY     [B,64]: FYObsEncoder(neighbors_feats[B,K,10], has_obs[B]) — 无邻居→0→IRI baseline
    h_COSMIC [B,64]: COSMICObsEncoder(同上格式) — 无覆盖→0
    h_sw     [B,64]: DualScaleSWEncoder + SpectralSWBranch (run40 门控混合)

NeuralETKFLayer(f_iri, h_FY, h_sw, …, sh_feats, h_COSMIC) → h_analysis [B,64]

CRF: h_decode = α⊙h_analysis + (1-α)⊙proj_pre(cat(f_iri, h_FY, h_COSMIC))
                proj_pre: Linear(192→64), 零初始化

FiLM: film_out = regime_film_net([ne_bkg_n, cos_SZA, kp_eff, f107_eff]) → γ[64], β[64]
      h_decode_mod = (1+γ)⊙h_decode + β

FusionDecoder(cat(h_decode_mod[64], alt_n[1], delta_alt_n[1])) → Ne_delta_raw [B,1]
uncertainty_head(cat(h_analysis, h_sw)) → log_var [B,1]
gate = MultiScaleAdaptiveGate(h_analysis, h_sw, h_FY, …) → [B,1]
Ne_delta = tanh(Ne_delta_raw) × gate
Ne_fused = ne_bkg + Ne_delta
```

**IRI 峰场**（run61 起）：`hmF2_fused = hmF2_IRI`，`NmF2_fused = NmF2_IRI`（直接 passthrough，PeakHead 已移除）

**模型参数量**: ~447K 总（~396K 可训练 + ~50K IRI 冻结）

### 四路特征（输入 NeuralETKFLayer）

| Token | 来源 | 维度 |
|---|---|---|
| `f_iri` (x_b) | iri_align_net(cat(h_iri[128], delta_alt_iri[1], NmF2_IRI_n[1])=130D) + 零初始化输出层 | 64 |
| `h_FY` | FYObsEncoder(K 个最近 FY 邻居 [B,K,10])；无邻居→0→IRI baseline | 64 |
| `h_COSMIC` | COSMICObsEncoder(同 FYObsEncoder 结构)；无覆盖→0 | 64 |
| `h_sw` | DualScaleSWEncoder(时域) + SpectralSWBranch(频域) 门控混合 | 64 |

---

## NeuralETKFLayer (run64 DA 核心)

ETKF 形式，N=8 ensemble，FY + COSMIC 双源观测更新：

```python
b_in  = cat(h_sw[64], lat_n, cos_SZA, sin_doy, cos_doy, sin_I)   # [B, 69]
r_in  = cat(alt_n, delta_alt_n, cos_SZA, sin_doy, cos_doy, |lat_n|, h_sw[64])  # [B, 70]

δ^(n)        = PerturbationNet_n(b_in)              n=1..N=8    [B, 64]
X            = δ - δ_mean                                        [B, N, d]
X_inf        = sqrt(exp(log_inflation)) × X

# SALR-H（run56：低秩空间自适应观测算子）
h_cond = cat(sh_feats[14], cos_SZA[1], sin_I[1], alt_n[1])      # 17D
a_FY     = H_FY_a(h_cond)                                        # [B, n_rank=8]
H_FY_eff = H_FY_w + einsum(a_FY, H_FY_v, H_FY_u)               # low-rank residual
同理 H_COSMIC_eff

# 两路 ETKF 更新（FY + COSMIC）
r_fy     = softplus(R_FY_net(r_in))      # [B, 64]，纯数据驱动
r_cosmic = softplus(R_COSMIC_net(r_in))  # [B, 64]，纯数据驱动
r_ref_FY     = softplus(log_r_ref_FY) + 0.1     # 可学习标量
r_ref_COSMIC = softplus(log_r_ref_COSMIC) + 0.1

M_*     = HXR_* @ HX_*^T / (N-1)    [B, N, N]
T_*     = inv(I_N + M_*)
innov_FY     = h_FY     - H_FY_eff @ f_iri        [B, 64]
innov_COSMIC = h_COSMIC - H_COSMIC_eff @ f_iri     [B, 64]

# run59: 物理先验缩放增益（防止低 R 场景过度更新）
phy_scale_FY     = (r_ref_FY / (r_fy + ε)).clamp(0, 1).mean(-1)
phy_scale_COSMIC = (r_ref_COSMIC / (r_cosmic + ε)).clamp(0, 1).mean(-1)
w_FY     = T_FY     @ HXR_FY     @ innov_FY     × phy_scale_FY
w_COSMIC = T_COSMIC @ HXR_COSMIC @ innov_COSMIC × phy_scale_COSMIC

# run63: 无观测时掩码置零
w_FY     *= has_obs;  w_COSMIC *= has_obs_cosmic

x_a = LN(f_iri + δ_mean + X_inf^T @ (w_FY + w_COSMIC))
```

**返回 7-tuple**：

| 位 | 量 | 含义 |
|---|---|---|
| 0 | `h_analysis` | 后验状态（卡尔曼分析场）[B,64] |
| 1 | `K_eff_FY`   | ens_var/(ens_var+r_fy)，对角等效 K [B,64] |
| 2 | `K_eff_COSMIC` | 同上 COSMIC 通道 [B,64]；`K_vert` 是其别名 |
| 3 | `ens_var`    | (X²).sum(N)/(N-1)，背景误差协方差对角元 [B,64] |
| 4 | `r_fy`       | 纯数据驱动观测误差 [B,64] |
| 5 | `innov_FY`   | h_FY − H_FY_eff @ f_iri [B,64] |
| 6 | `innov_COSMIC` | h_COSMIC − H_COSMIC_eff @ f_iri [B,64]；`innov_vert` 是其别名 |

**关键 Parameter 结构**：

```python
P_w1 / P_w2        : Parameter[N=8, in, out]    PerturbationNet 向量化
H_FY_w             : Parameter[64, 64]           全局 FY 观测算子，零初始化
H_FY_u / H_FY_v    : Parameter[n_rank=8, 64]    SALR-H 低秩分量
H_FY_a             : Linear(17, 8)               SALR-H 条件网络，零初始化
H_COSMIC_w / _u / _v / _a : 同上，COSMIC 通道
R_FY_net / R_COSMIC_net : Sequential(Linear(70,64), SiLU, Linear(64,64))  纯数据驱动
log_r_ref_FY / log_r_ref_COSMIC : scalar Parameter  参考 R 基准（run59）
log_inflation       : scalar Parameter            可学习 inflation
```

**初始训练动力学**：H 零初始化 → HX=0 → update=0 → h_analysis ≈ LN(f_iri+δ_mean) → Ne_fused ≈ ne_bkg（IRI baseline 起步）。

---

## 关键组件

### FYObsEncoder / COSMICObsEncoder（run61/64）

```
输入: neighbors_feats [B, K, 10], has_obs [B]
10D = [ne_k_n, lat_k_n, sin_lon_k, cos_lon_k, alt_k_n,
       Δlat_n, Δlon_sin, Δlon_cos, Δt_n, Δalt_n]
结构: input_proj (零初始化 Linear(10→64)) → MultiheadAttention(64, 4 heads) → LayerNorm
无邻居 (has_obs=0): 返回 zeros [B,64] → ETKF innovation=0 → update=0 → IRI baseline
COSMICObsEncoder 与 FYObsEncoder 完全同构，独立权重
```

### MODIPSHBasis（零参数 14D 球谐基）

仿 IRI SHU-2015，sin(MODIP) 基础 + cos_SZA/sin_doy 谐波；输出 14D，用于 SALR-H 条件化（sh_cond = cat(sh_feats[14], cos_SZA[1], sin_I[1], alt_n[1]) = 17D）。

### MultiScaleAdaptiveGate

```
gate = gate_data × gate_phys     ∈ (0, 1)，无 clamp

gate_data: cat(h_analysis[64], h_sw[64], log_var.det[1], |Ne_delta_raw|.det[1],
               regime_desc[6]) = 136D
           → Linear(136→32) → SiLU → Linear(32→1) → sigmoid
           bias=logit(0.95)≈2.944
regime_desc = [alt_n, |sin_I|, kp_eff, f107_eff, cos_SZA, lat_n]   # 6D (run51: 4→6)

gate_phys: 三高斯混合 g(δ)，δ = (alt − hmF2_det) / 100
           centers [0.0, -1.5, 2.0]
           w_prior = [2.5, -1.5, -0.3]，log_σ_prior = [ln0.8, ln0.5, ln1.2]
           残差超网络 gate_phys_net(h_FY[64], cos_SZA[1], sin_doy[1], cos_doy[1])
               → [B,6]，零初始化（训练初期纯先验）
```

### CRF (Channel-wise Residual Fusion)

```
h_pre    = proj_pre(cat(f_iri[64], h_FY[64], h_COSMIC[64]))   # Linear(192→64), 零初始化
α        = sigmoid(crf_alpha [64])，可学习；初始 crf_alpha=5.0 → α≈0.9933
h_decode = α ⊙ h_analysis + (1-α) ⊙ h_pre
```

### FiLM-Conditioned FusionDecoder（run52）

```
film_in = cat(ne_bkg_n[1], cos_SZA[1], kp_eff[1], f107_eff[1])   # [B, 4]
          ne_bkg_n = ne_bkg.detach() / 12.0 - 1.0
regime_film_net: Linear(4→32) → SiLU → Linear(32→128) → γ[64] ‖ β[64]
                 零初始化输出层 → γ=0, β=0 → h_decode_mod = h_decode（起步恒等）
h_decode_mod = (1+γ) ⊙ h_decode + β

fusion_decoder: Linear(66→64) → SiLU → Linear(64→1)，零初始化输出层
    输入: cat(h_decode_mod[64], alt_n[1], delta_alt_n[1]) = [B, 66]
    输出: Ne_delta_raw [B, 1]
```

### DualScaleSWEncoder + SpectralSWBranch（run40 复活）

```
时域 (DualScaleSWEncoder):
    learnable EWMA: τ = exp(log_tau) + offset    τ_kp+3h, τ_solar+48h
    win_fusion: 3 窗口均值 (last-8, last-24, full)
    → h_sw_time [B, 64]

频域 (SpectralSWBranch, run40 精简版):
    rFFT magnitude → [B, L//2+1, 2] → Linear(2→64) → attention-weighted pool → h_sw_freq [B, 64]
    参数量: ~3K

sw_gate (regime-aware 混合):
    输入: cat(h_sw_time[64], alt_n, |sin_I|, cos_SZA, sin_doy, cos_doy) = [B, 69]
    sw_g = sigmoid(sw_gate(69D))  [B, 64]；初始 bias=-1.0 → sw_g≈0.27
    h_sw = sw_g × h_sw_freq + (1-sw_g) × h_sw_time   [B, 64]
```

`use_sw_freq=True`（默认）：两路混合；`use_sw_freq=False`：退化为仅时域（run28-B 行为）。

### IRIPeakManager（数据管理器）

```
文件: inr_modules/data_managers/iri_peak_manager.py
数据: IRI_hmF2_*.npy + IRI_NmF2_*.npy  shape (241, 181, 181)
分辨率: 3h × 1° × 2°；NmF2 单位 m⁻³ 自动转 log10
插值: NaN-mask 三线性 (F.grid_sample align_corners=True)
fallback: [300km, 11.5] (邻居全 NaN 时)
接口: get_iri_peak(coords [B,4+]) → [B, 2]    @torch.no_grad()
run61 起: hmF2_fused = hmF2_IRI, NmF2_fused = NmF2_IRI（直接 passthrough，无 PeakHead 修正）
```

### `_compute_solar_features(lat, lon, rel_hour)`

Spencer 1971 7阶傅里叶级数太阳赤纬 → cos(SZA) + sin/cos(2π·doy/365)；纯 PyTorch 可微。`_DOY_SEP1_FLOAT=245.0`（Sep 1）。

---

## 数据流（每批次）

```
SlidingWindowBatchProcessor → (coords[B,4], target_ne[B,1], sw_seq[B,36,2],
                                neighbors_feats[B,K,10], has_obs[B],
                                neighbors_feats_cosmic[B,K,10], has_obs_cosmic[B])

    ├─► IRIPeakManager → iri_peak [B,2]                    (no_grad)
    ├─► sw_encoder → h_sw_time [B,64];  sw_freq_branch → h_sw_freq [B,64]
    │       sw_gate(69D) → sw_g; h_sw = sw_g×h_sw_freq + (1-sw_g)×h_sw_time
    ├─► MODIPSHBasis → sh_feats [B,14]                     (零参数)
    │
    │  [giro_mode → 仅运行 h_sw + IRI passthrough 峰参数，跳过以下]
    │
    ├─► IRI passthrough: hmF2_fused=hmF2_IRI, NmF2_fused=NmF2_IRI
    │       delta_alt_n = (alt - hmF2_IRI.detach()) / 190
    │       delta_alt_iri = (alt - hmF2_IRI.detach()) / 190
    │
    ├─► IRI proxy → ne_bkg [B,1], h_iri [B,128]            (no_grad)
    ├─► iri_align_net(cat(h_iri, delta_alt_iri, NmF2_IRI_n)) → h_iri_aligned [B,64]
    │       f_iri = h_iri_aligned
    │
    ├─► FYObsEncoder(neighbors_feats, has_obs) → h_FY [B,64]
    ├─► COSMICObsEncoder(neighbors_feats_cosmic, has_obs_cosmic) → h_COSMIC [B,64]
    │
    ├─► NeuralETKFLayer(f_iri, h_FY, h_sw, …, sh_feats,
    │                   h_COSMIC, has_obs, has_obs_cosmic)
    │       → h_analysis, K_FY, K_COSMIC, ens_var, r_fy, innov_FY, innov_COSMIC
    │
    ├─► CRF: h_pre=proj_pre(cat(f_iri,h_FY,h_COSMIC)); h_decode=α⊙h_analysis+(1-α)⊙h_pre
    ├─► FiLM: regime_film_net([ne_bkg_n,cos_SZA,kp_eff,f107_eff]) → γ,β; h_decode_mod
    ├─► FusionDecoder(cat(h_decode_mod, alt_n, delta_alt_n)) → Ne_delta_raw [B,1]
    ├─► uncertainty_head(cat(h_analysis, h_sw)) → log_var [B,1]
    ├─► MultiScaleAdaptiveGate(h_analysis, h_sw, h_FY, …, regime_desc[6])
    │       → gate, gate_data, gate_phys
    ├─► Ne_delta = tanh(Ne_delta_raw) × gate
    └─► Ne_fused = ne_bkg + Ne_delta

    每 batch:         L_shape=0 (w=0.0)
    每 giro_loss_freq=2:   GIRO peak (giro_mode)
    每 physics_loss_freq=10: combined_mdia_physics_loss + L_iri_struct + profile_align + peak_smooth
    COSMIC Two-pass:  每批次先 FY 前向，再 COSMIC 独立前向，两路损失加权合并
```

---

## model.forward() 接口

```python
model.forward(
    coords,                       # [B, 4] or [B, 5]: [lat_geo, lon_geo, alt_km, rel_hour, (lat_aacgm)]
    sw_seq,                       # [B, seq_len, 2]: [Kp_norm, F10.7_norm]
    precomputed_h_sw=None,        # [B, 64] 可选优化
    giro_mode=False,              # True → 仅运行 h_sw + IRI passthrough 峰参数
    iri_peak=None,                # [B, 2] [hmF2_IRI_km, NmF2_IRI_log10]，None → fallback (300, 11.5)
    neighbors_feats=None,         # [B, K, 10] FY 邻域特征
    has_obs=None,                 # [B] float32，1.0 若有 FY 邻居
    neighbors_feats_cosmic=None,  # [B, K, 10] COSMIC 邻域特征
    has_obs_cosmic=None,          # [B] float32，1.0 若有 COSMIC 邻居
)
```

**返回**: `(Ne_fused [B,1], log_var [B,1], zeros_placeholder [B,1], Ne_delta [B,1], extras)`

### extras 主要键

| 键 | shape | 含义 |
|---|---|---|
| `ne_bkg` | [B,1] | IRI 背景 Ne |
| `ne_residual` | [B,1] | = Ne_delta |
| `h_spatial` | [B,64] | = h_FY（run61 语义更新，键名向后兼容）|
| `h_FY` | [B,64] | FYObsEncoder 输出 |
| `h_COSMIC` | [B,64] | COSMICObsEncoder 输出 |
| `h_sw`, `h_sw_time`, `h_sw_freq`, `sw_g` | [B,64]/[B,64] | SW 编码监控 |
| `h_iri`, `h_iri_aligned` | [B,128]/[B,64] | IRI proxy 特征 |
| `h_analysis` / `h_fused` | [B,64] | 卡尔曼分析场（同义别名）|
| `h_decode`, `h_pre`, `crf_alpha` | [B,64]/[64] | CRF 监控 |
| `gate`, `gate_data`, `gate_phys` | [B,1] | 自适应门控（giro_mode 为 None）|
| `regime_desc` | [B,6] | [alt_n, \|sin_I\|, kp_eff, f107_eff, cos_SZA, lat_n] |
| `peak_params` / `chapman_params` | dict | `{'hmF2': [B], 'NmF2': [B]}` IRI passthrough 值 |
| `hmF2_det` | [B] | hmF2_IRI_km.clone().detach() |
| `delta_alt_iri` | [B] | (alt - hmF2_IRI) / 190 |
| `alpha_eff` | [B] | = has_obs（有 FY 观测的样本掩码）|
| `K_FY`, `K_COSMIC` | [B,64] | 对角等效 Kalman 增益 |
| `K_vert` | [B,64] | = K_COSMIC（向后兼容别名）|
| `b` | [B,64] | = ens_var，背景误差协方差对角元 |
| `r_fy` | [B,64] | FY 观测误差（纯数据驱动）|
| `innov_FY`, `innov_COSMIC` | [B,64] | ETKF 新息 |
| `innov_vert` | [B,64] | = innov_COSMIC（向后兼容别名）|
| `r_ref_FY`, `r_ref_COSMIC`, `r_ref_vert` | scalar | 参考 R 基准；r_ref_vert = r_ref_COSMIC |
| `member_weights` / `head_weights` | [B,N] | ensemble 成员相对贡献（别名等价）|
| `inflation_scale` | scalar | exp(log_inflation) |
| `sin_I`, `cos_I` | [B] | IGRF 偶极子近似地磁倾角 |
| `hmF2_IRI_km`, `NmF2_IRI_log10` | [B] | IRI 峰参数（未修正）|
| `has_obs`, `has_obs_cosmic` | [B] | 观测掩码 |
| `cos_SZA` | [B] | 太阳天顶角余弦（detached）|

> `alpha_r_day`、`alpha_r_night` 不存在（run64 移除 R_FY 物理先验，改为纯数据驱动）。

### IRI proxy 调用规则

- `forward(x, return_features=False)` → **单张量** `ne_log10 [B,1]`（不是元组，不可解包）
- `forward(x, return_features=True)`  → `(ne_log10 [B,1], h [B,128])`
- 全部包在 `torch.no_grad()` 内

---

## 物理损失

### `combined_mdia_physics_loss`（3 项，每 10 batch）

run65 移除 `residual_smooth`/`horizontal_smooth`（SIREN C∞ 冗余，占 backward ~40%）。

| 损失 | 公式 | 权重 |
|---|---|---|
| `bkg` | `w_eff × ‖Ne−Ne_bkg‖²`；`w_eff` 由高度+SZA自适应（sigmoid 过渡，center=250km, sharp=25km） | `w_bkg_low=0.25, w_bkg_high=0.02` |
| `uplift` | mean(sin_I × relu(cos_SZA) × relu(380−hmF2)²) | `w_uplift=0.0`（当前禁用）|
| `depletion` | mean(sin_I × relu(cos_SZA) × NmF2_pred) | `w_depletion=0.0`（当前禁用）|

### 单独调用的损失

| 损失 | 公式 | 调用频率 / 权重 |
|---|---|---|
| `ne_vert_smooth_loss` | ‖∂²Ne_fused/∂alt²‖ | 每 batch / `w_ne_vert_smooth=0.05` |
| `profile_peak_alignment_loss` | mean((∂Ne/∂h × 190)²) @ hmF2_det | 随 Physics / `w_profile_align=0.1` |
| `peak_field_smooth_loss` | mean(sin_MODIP² × \|∂hmF2/∂lat\|² + \|∂hmF2/∂lon\|²) | 随 Physics（256 pts，独立 giro_mode mini-forward）/ `w_peak_smooth=0.01` |
| `L_iri_struct` | MSE(iri_recon_head(h_iri_aligned), ne_bkg.detach()) | 随 Physics / `w_iri_struct=0.005` |
| `L_giro_ne_val` | MSE(Ne_fused@hmF2_obs, NmF2_fused.detach()) | 随 GIRO / `w_giro_ne_val=0.0`（禁用）|
| `L_giro_argmax` | mean(relu(Ne_up−Ne_pk) + relu(Ne_dn−Ne_pk)) @ Δh=10km | 随 GIRO / `w_giro_argmax=0.0`（禁用）|
| `pearson_r_shape_loss` | 1 − Pearson-r(Ne_fused, ne_bkg) | 每 batch / `w_shape=0.0`（禁用，函数仍存在）|
| Gate entropy | gate·log(gate) + (1−gate)·log(1−gate) | 每 batch / `w_gate_entropy=0.01` |

**已删除函数**（run65）：`residual_smoothness_loss`（∂²Ne_delta/∂h²）、`horizontal_smoothness_loss`（∂Ne/∂lat,lon）。
**仍存在但 w=0**：`pearson_r_shape_loss`（run66 欲删除但已 revert）。

---

## 训练循环

- **Warmup**：`uncertainty_warmup_epochs=0`，即第 0 epoch 起直接使用 NLL；`nll_ramp_epochs=1`，1 epoch 内线性 Huber→NLL
- **双域早停**：Ne MSE 验证（patience=4）+ GIRO peak MAE（patience=12）各自独立，任一触发 stop；仅保存 `best_fsia_model.pth`（Ne MSE 改善条件）
- **GIRO val peak MAE**: `val_giro_peak_mae = hmf2_mae/50 + nmf2_mae`
- **优化器**：单组 AdamW + CosineAnnealingLR

`train_fsia()` 返回 `(model, train_losses, val_losses, train_loader, val_loader, sw_manager, batch_processor, cosmic_val_loader)` — 8 元组。

### stats / history 主要键

```
基本: total, mse, nll, gate_mean, member_w_max
Physics: bkg, uplift, depletion, eia_crest, physics_total,
         iri_struct, profile_align, peak_smooth, ne_vert_smooth
GIRO: giro_hmf2, giro_nmf2, giro_ne_val, giro_argmax
EnKF: K_FY_mean, K_COSMIC_mean (K_vert_mean=alias), b_mean (=ens_var), r_fy_mean,
      innov_FY_norm, innov_COSMIC_norm (innov_vert_norm=alias),
      inflation, r_ref_FY, r_ref_COSMIC
SW:   tau_kp, tau_solar
诊断: ne_delta_abs, ne_bkg_mean, ne_fused_mean, delta_pos_frac,
      hmf2_iri_diff, alt_weight_mean, low_alt_frac, obs_ctx_frac

已删除: l_shape (w=0), residual_smooth, horizontal_smooth（run65）
不存在: alpha_r_day, alpha_r_night（R_FY 已改为纯数据驱动）
```

---

## 关键文件

| 文件 | 作用 |
|---|---|
| `inr_modules/config_mdia.py` | 所有超参数（FSIA 独立副本）|
| `inr_modules/data_managers/iri_peak_manager.py` | IRI 预计算峰参数 |
| `inr_modules/data_managers/irinc_neural_proxy.py` | IRI 神经代理（完全冻结）|
| `inr_modules/data_managers/space_weather_manager.py` | Kp/F10.7 时间序列 |
| `inr_modules/data_managers/FY_dataloader.py` | FY-3 卫星 EDP + COSMICNeighborhoodIndex + TimeBinSampler |
| `inr_modules/mdia/fsia_model.py` | 主模型（FSIA_INR_Model + NeuralETKFLayer + FYObsEncoder + 所有子模块）|
| `inr_modules/mdia/mdia_model.py` | 工具函数依赖（`_compute_dip_features` 等）|
| `inr_modules/mdia/train_fsia.py` | 训练循环 + 验证 + 双域早停 |
| `inr_modules/mdia/physics_losses_mdia.py` | 物理损失（bkg/uplift/depletion + 单独调用项）|
| `inr_modules/mdia/giro_dataloader.py` | GIRO 测高仪监督 |
| `inr_modules/mdia/ewma_sw_encoder.py` | DualScaleSWEncoder |
| `inr_modules/mdia/sliding_dataset.py` | SlidingWindowBatchProcessor（7-tuple 输出）|
| `inr_modules/mdia/visualization_mdia.py` | 全球切片 + EDP + hmF2 图 |
| `inr_modules/mdia/evaluation_mdia.py` | 2-panel 散点图 |

---

## 配置（`inr_modules/config_mdia.py`）

`update_config_mdia(**kwargs)` 运行时覆盖。

### 必填路径

```python
'fy_path':         r'D:\FYsatellite\EDP_data\fy_202409_clean1.npy',
'iri_proxy_path':  r'D:\code11\IRI01\output_results\iri_september_full_proxy.pth',
'sw_path':         r'D:\FYsatellite\EDP_data\kp\OMNI_Kp_F107_20240901_20241001.txt',
'giro_hmf2_path':  r'D:\c_shuju\GIRO_hmf2\processed\giro_hmf2_clean.npy',
'giro_nmf2_path':  r'D:\c_shuju\GIRO_hmf2\processed\giro_nmf2_clean.npy',
'iri_hmf2_path':   r'D:\IRI\data01\edp_peak_npy\IRI_hmF2_20240901_20241001.npy',
'iri_nmf2_path':   r'D:\IRI\data01\edp_peak_npy\IRI_NmF2_20240901_20241001.npy',
'cosmic_path':     r'D:\cosmic2\cosmic245-274-September\cosmic_september_2024.npy',
```

### FSIA 专有键

```python
# MultiScaleAdaptiveGate
'gate_h_scale': 100.0, 'gate_regime_dim': 6, 'w_gate_entropy': 0.01
# 早停
'ne_patience': 4, 'peak_patience': 12
# 廓线对齐
'w_profile_align': 0.1, 'w_profile_align_val': 0.0
# 峰场平滑（giro_mode mini-forward，独立 coords_ps）
'w_peak_smooth': 0.01, 'peak_smooth_samples': 256
# 物理损失背景信任（高度+SZA自适应）
'w_bkg_low': 0.25, 'w_bkg_high': 0.02, 'w_bkg_transition': 250.0, 'w_bkg_sharpness': 25.0
'w_bkg_night': 0.0, 'uplift_lt_sigma': 5.0
# Ne 垂直平滑
'w_ne_vert_smooth': 0.05
# IRI 梯度路径闭合
'w_iri_struct': 0.005
# GIRO 直接约束（run61 起禁用）
'w_giro_ne_val': 0.0, 'w_giro_argmax': 0.0
# NeuralETKFLayer
'enkf_n_members': 8, 'enkf_pert_hidden': 64, 'enkf_n_rank_h': 8
# run40: SW 频域分支
'use_sw_freq': True, 'sw_gate_bias_init': -1.0
# run61: FY 邻域观测
'fy_nb_dt': 1.5, 'fy_nb_dlat': 5.0, 'fy_nb_dlon': 15.0, 'fy_nb_kmax': 64
'fy_nb_k_prof': 8, 'fy_nb_n_alt': 8, 'fy_enc_heads': 4
# run64: COSMIC-2 第三数据源
'w_cosmic': 1.0
'cosmic_nb_dt': 1.5, 'cosmic_nb_dlat': 5.0, 'cosmic_nb_k_prof': 8, 'cosmic_nb_n_alt': 8
# 不确定性
'uncertainty_warmup_epochs': 0, 'nll_ramp_epochs': 1, 'log_var_regularization': 0.01
# 高度软权重
'alt_weight_center': 190.0, 'alt_weight_scale': 20.0, 'alt_weight_low': 0.3
# 兼容键（未使用但保留）
'fsia_nhead': 4, 'fsia_nlayers': 2, 'fsia_dim_ff': 256
```

---

## 数据格式

- **FY/训练 coords**: `[B, 4]` — `[lat_geo°, lon_geo°, alt_km, rel_hour]`
- **GIRO coords**: `[B, 5]` — `[lat_geo, lon_geo, alt_dummy=300, rel_hour, lat_aacgm]`
- `lat_n = lat_geo / 90`（无 AACGM）
- **alt_range**: (120, 500) km
- **IRI 峰参数 npy**: `(241, 181, 181)` = 时间×纬度×经度，分辨率 3h×1°×2°；hmF2(km)；NmF2(m⁻³, 自动 →log10)；NaN=无效

---

## Critical Gotchas

- **EWMA τ**: `tau = exp(log_tau) + offset` — **必须 `exp`，不得 `softplus`**
- **IRI proxy 单张量返回**: `forward(x, return_features=False)` → 单张量；不可 `a, b = proxy(x)` 解包
- **h_spatial 是 h_FY 的别名**: `extras['h_spatial']` 指向 h_FY，giro_mode 下为 zeros；勿混用
- **H_vert_w 不存在**: 已被 `H_COSMIC_w`（及 `H_COSMIC_u/v/a`）取代，见 NeuralETKFLayer
- **α_day/α_night 不存在**: R_FY 为纯数据驱动（`softplus(R_FY_net(r_in))`），无物理先验参数
- **FiLM 在 FusionDecoder 之前**: 数据路径是 `h_decode → regime_film_net → h_decode_mod → FusionDecoder`，不可跳过 FiLM 直接传 h_decode
- **gate_phys_net 接 h_FY**: gate_phys_net 输入为 `cat(h_FY[64], cos_SZA[1], sin_doy[1], cos_doy[1])=67D`，非 h_spatial
- **gate_regime_dim=6**: regime_desc = [alt_n, |sin_I|, kp_eff, f107_eff, cos_SZA, lat_n]；MultiScaleAdaptiveGate in_dim=136（非 134）
- **CRF proj_pre 是 192D**: `cat(f_iri[64], h_FY[64], h_COSMIC[64])`（run64 起），非旧版 128D
- **ne_vert_smooth_loss 仍存在且启用**: `w_ne_vert_smooth=0.05`，函数未删除（run66 试图删除但已 revert）
- **pearson_r_shape_loss 仍存在但 w=0**: 函数存在于 physics_losses_mdia.py 并被 train_fsia.py 导入，仅被 `w_shape=0.0` 禁用
- **run66 已 revert**: art_gate / sigma_eq_sinI / eq_art_alt_thr / w_art_obs_floor / w_bkg_art_boost 均不存在于代码中
- **gate 无 clamp**: `gate = gate_data × gate_phys`，gate_phys ∈ (0,1) → gate ∈ (0,1)。**不得恢复 lt_gate_modulation**
- **H_FY_w / H_COSMIC_w 零初始化**: 训练初期 update=0，从 IRI baseline 起步
- **h_analysis vs h_fused**: `extras['h_fused']` 是 `extras['h_analysis']` 的别名
- **K_vert = K_COSMIC**: `extras['K_vert']` 和 `extras['innov_vert']` 是 K_COSMIC/innov_COSMIC 的向后兼容别名
- **giro_mode 无需 PeakHead**: PeakHead 已移除，giro_mode 直接返回 iri_peak 的 IRI passthrough 值
- **giro_dataloader 版本差异**: FSIA 读 `extras['peak_params']['hmF2'/'NmF2']`；MDIA 读 `extras['chapman_params']['hmF2_F2'/'NmF2_F2']`
- **checkpoint 不向前兼容**: run61 删除 DualFreqSpatialNet/ResidualSIREN/PeakHead，run64 加入 COSMIC；旧 checkpoint 无法加载，必须从头训练
- **COSMIC Two-pass**: run64 起 COSMIC 独立 DataLoader，每批次先 FY 再 COSMIC，两路损失独立计算后加权合并
- **所有掩码用 `exp(−x²/σ²)`** — 禁止硬 Boolean 掩码或 `torch.abs(lat)`

---

## 历史里程碑

| Run | 关键变化 |
|---|---|
| run18 | IRITrustNet + LT-FiLM（已废弃）|
| run22 | DiagonalKalmanLayer 替代 CrossSourceAttention；移除 IRITrustNet/LT-FiLM |
| run24 | PeakHead 梯度隔离；R_FY_net 对称化（含 h_sw）|
| run26 | T3Time 启发：CRF + Regime-Aware Gating + MHDK 向量化 + SpectralSWBranch |
| **run28-B** | **回退 SpectralSWBranch（频率分辨率不足）；保留 NeuralETKFLayer + CRF + MHDK 向量化** |
| **run30** | 基线 = run28-B + peak_field_smooth_loss 各向异性（sin_MODIP² 加权 lat 项）|
| **run32** | PeakHead 形态-数值解耦：IRI 形态完全保留 + SH 低秩 bias 校准（bias_h ±60km, bias_n ±0.4 log10）|
| **run40** | **SpectralSWBranch 复活（精简版 ~3K param）+ regime-aware sw_gate(69D)**；sw_gate_bias=-2.0 |
| **run41** | ne_vert_smooth_loss 引入（w=0.05）；sw_gate_bias=-1.0 → 稳定基线 |
| **run51–57** | gate regime_desc 4→6D；FiLM FusionDecoder（regime_film_net）；SALR-H（H_FY_u/v/a）；N=4→8 ensemble；CRF 先移后恢复 |
| **run61** | **FYObsEncoder 邻域观测替代 DualFreqSpatialNet/ResidualSIREN；PeakHead 改为 IRI passthrough；CRF proj_pre 128D→192D 预留 COSMIC slot** |
| **run64** | **COSMIC-2 第三数据源（COSMICObsEncoder = FYObsEncoder 同构；NeuralETKFLayer vert 通道→COSMIC；CRF 192D 启用；Two-pass 训练）** |
| **run65** | **P1: 移除 residual_smooth + horizontal_smooth（backward -40%）；peak_field_smooth 迁移到 giro_mode mini-forward** |
| **run66** | （已 revert）试图移除 ne_vert_smooth/pearson_r_shape + 磁赤道低高度伪迹双路约束（art_gate）；revert 后代码恢复 run65 状态 |
| **run67** | 当前（基于 run65 架构状态）|

---

## ISR Validation

输出目录: `isr_validation_outputs/`

- Jicamarca: `D:\ISR\DATA\10jicamarca_is_radar(~12°S,低纬磁赤道)`
- Poker Flat: `D:\ISR\DATA\61poker_flat_is_radar(lp)\05min`

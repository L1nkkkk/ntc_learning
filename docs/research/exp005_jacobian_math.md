# EXP-005 Task 3：Decoder Jacobian 数学推导与真实 ASTC 误差传播分析

> 代码实现与逐项数值核验：[`ntc_lab/src/ntc_lab/fntc_jacobian.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/src/ntc_lab/fntc_jacobian.py) & [`ntc_lab/tests/test_exp005.py`](https://github.com/L1nkkkk/ntc_learning/blob/main/ntc_lab/tests/test_exp005.py)  
> 所有解析 Jacobian 公式均已对 `torch` 自动微分 / 中心有限差分验证通过（最大误差 $< 2 \times 10^{-3}$，避开分段激活折点）。

---

## 1. 数学推导

设未压缩潜在特征纹理为 $G = (G_0, G_1)$，经真实 `astcenc` 编解码后的纹理为 $C(G) = (C(G_0), C(G_1))$。设潜在双线性重复采样算子为 $S$，在 UV 位置 $\mathbf{u}$ 处：
$$z = S(G)(\mathbf{u}) \in \mathbb{R}^8, \qquad \varepsilon = S(C(G))(\mathbf{u}) - S(G)(\mathbf{u}) \in \mathbb{R}^8$$

解码器输出变化量为：
$$\Delta T(\mathbf{u}) = D_\theta(z + \varepsilon) - D_\theta(z) \approx J_D(z)\,\varepsilon$$

### 1.1 FNTC 单层解码器与各激活变体的解析 Jacobian

对于 $D_\theta(z) = \sigma(Wz + b)$（$W \in \mathbb{R}^{C \times 8}$，$h = Wz + b$），原始未截断 Jacobian 为：
$$J_{\text{raw}}(z) = \operatorname{diag}\!\big(\sigma'(h)\big)\,W$$

各变体的分段导数 $\sigma'(h_k)$ 为：
- **Affine**：$\sigma'(h_k) = 1$（常数 Jacobian $J_{\text{raw}} \equiv W$）。
- **Leaky ReLU ($\alpha = 0.01$)**：$\sigma'(h_k) = \mathbb{I}(h_k \ge 0) + 0.01\,\mathbb{I}(h_k < 0)$。
- **Hard-GELU**：$\sigma(h) = h \cdot \operatorname{clamp}\!\big(\frac{h + 1.5}{3}, 0, 1\big)$，
  $$\sigma'(h_k) = \begin{cases} 0, & h_k \le -1.5 \\ \dfrac{2h_k + 1.5}{3}, & -1.5 < h_k < 1.5 \\ 1, & h_k \ge 1.5 \end{cases}$$
- **Hard-Swish（FNTC 默认）**：$\sigma(h) = h \cdot \dfrac{\operatorname{clamp}(h + 3, 0, 6)}{6}$，
  $$\sigma'(h_k) = \begin{cases} 0, & h_k \le -3 \\ \dfrac{2h_k + 3}{6}, & -3 < h_k < 3 \\ 1, & h_k \ge 3 \end{cases}$$
- **EXP-003 MLP 参考**：逐层矩阵链式法则 $J_{\text{raw}}(z) = W_L \operatorname{diag}(m_{L-1}) W_{L-1} \cdots \operatorname{diag}(m_1) W_1$，其中 $m_\ell = \mathbb{I}(h_\ell > 0)$。

### 1.2 实际部署后处理（输出截断 + NormalGL 单位化）的链式扩展

在真实渲染部署与 `pbr_metrics.py` 评估中，解码输出 $y_{\text{raw}} = D_\theta(z)$ 需先截断至 $y_{\text{c}} = \operatorname{clamp}(y_{\text{raw}}, 0, 1)$，再对切线空间法线通道片 $y_n = y_{\text{c}}[s_0:s_1] \in [0,1]^3$ 解包为 $n = 2 y_n - 1$，经单位化 $\hat{n} = n / \|n\|_2$ 后回映至 $\tilde{y}_n = (\hat{n} + 1)/2$。其精确局部导数为：

1. **截断门控矩阵**：$G_{\text{clamp}} = \operatorname{diag}\!\big(\mathbb{I}(0 < y_{\text{raw},k} < 1)\big)$。
2. **NormalGL 球面投影 Jacobian**：由于 $\tilde{y}_n = \frac{1}{2}\left(\frac{2y_n - 1}{\|2y_n - 1\|_2} + 1\right)$，系数 $2$ 与 $\frac{1}{2}$ 恰好抵消：
   $$J_{\text{norm}}(y_n) = \frac{\partial \tilde{y}_n}{\partial y_n} = \frac{1}{\|n\|_2}\Big(I_3 - \hat{n}\hat{n}^\top\Big)$$
   可见**沿法线径向（$\parallel \hat{n}$）的输出扰动被完全零空间投影吸收**，仅有切向（法线角度偏转）残余误差传播到最终着色器法线中！
3. **部署态有效 Jacobian**：
   $$J_{\text{eff}}(z) = J_{\text{post}}(y_{\text{raw}})\,G_{\text{clamp}}\,J_{\text{raw}}(z)$$

### 1.3 压缩变化量 $\Delta T$ vs 对真值 $T_{\text{gt}}$ 总误差的严格区分

设材质输出加权矩阵为 $\Lambda = \operatorname{diag}(\lambda_1, \dots, \lambda_C) \succeq 0$，局部二次型度量张量为：
$$M(z) = J_{\text{eff}}(z)^\top \Lambda J_{\text{eff}}(z) \in \mathbb{R}^{8 \times 8}$$

**关键数学区分**：$\varepsilon^\top M(z) \varepsilon \approx \|\Delta T\|_\Lambda^2$ 度量的是**压缩引起的输出漂移** $\|D_\theta(z+\varepsilon) - D_\theta(z)\|_\Lambda^2$，而非相对真实材质 $T_{\text{gt}}$ 的总重建误差。若 $r_0 = D_\theta(z) - T_{\text{gt}}$ 为压缩前模型残差，则总误差满足：
$$\|D_\theta(z + \varepsilon) - T_{\text{gt}}\|_\Lambda^2 = \underbrace{\|r_0\|_\Lambda^2}_{\text{预压缩残差}} + \underbrace{2\,r_0^\top \Lambda\,\Delta T}_{\text{交叉项}} + \underbrace{\|\Delta T\|_\Lambda^2}_{\text{一阶由 }\varepsilon^\top M \varepsilon\text{ 近似}}$$
仅当模型预压缩精度较高（$\|r_0\| \ll \|\Delta T\|$）时，最小化 $\varepsilon^\top M \varepsilon$ 才近似等价于最小化总误差；否则（如 M1 解码器微调或 M4-C `material_true` 目标）必须直接面向 $T_{\text{gt}}$ 计算总误差以利用交叉项。

---

## 2. 真实解码敏感性与 ASTC 误差传播实测（512²，3 材质均值）

### 2.1 各架构 Jacobian 敏感度与通道各向异性（`clamp_01` 部署截断）

| 预设 | 解码器 | `||J||_F` 均值 | 空间变异 CV | 谱范数 `σ_1` | `σ_8` | Grid0 敏感占比 | Grid1 敏感占比 | 8通道对角敏感最大/最小比 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Perf | Affine | 3.629 | 0.057 | 2.244 | 0.183 | 62.8% | 37.2% | 3.28× |
| Perf | LeakyReLU | 3.596 | 0.047 | 2.256 | 0.186 | 62.6% | 37.4% | 3.36× |
| Perf | **Hard-Swish** | 3.431 | 0.076 | 2.479 | 0.153 | 59.9% | 40.1% | **2.50×** |
| Perf | **EXP-003 MLP** | **2.244** | **0.121** | **1.366** | 0.053 | 58.9% | 41.1% | **7.39×** |
| Qual | **Hard-Swish** | 3.630 | 0.084 | 2.770 | 0.267 | 52.7% | 47.3% | 1.99× |
| Qual | **EXP-003 MLP** | **2.154** | 0.096 | **1.219** | 0.050 | 56.9% | 43.1% | **3.69×** |

在 `stone_paving070`（Performance, Hard-Swish）上，全局度量 $M_{\text{global}} = \mathbb{E}_z[J^\top \Lambda J]$ 的特征值谱为 `[5.660, 2.026, 1.617, 1.070, 0.583, 0.380, 0.213, 0.073]`，**最大与最小本征敏感度相差 77.5 倍**，说明不同潜在特征方向对材质重建的影响存在强烈各向异性。

### 2.2 真实 ASTC 6×6 扰动传播与一阶 Taylor 精度验证

| 预设 | 解码器 | 真实潜在 $\text{MSE}(\varepsilon)$ | 真实 $\|\Delta T\|^2$ | Taylor 1阶 $\|J\varepsilon\|^2$ | 非线性残差占比 | $\cos(\Delta T, J\varepsilon)$ | 像素相关 `r(eps^2, dT^2)` | **像素相关 `r(Taylor, dT^2)`** | 放大比 $\Delta T^2/\varepsilon^2$ | 压缩前 PSNR (dB) | ASTC 后 PSNR (dB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Perf | Affine | 0.00066 | 0.00108 | 0.00110 | 2.3% | 0.989 | 0.875 | **0.994** | 1.393 | 40.86 | 31.84 |
| Perf | LeakyReLU | 0.00070 | 0.00111 | 0.00112 | 1.6% | 0.991 | 0.858 | **0.996** | 1.365 | 41.07 | 31.63 |
| Perf | Hard-Swish | 0.00089 | 0.00107 | 0.00111 | 4.1% | 0.983 | 0.866 | **0.985** | 1.112 | 40.72 | 31.81 |
| Perf | **EXP-003 MLP** | **0.00128** | 0.00100 | 0.00102 | 5.4% | 0.979 | 0.835 | **0.980** | **0.659** | **45.18** | 32.57 |
| Qual | Affine | 0.00077 | 0.00103 | 0.00107 | 3.6% | 0.983 | 0.786 | **0.985** | 1.158 | 43.60 | 31.48 |
| Qual | Hard-Swish | 0.00101 | 0.00110 | 0.00117 | 6.2% | 0.974 | 0.797 | **0.974** | 0.953 | 44.76 | 31.81 |
| Qual | **EXP-003 MLP** | **0.00172** | 0.00097 | 0.00098 | 5.4% | 0.976 | 0.758 | **0.975** | **0.493** | **48.89** | 31.66 |

### 2.3 受控实验得出的三个核心机制结论

1. **一阶 Jacobian 二次型精确刻画真实 ASTC 输出失真**：  
   即使在非线性的 `Hard-Swish` 与 `EXP-003 MLP` 上，真实 ASTC 扰动 $\Delta T$ 与一阶 Taylor 预测 $J_D(z)\varepsilon$ 的余弦相似度高达 **0.974–0.991**，高阶非线性残差仅占 **1.6%–6.2%**；更重要的是，逐像素空间相关性从潜在 MSE 的 `0.73–0.87` 跃升至 Taylor 二次型的 **`0.974–0.996`**。这为利用 $M(z) = J_D^\top \Lambda J_D$ 指导 ASTC 块压缩提供了坚实的数值基础。
2. **揭示“复杂 MLP 压缩后优势缩水”的真正原因（反驳单纯“扰动更敏感”的朴素假设）**：  
   实测显示，`EXP-003 MLP` 的 Jacobian 范数（$2.15\text{--}2.24$）和扰动放大比（$0.49\text{--}0.66$）其实**显著低于**单层 `Hard-Swish`（$3.43\text{--}3.63$，$0.95\text{--}1.11$）。在固定同尺度各向同性高斯注入（$\sigma = 0.025$）下，`EXP-003 MLP` 反而保持 **34.79 dB**（相比 Hard-Swish 的 **30.47 dB** 抗扰动更强）。但它在真实 ASTC 6×6 压缩时产生的**潜在特征误差 $\text{MSE}(\varepsilon)$ 高达 `0.00172`（Quality）**，是 `Affine`（`0.00077`）的 **2.23 倍**、是 `Hard-Swish`（`0.00101`）的 **1.70 倍**。复杂 MLP 把更多高频、非共线信息塞进潜特征网，使其更加抗拒 ASTC 压缩；两相抵消后，最终材质输出漂移 $\|\Delta T\|^2 \approx 0.0010$ 在所有解码器间几乎拉平（约 `31.5–32.6 dB` 上限），从而抹平了 MLP 压缩前的 4–5 dB 表达优势。
   - **跨架构真实 ASTC 误差场互换因果验证（Quality 6×6）**：将 `EXP-003 MLP` 潜在网格的真实 ASTC 误差场直接注入 `Hard-Swish` 网格/解码器时，材质 PSNR 在三种材质上全线崩塌（`stone_paving070`: `27.79 → 25.90 dB`，`composite_rusty_metal`: `39.85 → 30.47 dB` 暴跌 **9.38 dB**，`ground_068`: `27.84 → 24.37 dB`）；反之把 `Hard-Swish` 的真实 ASTC 误差场注入 `EXP-003 MLP` 时，PSNR 全部显著回升（`28.36 → 29.85`、`37.91 → 43.41`、`28.74 → 30.38 dB`）。这直接隔离并因果证明：**MLP 压缩后退化主要源自其潜特征网格更难被 ASTC 压缩，而非解码器自身 Jacobian 更敏感**。
3. **跨通道误差耦合与通道排列极度重要（受控扰动实验）**：  
   在保持完全相同潜在误差总能量 $\mathbb{E}[\|\varepsilon\|^2]$ 的前提下（Quality Hard-Swish 6×6）：
   - 真实 ASTC 误差：`31.81 dB`
   - 同协方差高斯噪声：`31.79 dB`（几乎复现真实 ASTC 损失）
   - 同各通道方差但不含非对角协方差的高斯噪声：`30.29 dB`（下降 **1.52 dB**）
   - 同总能量各向同性高斯噪声：`30.18 dB`（下降 **1.63 dB**）
   - **通道随机置换的真实 ASTC 误差：`29.89 dB`（下降 1.92 dB！）**  
   这直接证明：**相同总量的潜在 MSE 落在不同潜通道方向及不同协方差结构上，会产生接近 2 dB 的材质画质差异**。仅看潜空间均方误差 $\varepsilon^\top \varepsilon$ 无法可靠预测最终材质失真。

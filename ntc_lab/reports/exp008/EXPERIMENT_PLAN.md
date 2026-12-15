# EXP-008 实验计划（Experiment Plan）：FNTC 跨 Mip 特征共享、固定角色分工与联合压缩优化

## 一、研究目标与工程约束

1. **核心研究目标**：在保持合理重建质量、硬件块压缩（ASTC）、纹理过滤能力与轻量解码优势的前提下，通过将双纹理 FNTC（`1R + 0.5R`）合并为单张具有独立可学习 Mip Chain 的标准 RGBA ASTC 纹理，力争在 GPU 完整纹理显存上相比 `EXP-007 Balanced (198,690 B)` 节省约 **20%**，并在同预算（约 `158 KB`）下与重新优化的双纹理基线 `B1 (8×6 / 6×6, 157,938 B)` 公平竞争。
2. **硬件与测量边界（严禁混淆）**：
   - 本地设备为 **NVIDIA RTX 5060**（PyTorch CUDA `2.9.1+cu128`），桌面 GPU 原生 `textureCompressionASTC_LDR = false`。
   - 所有 ASTC 编码与解码均通过 **官方 ARM `astcenc v5.3.0`**（`OfficialASTCCodec`）真实执行。
   - 连续 LOD、三线性、亚像素与各向异性过滤指标均基于 **软件参考采样器** 测量，明确区分 `cpu_ref_aniso` 与原生硬件 ASTC TMU 采样。

---

## 二、Task 0 基础设施统一规范

| 审计项 | 此前实现问题 | EXP-008 统一规范 |
|---|---|---|
| 0.1 Mip Chain 字节统计 | `exp007_multiscale.py` 存在 `max_mip=4` 截断，漏计尾部 mip | 统一统计至 `1×1`，净载荷 `ceil(W/bw)*ceil(H/bh)*16`（不含 16B `.astc` 头），区分 `max_trained_mip` / `max_evaluated_mip` / `max_encoded_mip` / `num_allocated_mips_total` |
| 0.2 多尺度状态一致性 | 局部优化时邻接 grid 保持可训练状态但被丢弃，且未重评所有受影响 LOD | `refit_decoder_post_astc` 严格冻结全部特征网格（`requires_grad=False`）；Joint ASTC 更新物理 mip $G_j$ 时重评全部受影响整数与连续 LOD |
| 0.3 各向异性过滤 | `aniso2x_lod1.0` 与 `trilinear_1.5` 使用相同等效 LOD 偏移，数值完全碰撞 | 实现基于 UV Jacobian 特征椭圆与长轴多点采样的 CPU 参考各向异性滤波器 `sample_physical_gt_aniso_ref` 与 `decode_anisotropic` |
| 0.4 物理过滤与后处理顺序 | 需严格统一训练、评价与部署 | Albedo 在线性 sRGB 空间过滤，Normal 在 $[-1,1]$ 向量空间过滤并归一化；Decoder 固定执行 `Affine/Act -> clamp[0,1] -> Normal normalize` |

---

## 三、完整任务矩阵（Tasks 1–9）

- **Task 1（双纹理强基线）**：`B0 (1R+0.5R, 6×6/6×6 = 198,690 B)`、`B1 (1R+0.5R, 8×6/6×6 = 157,938 B)`、`B2 (0.75R+0.5R, 6×5/6×5 = 154,050 B)`、`B3 (1R+0.25R, 6×6/6×6 = 169,106 B)`、`B4 (1R+0.5R, 8×5/8×6 = 170,850 B)`、`B5 (原论文式 Hard-Swish Decoder)`，全部采用相同训练预算与联合 ASTC 优化。
- **Task 2（容量与共享损失隔离）**：对比 `A0 (Dual R+0.5R)`、`A0.5 (Staggered Decoupled Per-LOD)`、`A1 (Sliding Window)`、`A2 (Sliding + Indep Decoder)`、`A3 (3-Mip Sliding)`、`A4 (3-Mip + Indep Decoder)`。
- **Task 3（固定奇偶角色）**：`A1` vs `D1`（$A(l)=l+(l\bmod 2), B(l)=l+1-(l\bmod 2)$），对比 `zero` 与 `clamp_last` 1×1 边界规则。
- **Task 4（固定角色 + LOD 条件调制）**：`D1`、`D1-Bias`、`D1-Scalar`、`D2 (direct / exp / tanh_0.5 / tanh_0.75 / reg)`、`D3 (full 4×4 / orth / id+rank1 / id+rank2)`、`A2`。
- **Task 5（跨 Mip 冲突与频谱机制诊断）**：
  - 5.1 原始余弦、$M_j^{-1}$ 白化余弦、输出空间 Jacobian 余弦、每通道/每 ASTC 块负余弦比例，以及单 LOD 因果步长负迁移干预测试；
  - 5.2 $W_A$ vs $W_B$ 输出方差、Jacobian 占比与去分支质量损失；
  - 5.3 等分辨率双纹理特征 CCA、主子空间夹角、白化奇异谱与线性预测残差；
  - 5.4 稀疏双线性算子 $U$ 投影残差 $R=(I-P_U)Y$ 的有效秩与 4D Eckart-Young 理论上限。
- **Task 6（精确连续 LOD）**：验证 `D1/D2` 3 次采样合并公式代数等价性；连续 LOD 扫描 $[0,5]$、轨迹闪烁、亚像素偏移、最末级截断、参考各向异性采样；对比 `A2` 近似连续解码方案；输出 HLSL/GLSL 参考 Shader。
- **Task 7（跨尺度 Decoder-aware 联合 ASTC）**：联合敏感度矩阵 $M_j$、无重复压缩的干净预压缩候选池、Block-Disjoint GPU 块选择、坐标系旋转/动态范围等价性检查与多轮交替优化。
- **Task 8（完整联合消融）**：`E0..E8`、`A2`、`B0`、`B1`、`B4` 完整消融矩阵。
- **Task 9（多尺度进一步探索）**：9.1 采样尺度偏移（分段三线性）、9.2 UV 相位错开（Intel 2025）、9.3 分组共享（NTC-style `G2_grouped`）、9.4 辅助 `R/4` 网格/链、9.5 降最高分辨率（`480/448/384`）对比匹配预算双纹理基线。

---

## 四、分阶段执行计划与 CLI 命令

- **Phase 1（快速机制验证，$256^2$，4 核心材质）**：`stone_paving070`, `ground_068`, `metal_plates013`, `composite_rusty_metal`，完成 Tasks 0–9。
- **Phase 2（正式架构筛选，$512^2$，6 核心材质）**：`ground_068`, `stone_paving070`, `brick_092`, `fabric_084`, `composite_rusty_metal`, `metal_plates013`，真实 `astcenc` 全链路对比双纹理基线（Task 1）、固定角色边界规则（Task 3）、跨 Mip 机制诊断（Task 5）与多尺度 RD 探索（Task 9）。
- **Phase 3（多材质多随机种子最终验证，$512^2$，9 材质 × 3 种子 `[0,1,2]`）**：包含 EXP-007 原有 6 核心材质 + 3 未见材质 `wood_098`, `leather_037`, `composite_planks037a`，输出配对差值、最差材质表现与 10,000 次配对 Bootstrap 95% 置信区间（9 种最终候选架构共 243 模型）。
- **Phase 4（$1024^2$ 分辨率扩展验证）**：在 3 典型材质上验证 `B0, B1, D1_FixedRole, D1_Bias, D2_FixedMod, G2_Grouped` 共 18 模型的分辨率扩展一致性。

### 执行命令（在 `ntc_lab/` 目录运行）

```bash
# 单元测试（含字节审计、冻结Refit、物理过滤、连续LOD等价性、坐标变换等价性、稀疏U算子）
.venv/Scripts/python.exe -m pytest tests/test_exp008.py -v

# 分阶段运行
.venv/Scripts/python.exe -m ntc_lab.cli exp008 --config configs/exp008_shared_mip.yaml --phases phase1
.venv/Scripts/python.exe -m ntc_lab.cli exp008 --config configs/exp008_shared_mip.yaml --phases phase2 --tasks 1,3,5,9
.venv/Scripts/python.exe -m ntc_lab.cli exp008 --config configs/exp008_shared_mip.yaml --phases phase3
.venv/Scripts/python.exe -m ntc_lab.cli exp008 --config configs/exp008_shared_mip.yaml --phases phase4

# 断点续跑（默认跳过已完成组合）与重绘图表
.venv/Scripts/python.exe -m ntc_lab.cli exp008 --config configs/exp008_shared_mip.yaml --phases phase3
.venv/Scripts/python.exe -m ntc_lab.cli exp008 --config configs/exp008_shared_mip.yaml --phases figures
```

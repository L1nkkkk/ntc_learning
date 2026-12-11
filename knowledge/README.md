# NTC-Lab 核心知识图谱（EXP-003 理论节点索引）

本目录记录 **多通道 PBR 材质联合神经表达（EXP-003）** 的 9 个核心数学与工程知识节点。所有节点均与本仓库的实验代码、NVIDIA RTXNTC SDK v0.10.1 源码及交互式教学页面一一对应。

## 知识关联图

```
[01 多通道函数表达] ──(统计相关性)──▶ [02 联合信息熵与互信息]
        │                                       │
        │ (线性低秩基线)                         │ (非线性潜在表示)
        ▼                                       ▼
[03 PCA/SVD 与低秩近似] ◀─────────────▶ [04 潜在空间]
                                                │
        ┌───────────────────────────────────────┴─────────────────────────┐
        ▼                                                                 ▼
[05 参数共享 (2×2 因子)]                                        [06 Feature Grid 可微插值]
        │                                                                 │
        ▼                                                                 ▼
[08 多目标损失与梯度竞争] ◀──────────────────────────────────── [07 多输出 MLP]
        │                                                                 │
        └──────────────────────────────┬──────────────────────────────────┘
                                       ▼
                        [09 自动微分与计算图 (EXP-003-C)]
```

## 节点清单

| 编号 | 知识节点 | 对应 NTC 环节 | 源码入口 | 实验 / 交互入口 |
|---|---|---|---|---|
| 01 | [多通道函数表达](01_multi_channel_representation.md) | 纹理集张量 `T(u,v) ∈ R^C` | `ntc_lab/src/ntc_lab/data/pbr.py` | `EXP-003` 数据集 & 教学页 Step 1 |
| 02 | [联合信息熵与互信息](02_joint_entropy_and_mutual_information.md) | 通道冗余与非线性依赖度量 | `ntc_lab/src/ntc_lab/analysis/pbr_stats.py` | `EXP-003-B` & `stats_phase` |
| 03 | [PCA、SVD 与低秩近似](03_pca_svd_low_rank.md) | 线性压缩上限与特征降维对照 | `ntc_lab/src/ntc_lab/codecs/pbr_baselines.py` | `baselines_phase` (`pca_linear_u8`) |
| 04 | [潜在空间](04_latent_space.md) | 特征向量 `z(u,v) ∈ R^d` | `ntc_lab/src/ntc_lab/models/pbr_models.py` | `EXP-003-A` & 教学页 Step 5 |
| 05 | [参数共享](05_parameter_sharing.md) | 共享 Grid vs 共享 MLP (`A/B/C/D`) | `ntc_lab/src/ntc_lab/models/pbr_models.py` | `EXP-003-A` 2×2 因子分解 |
| 06 | [Feature Grid 的可微插值](06_differentiable_grid_interpolation.md) | UV → 双线性采样 & 梯度回传 | `ntc_lab/src/ntc_lab/models/grid.py` | `EXP-003-C` & 教学页 Step 2–4 |
| 07 | [多输出 MLP](07_multi_output_mlp.md) | 非线性条件/联合解码器 | `ntc_lab/src/ntc_lab/models/base.py` | 教学页 Step 6–7 |
| 08 | [多目标损失与梯度竞争](08_multi_objective_loss_and_gradient_competition.md) | 加权重建误差与梯度夹角冲突 | `ntc_lab/src/ntc_lab/pbr_metrics.py`, `pbr_train.py` | `loss_ablation` & 梯度余弦诊断 |
| 09 | [自动微分与计算图](09_autodiff_and_computation_graph.md) | 单步正向→反向→Adam 参数更新 | `ntc_lab/src/ntc_lab/pbr_train.py` | `EXP-003-C` & 教学页 Step 8–11 |

# EXP-011 · 跨组插值小实验

目标是判断 C-SCA8 在 LOD 1.5 的损失能否通过一个共享的插值参数 β 修复，并核对 LOD 3.5 和整个区间的代价。复用 EXP-010 的部署模拟，不训练网络、不调用 ASTC 编码器。

## 第一次只跑这一条

在保存了 EXP-010 本地模型的工作目录切到本分支，进入 `ntc_lab`。沿用之前的 Python 环境和 PBR 数据。

```powershell
uv run --frozen ntc-lab exp011 --device cuda
```

默认材质为 `stone_paving070`，256²，seed 0。程序读取 `runs/exp010_csca8/stone_paving070_256_s0/joint/` 下的 `L3_G2_0.0` 和 `L3_mean_0.2`。两者均需 `model.pt` 和 `result.json`，C-SCA8 还需 `modulation.bin`。这些文件在 Git 忽略目录中。若换了工作目录，请传 `--exp010-root <原来的runs/exp010_csca8目录>`，数据移动后可传 `--pbr-root <pbr_exp003目录>`。缺文件时程序会停止，不会重跑 EXP-010。

在同类设备上，程序会自动核对未调权的中点与原始 deploy 结果，容差 0.001 dB。以下是 [EXP-010 的已知基准](../exp010/joint_results.csv)。

| LOD | G2 原始 PSNR | C-SCA8 原始 PSNR | 初始差值 |
|---|---:|---:|---:|
| 1.5 | 33.8821 | 33.5957 | −0.2864 dB |
| 3.5 | 37.2586 | 37.1698 | −0.0888 dB |

## 如何判断

打开 `runs/exp011_cross_group/stone_paving070_256_s0/joint/L3_mean_0.2/summary.csv`。先看 `L3_mean_0.2` 的两行。

- `gain_db` 表示调权后相对自己原始插值的变化。`vs_linear_g2_db` 为调权后相对原始 G2 的差值，达到 0 表示追平。`vs_fitted_g2_db` 也给 G2 相同的调权机会。
- `interior_gain_db` 是区间内七个测试点的平均变化。查看 `worst_gain_db` 和 `curve.csv`，防止中点改善掩盖邻近 LOD 退化。`normal_change_deg` 越小越好。
- `decomposition.csv` 按属性拆解调权前的中点误差。先看 `property=all` 的 `delta_*` 列，再看法线和颜色。差值均为当前模型减 G2，单位为 MSE。若交叉项增大且抵消了端点改善，数据支持误差抵消减弱的解释。若非线性余项主导，需要检查物理空间插值、clamp 和法线归一化。

交给分析模型时保留整个输出目录，特别是 `summary.csv`、`curve.csv`、`decomposition.csv`。一次单材质结果只能用于判断下一步是否值得扩大验证。

## 协议

只在 LOD 1→2 与 3→4 使用 `w(t) = t + β t (1 - t)`。在后处理前对原始解码端点按 w 插值，物理 GT 始终使用 t。β 在 [−1, 1] 内保证单调和端点不变。组内采样不变。每个模型各拟合一个 β，两个区间共用。若实际部署单独存一个 FP16 β，调制预算需另外计 2 B。

使用新的 8192 个随机 UV，在 65 个等距 β 候选中按两个区间内 t ∈ {0.25, 0.5, 0.75} 的平均 PSNR 选择。`fit.csv` 保留两区间各自分数。测试复用 EXP-010 半整数的 32768 个 UV，每段间隔 1/8，包含端点。`run.json` 记录种子与输入指纹。

设 e₀、e₁ 为两个端点经后处理后的重建误差。中点 MSE 分解为 `(MSE₀ + MSE₁) / 4`、`mean(e₀ · e₁) / 2` 和非线性余项，均按 UV 和通道取平均。`centered_corr` 先逐通道减均值再计算归一化相关性，不能直接代替未中心化的交叉项。

如需复查冻结方案，可另加 `--case balanced_learned_0.4`。这会读取同阶段的 `identity_G2_0.0`、目标案例及 EXP-009 原始 V4 骨干。若原检查点移动，用 `--source <原V4文件.pt>` 指定，程序会检查哈希。

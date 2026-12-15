# EXP-010 · C-SCA8 中心化尺度衰减

当奇数 LOD 需要更低的局部对比度时，直接缩放特征也会移动通道均值。这个实验分别检验缩放中心、衰减范围和参数量化的影响。所有正式结果都由本地运行生成。

## 本地执行

在仓库的 `ntc_lab` 目录执行。可以沿用 EXP-009 的 Python 3.12 环境。新环境先运行 `uv sync --frozen --extra validation`。Windows 上默认查找仓库 `tools/astcenc`，其他平台可以把环境变量 `NTC_ASTCENC_PATH` 指向本机的 astcenc 可执行文件。

```powershell
uv run --frozen ntc-lab exp010 --phase both --plan
uv run --frozen ntc-lab exp010 --phase both --smoke --device cpu
uv run --frozen ntc-lab exp010 --phase both --device cuda
```

- `--plan` 只列出案例数和本地检查点状态。`--smoke` 用 32² 合成材质、短训练和真实 ASTC 检查流程，单独写入 `smoke/`。
- 默认只跑 `--phase frozen`。`--phase both` 每种材质和种子包含 33 个冻结案例和 17 个联合训练案例。默认配置为 3 种材质、256²、seed 0、ASTC 6×6。固定配置见 [exp010_csca8.yaml](../../configs/exp010_csca8.yaml)。
- 数据来自 EXP-009 的 `../datasets/pbr_exp003`。可以通过 `--pbr-root` 指定数据目录。正式运行使用本地原始或处理后的 PBR 数据，早期小样使用导出的 8 bit PNG，数值可能有差异。
- 冻结阶段优先读取 `runs/exp009_shared_sca/models/task2_{material}_sz{size}_V4_G2_SCA8_s{seed}.pt`。可用 `--checkpoint-dir` 指定模型目录。缺失时按原 Task 2 流程在 EXP-010 下单独重建 V4，包含 L0 训练和一轮联合选块。若只允许使用现有模型，追加 `--require-checkpoints`。务必确认旧检查点来自 6×6 实验，原始文件名不含块规格。
- 按案例续跑。配置、输入张量或检查点发生变化时使用新的 `--output`，或用 `--force` 重跑。指定 `--device cuda` 时如 CUDA 不可用会立即报错。

先看最小对照，再扩到多种子时，可以分别运行以下命令。

```powershell
uv run --frozen ntc-lab exp010 --phase frozen --materials stone_paving070 --centers zero,mean --alphas 0.1,1 --fit-loss balanced --require-checkpoints
uv run --frozen ntc-lab exp010 --phase both --device cuda --size 512 --seeds 0,1,2 --centers zero,mean --alphas 0.4,1 --output runs/exp010_512
```

## 变量与对照

对同一 UV 的一对特征图，令 `x = concat(G[2k], G[2k+1])`。偶数端点使用 `x`，奇数端点使用 `x - αu ⊙ (x - μ)`。可学习量 `u` 的每一维都在 [0, 1]，实际增益为 `s = 1 - αu`。使用 α ∈ {0.1, 0.2, 0.4, 1}。同一组内直接插值增益，跨组插值当前奇数端点和下一组偶数端点，最后执行 clamp 和法线归一化。

实现上把中心项写为奇数端点的偏置修正 `W @ (αu ⊙ μ)`，因此可复用 EXP-009 的采样和解析 Jacobian。每次 ASTC 选块期间固定中心，选块结束后刷新统计中心。仅 `group` 在未量化时逐组精确保留特征均值。共享中心仍可能留下组间偏移。

| center | 缩放中心 | 量化调制载荷 |
|---|---|---|
| G2 | 恒等对照 | 0 B |
| zero | 原点 | 8 B |
| mean | 前三组空间通道均值的等权平均 | 16 B |
| learned | 从共享均值初始化并优化 8 个中心 | 16 B |
| group | 每个完整组各自的通道均值 | 8 + 8 × 完整组数 B |

**冻结阶段**固定同一 V4 检查点的网格、W 和 b，移除旧增益后构建恒等 G2。用 8192 个配对随机 UV 和有界 L-BFGS-B 拟合 8 个 u，learned 额外优化 8 个 μ。`delta` 最小化 0→1、2→3、4→5 总差分残差能量与 GT 总差分能量之比。`balanced` 对 1、3、5 及 0.5 到 4.5 的五个半整数 LOD 等权最大化平均 PSNR。拟合和测试使用不同的随机种子。测试集整数 131072 点，半整数取同批前 32768 点。

**联合阶段**每个案例独立从相同种子训练，继承 EXP-009 训练预算，使用 L3 和 λΔ=0.5。Adam 每步后把 u 投影回可行域。mean 与 group 随网格更新，learned 通过梯度更新。全链 ASTC 编解码后冻结网格、关闭 QAT，保留 L3 连续 LOD 与差分监督做 250 步重拟合。每轮联合选块后再重拟合。`stages` 记录阶段增益、损失及换块数。联合阶段的 α 也影响实际增益步长，判断取值范围的影响优先看冻结结果。

## 读数与交付

输出位于 `runs/exp010_csca8/`。`results.csv`、`summary.csv` 只汇总本次选定的案例，包括复用的结果。`frozen_results.csv` 和 `joint_results.csv` 按阶段写出。用完整参数再执行一次 `--phase both` 可从已有文件重新汇总。每个案例的 `result.json` 保存输入指纹、参数、优化状态、阶段记录和指标。联合阶段另存 `model.pt`，其中包含 ASTC 解码后的特征。运行文件在 Git 忽略目录内。

| precision | W 和 b | 调制编码 |
|---|---|---|
| fp32 | FP32 | 浮点参考 |
| direct_u8 | FP32 | 直接量化 s，中心按特征编码量化 |
| u8 | FP32 | 归一化 u 和中心各 8 bit |
| scale16 | FP16 | 仅 zero 对照，直接存 8 个 FP16 增益 |
| deploy | FP16 | 归一化 u 和中心各 8 bit |

量化模拟先舍入再以 FP32 解码。`modulation.bin` 保存 8 个 `round(255u)`，然后按行保存中心码，中心解码为 `code/256 - 255/512`。α 和中心策略来自实验规格。`bpp` 统计整条 ASTC 净载荷、W、b 和调制字节，按原图像素数折算，未计容器头、布局对齐和实验规格。原生 GPU 耗时与实际分配显存需另测。

1. 对比同一目标、α 和精度下的 zero 与 mean。查看 `edelta_dc` 与 `edelta_ac`，二者之和为 `edelta`。DC 是逐组逐通道残差的空间均值能量除以 GT 总差分能量。检查缩放中心是否缓解均值漂移。
2. 分开检查 `odd_psnr`、`intra_half_psnr`、`cross_half_psnr`、`edelta_normal` 和 `half_normal_deg`。冻结阶段同精度的 LOD0 应与恒等 G2 一致。`vs_g2_*` 的符号为本方案减 G2，匹配材质、种子、阶段和 W/b 精度。
3. 比较 direct_u8 和 u8 隔离归一化的量化收益。用 zero 的 scale16 和 mean 的 deploy 比较相同 16 B 预算。检查 `min_scale`、各通道的 `scale_values` 和逐材质退化项。
4. 汇总时保留 `fit_ok` 与 `fit_status`。`fit_warnings` 非零的均值包含未收敛拟合，须回查。GT 差分能量过低的通道留空。合成冒烟结果只用于检查程序。

单元测试可用 `uv run --frozen --extra validation python -m pytest -q tests/test_exp010.py tests/test_exp009.py` 运行。

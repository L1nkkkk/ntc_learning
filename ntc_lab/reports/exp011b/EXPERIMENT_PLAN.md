# EXP-011B · 选择性跨组插值

在 Stone 上选出的固定系数 `(-0.3125, 0)` 能否迁移到 Ground 和 Metal？给普通 G2 同样的调权机会后，C-SCA8 还有多少收益？本轮只测两个跨组区间的部署模拟画质。

## 本地运行

在上次跑通 EXP-011 的工作目录切到本分支，进入 `ntc_lab`。默认使用三种材质、256²、seed 0、联合训练 L3、ASTC 6×6 和 `mean α=0.2`。

```powershell
uv run --no-sync ntc-lab exp011b --device cuda --prepare-missing
```

- 输入齐全时直接评估。若只允许读取已有模型，去掉 `--prepare-missing`。仅检查文件是否齐全可用 `uv run --no-sync ntc-lab exp011b --device cuda --check`，退出码 2 表示输入缺失。
- `--prepare-missing` 优先使用处理后的张量或本地原图。缺图时先查两个子模块，再从固定版本的 GitHub 上游按需下载 CC0 JPEG，写入前核对 [SHA-256 清单](../../configs/exp011b_assets.json)。所有 16 张图合计约 60 MB。
- 每个材质读取 `runs/exp010_csca8/<material>_256_s0/joint/` 下的 `L3_G2_0.0` 与 `L3_mean_0.2`。两者都要有 `model.pt` 和 `result.json`，后者还需要 `modulation.bin`。允许补齐时仅为缺少文件的案例调用 EXP-010，沿用其训练配置和 ASTC 流程。已有完整案例会复用，EXP-010 汇总表保持原样。若仅有上次 Stone 的两个模型，本次需补训四个。
- 仅跑另外两种材质可加 `--materials ground_068,metal_plates013`。移动过输入目录时使用 `--exp010-root` 和 `--pbr-root`。若要将结果直接写进报告目录可加 `--output reports/exp011b`，结果文件同名时会更新。
- 复用已有虚拟环境即可。全新环境可先按 [README](../../README.md) 建好 Python 3.12 环境。如命令行导入缺少 BCn 依赖，在 `ntc_lab` 执行 `uv pip install ispc-texcomp==1.0.1 texture2ddecoder==1.0.6` 后继续使用 `uv run --no-sync`。补训需要 astcenc，仓库提供 Windows 版，其他平台可将 `NTC_ASTCENC_PATH` 指向可执行文件。

## 对照和拟合

每个材质、每个模型分别比较四种方案。额外字节仅计算每个模型存储的 FP16 β，固定常数可以写入 Shader。C-SCA8 自身的 16 B 调制参数另计。

| 策略 | 1→2 | 3→4 | 额外字节 |
|---|---|---|---:|
| `linear` | 0 | 0 | 0 |
| `shared` | 两段共享拟合值 | 同左 | 2 |
| `independent` | 单独拟合 | 单独拟合 | 4 |
| `fixed_selective` | −0.3125 | 0 | 0 |

沿用 [EXP-011](../exp011/EXPERIMENT_PLAN.md) 的 UV 流和插值函数 `w(t) = t + β t (1−t)`。只改变解码端点的插值权重，真值仍取原物理 LOD。β 为零时直接复用原始解码结果。两段端点均检查一致性。

共享和独立系数都只使用 8,192 个拟合 UV，在 65 个候选中按 `t = 0.25, 0.5, 0.75` 的平均 PSNR 选择。测试使用 EXP-010 半整数 LOD 的独立 UV 流，默认 32,768 个点。同设备类型下，程序核对原始中点与部署记录的 PSNR 差不超过 0.001 dB。换用另一设备类型会在 `run.json` 标记 `replay_checked=false`。

## 读取结果

默认目录为 `runs/exp011b_selective/256_s0/`。材质子集默认另存到以材质名组成的下级目录。正式三材质运行会得到以下五个文件。

| 文件 | 读法 |
|---|---|
| `transfer.csv` | 8 行。仅对 Ground 和 Metal 等权求平均，`worst_gain_db` 取最差值。Stone 用于选定固定 β，单独作为校准样本。 |
| `summary.csv` | 24 行。每个材质、模型、策略一行，两个区间共 14 个内点等权平均。 |
| `curve.csv` | 432 行。两段各 9 个 LOD，含端点，保留原始与调权后的 PSNR 和法线角误差。 |
| `fit.csv` | 390 行。仅含拟合集上各候选 β 的分数，便于复核选参。 |
| `run.json` | 固定系数、训练配置、硬件、输入张量指纹、UV 数量和种子。 |

先看 `transfer.csv` 的 `L3_mean_0.2`。对比 `mean_gain_db`（相对自身线性）、`vs_linear_g2_db`（相对原始 G2）和 `vs_same_g2_db`（相对同策略 G2）。再查 `summary.csv` 的两个材质是否同向，关注最差内点、LOD 1.5 和 3.5 以及 `normal_change_deg`（负值表示改善）。固定策略的 3→4 自身增益应严格为零。只有固定系数的迁移无需新材质拟合，共享与独立方案都使用各自材质的拟合集。

本轮没有原生 GPU 计时。若要提交结果，只需将上述五个文件放入 `reports/exp011b/`，保留实验计划，训练检查点、原始素材和 ASTC 缓存继续放在本地。

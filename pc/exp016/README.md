# EXP-016 · 分组仿射、低秩差分与 Tiny MLP

[本轮结果与复算](REPORT.md) · [PC 研究目录](../README.md) · [本地 Agent 执行单](AGENT_PROMPT.md) · [统一评测约定](../EVALUATION.md) · [EXP-015 报告](../exp015/REPORT.md)

**同一组 BC7 特征能否同时表达平均外观与随 UV 变化的尺度差异？** RTX 5060 正式实验已完成。联合训练后，秩 2 对共享 G2 的全尺度平均提升为 0.851 dB，组内差分误差比从 1.000 降到 0.575。当前实现仍未达到连续画质与耗时目标。详见[报告](REPORT.md)、[原始记录](data/)与[派生表图](analysis/)。

## 为什么做这一轮

[EXP-015 第 3 节](../exp015/REPORT.md#3-共享输出到底限制了多少)测得 G2 的平均端点 MSE 为 372.40 × 10⁻⁶。其中共享输出造成的理论下界为 123.01 × 10⁻⁶。即使完全消除这一项，余下的均值误差 249.40 × 10⁻⁶ 仍高于 B0 的 228.76 × 10⁻⁶。需要把两种收益分开测。

- [RTXNTC 推理代码](https://github.com/NVIDIA-RTX/RTXNTC-Library/blob/a8dca629c51708273560c08e9df771a496e49011/include/libntc/shaders/Inference.hlsli#L226-L238) 和 [AMD AF-NTC 的消融](https://gpuopen.com/learn/af-ntc-anisotropic-filtering-research/)提供了显式 LOD 输入的先例。这里的特征、滤波方式与网络都不同，保留同宽、同参数量的常量输入对照。
- [NGLOD](https://github.com/nv-tlabs/nglod/blob/05e15f30c5df17f86e7c97086dc2e65db3053698/sdf-net/lib/models/OctreeSDF.py#L75-L89) 在几何距离场上支持共享和逐 LOD 解码。我们同时给 B0 与 G2 测六套独立仿射参数，检验双链加强后差距是否仍然缩小。
- [EXP-009 的 PCA](../../ntc_lab/reports/exp009/REPORT.md#L65-L87)描述真值差分的分布。本轮用[降秩回归](https://github.com/cran/rrpack/blob/1499eb48a9286e6b1b817f335edaedb6e78b11fa/R/rrr.R#L466-L475)检验特征实际能预测多少差分。
- [EXP-008 的 A2](../../ntc_lab/src/ntc_lab/exp008_cont_joint.py#L371-L382) 在输入不同的两端同时插值特征和权重，画质退化。本轮先取得两侧原始输出，插值后统一钳位并归一化法线。仅在数学等价时合并运算。

## 架构和对照

每个 G2 组使用一条 BC7 链上的两层，按 (0,1)、(2,3)、(4,5) 配对。对同一 UV 采两次，拼成八维特征 $z$。令组号为 $g$，组内相对 LOD 为 $t$，在两个端点分别有 $t=0,1$。主候选为

$$
\hat y_g(t) = W_g z + b_g + (t-1/2)(B_g A_g z + c_g).
$$

仅差分矩阵受秩约束。A 把八维特征投到 r 维，B 映射至输出通道。跨组时分别读取两组，再插值两侧原始输出。Tiny MLP 的 LOD 输入取端点值，组内有小数 LOD 时也插值端点输出。

| 冻结组名称 | 控制变量 |
|---|---|
| B0、G2 各自的 `shared` 和 `direct6` | 一套共享仿射与六套端点独立仿射。B0 共享版本保留硬件三线性过滤 |
| G2 `lod_bias`、`six_bias` | 全局相对 LOD 偏置、逐端点偏置，二者都共享特征矩阵 |
| G2 `global_delta` | 所有组共享一个均值矩阵和一个完整差分矩阵 |
| G2 `group_mean` | 各组独立拟合均值，组内预测差恒为零 |
| G2 `rank1`、`rank2`、`rank4` | 保留各组均值，用不同秩预测差分，与 `direct6` 比较 |
| G2 `mlp8`、`mlp16`、`mlp32`，各含原版、`_const`、`_lod` | 特征、特征加常数零、特征加相对端点位置。后两者参数量相同，单隐层 LeakyReLU 斜率为 0.1 |

实际存储计入 1×1 在内的全部 BC7 块和 LOD 0–5 的 FP16 解码参数。256² 时 G2 与 B0 的纹理净字节分别为 87,408 和 109,280。9 通道下，`group_mean`、秩 1、2、4 和 `direct6` 分别需要 486、642、744、948、972 B。10 通道秩 2 需要 816 B。着色器用 FP32 计算。bpp 不含驱动分配、运行时展开的 uniform 或文件封装。第 5 级以外的解码参数与画质不在本轮范围内。

## 三个阶段

使用 EXP-015 的 Stone、Ground 和 Metal 三份 256² 材质。按材质、架构和每层浮点网格哈希核对已完成的 EXP-015 检查点。缺失或不匹配时，以 seed 0、L3、每步 8,192 个采样点重建 1,500 步，并记录来源。重建的权重可能随硬件变化。各项对照使用本轮相同输入，沿用 U8 映射和 ISPC BC7 `alpha_fast`，逐层校验 GL 回读与独立软件解码。

1. **冻结 BC7 特征（frozen）**。每材质 20 个配置。拟合用 8,192 个 UV，六个整数端点和各通道等权。仿射模型用 FP64 最小二乘拟合，中心化后舍弃 $\sigma/\sqrt{N}\leq 1/512$ 的输入方向，避免放大小 Mip 近常量通道的舍入误差。降秩时投影的是拟合出的差分。MLP 同宽对照从相同输出开始，以 seed 16、Adam、初始学习率 0.003、batch 4,096 拟合 600 步。两类模型的优化方式不同。
2. **固定浮点网格（locked）**。在原始浮点网格上仅更新解码器，使用 L3、seed 16、240 步。直接编码 BC7，再冻结块，仅回拟合解码器 100 步，seed 91。
3. **联合训练（joint）**。与 locked 从同一份浮点特征和同一个 frozen 解码器出发，前 240 步同时更新网格和解码器。后续编码与回拟合流程相同。两组均每步 4,096 个采样点，初始学习率 0.001，最大训练 LOD 为 5，差分权重 0.5，关闭 QAT。用同配置的 joint 减 locked 衡量解冻特征的效果。

后两阶段各测 9 个预先选定的配置。B0 取 `shared`、`direct6`，G2 取 `shared`、`group_mean`、`rank1`、`rank2`、`direct6`、`mlp16_const`、`mlp16_lod`。测试集不参与挑选。共 3 × (20 + 9 + 9) = 114 条模型记录。

## 如何读数据

- **画质**用独立的 4,096 个固定 UV，按每 1/8 级采 41 点。逐材质、逐 LOD 先算全通道 MSE 再转 dB，各材质等权。分别看 LOD 0、六个整数端点、35 个内点、21 个组内点、14 个跨组点和全 41 点。保留属性误差、法线角均值与 P95、着色器实测 PSNR。
- **误差分解**在后处理后进行。每对端点满足 `endpoint_mse = mean_mse + delta_error / 4`。同一材质内按 `sum(delta_error) / sum(delta_gt)` 计算 EΔ，按 `sum(step_error_mse) / sum(step_gt_mse)` 算连续变化误差 R，步长归到右端 LOD。分母为零时单列。重点检查 Ground 的 AO 均值与 Metal 的金属度差分。
- **实现一致性**对 114 个模型逐一比较 GL 和参考输出。在 LOD 1、2、3、4 额外检查中心与两侧 ±1/1024。沿用 MAE ≤ 0.005、P99 ≤ 0.025 的容差。记录两侧相对中心的 MSE。
- **GPU 计时**只测 20 个 frozen 结构。OpenGL 4.3 compute 在 2560×1440 全屏解码，材质工作集为 256²。固定 LOD 0、0.5、1.5，连续 0–5，组内与跨组各半的混合列，以及 LOD 0.5 随机 UV，共六场景。各配置预热 3 次，11 轮随机排序，每个时间戳区间含 6 次 dispatch、存储屏障和单浮点输出写回。用 `gpu_ns / batch` 作同材质、同场景、同轮配对，先算对 B0 的差，再报中位数与四分位数。此项不覆盖完整场景、各向异性过滤或大工作集，也不能直接判定瓶颈。

先比较 `group_mean − shared` 和 `rank2 − group_mean`，分开看均值、差分和跨组变化。再看相对两个 B0 的距离、`_lod` 对 `_const` 的收益以及联合训练的净变化。按 [PC 目标](../README.md) 同时检查 LOD 0 与 35 内点的 0.5 dB 目标及 1440p 额外 0.1 ms 预算。固定当前链尺寸只能节省约 20% 纹理净字节，本轮无法直接验证 30%–50% 的长期目标。

## 运行与归档

按照[执行单](AGENT_PROMPT.md)从仓库根目录调用 [run_exp016.py](run_exp016.py)。[模型与拟合](models016.py)、[采集](collect016.py)、[GL 接口](gl016.py)、[计算着色器](decoder016.comp)、[协议与校验](records016.py)、[测试](test_exp016.py) 均在本目录。

### NVIDIA 驱动兼容性与计时口径

旧版 `acc476e` 在 RTX 5060、驱动 595.71 的合成自检中，9 通道 `mlp32` 链接失败，日志含 `invalid local parameter number` 和 `program.local[0..590]`。这是该机默认 uniform 数组路径上的实测现象。不能据此推断所有 NVIDIA 驱动都有统一的 512 项限制。10 通道的 `rank4` 和 `direct6` 也分别有 516 和 540 个标量参数。

当前所有 B0 和 G2 解码器统一使用 `std140` uniform buffer。部署参数仍按 FP16 舍入、计费，运行时按原顺序展开至 FP32，四个值组成一个 vec4，仅最后不足四个值时补零。最大配置为 10 通道 `mlp32_lod` 及其常量输入对照，共 650 个标量，缓冲区占 2,608 B。每个参与同轮计时的配置有独立绑定点，权重上传和绑定在计时区间之外。参数读取方式可能影响耗时，请在同一版本内配对比较。

`check`、`smoke` 和正式采集在训练前均会编译、链接并实际运行 20 种配置 × 2 种通道数 × 2 种着色器模式。预检写入各自的已知输出，准备好所有配置后逆序调度，逐个回读，检查权重是否串用。只有 80 个程序都通过才继续。预检不计入正式画质与 GPU 计时表。

`smoke` 仅在 `pc/runs/exp016/smoke/` 写合成数据。正式运行使用 NVIDIA CUDA 和原生 OpenGL。缓存与日志位于 `pc/runs/exp016/`，已有正式数据只读校验。通过完整校验后，在 `pc/exp016/data/` 归档 `run.json`、`manifest.json`、`models.csv`、`quality.csv`、`pairs.csv`、`boundary.csv` 和 `timings.csv`。脚本不执行 Git 写操作。数据回传后单独复算和写报告。

# EXP-019B · 按组选择 Rank2 权重

[已完成 · 报告](REPORT.md) · [原始数据](data/) · [复算脚本](analyze.py) · [PC 研究目录](../README.md) · [本地 Agent 执行单](AGENT_PROMPT.md) · [EXP-019A 报告](../exp019a/REPORT.md) · [评测约定](../EVALUATION.md)

**在同一个着色器里按三组选择 Rank2 权重，能否保留上轮六端点实现的速度，同时缩小运行时缓冲区、降低交错 LOD 的代价？** 本轮只比较推理实现。复用 EXP-016 同一批联合训练检查点，所有基线同轮重测。主候选名为 `group_rank2`（Group-Specialized Rank2）。

## 1. 哪些证据支持这个实验？

[EXP-019A 固定 LOD 0 对照](../exp019a/analysis/contrasts.csv)中，保留 Rank2 数学计算、固定组号便使配对耗时降低 82.04%。[连续 LOD 的逐轮记录](../exp019a/analysis/ramp_rounds_ms.csv)显示，展开六套端点矩阵并用 switch 选择后，相对共享 B0 的中位差缩小到 +0.0715 ms。然而 [0.5 与 1.5 交错场景](../exp019a/analysis/gpu_vs_b0.csv)仍多用 0.1508 ms，10 通道展开版的 FP32 UBO 需要 2,160 B。原始 Rank2 的 UBO 只需要 1,632 B。上轮没有测量连续 LOD 下按组选择原始 Rank2 的耗时。

| 相关研究和公开实现 | 可以借鉴的证据 | 对实验设计的影响 |
|---|---|---|
| [Vaidyanathan 等，SIGGRAPH 2023](https://research.nvidia.com/labs/rtr/neural_texture_compression/)与 [RTXNTC 的 INT8 层实现](https://github.com/NVIDIA-RTX/RTXNTC-Library/blob/a8dca629c51708273560c08e9df771a496e49011/include/libntc/shaders/Inference.hlsli#L132-L162) | RTXNTC 在神经材质解码中展开内层点积，外层明确保留循环，兼顾执行速度与着色器大小。其权重来自 ByteAddressBuffer。 | 单独测试三路和六路选择。展开更多代码未必更快。该 SDK 没有测这里的 BC7 Rank2。 |
| [NVIDIA GPU Gems 2，第 34 章](https://developer.nvidia.com/gpugems/gpugems2/part-iv-general-purpose-computation-gpus-primer/chapter-34-gpu-flow-control-idioms)与[着色器优化指南](https://developer.nvidia.com/blog/advanced-api-performance-shaders/) | 分支的空间一致性、同一 warp 的常量读取地址都会影响执行效率。前者是较早的 GPU 研究，后者讨论现代 API 中的 CBV。 | 保持两档 LOD 各占一半，改变空间排列。先比较同一对特征层，再比较会跨组的组合。 |
| [Khronos 特化常量示例](https://docs.vulkan.org/samples/latest/samples/performance/specialization_constants/README.html)与 [GLSL 选择语句](https://docs.vulkan.org/glsl/latest/chapters/statements.html) | 编译时已知的量可让驱动化简代码。Vulkan 示例在管线创建前指定灯光数。GLSL 仅规定 switch 的语义。 | 各分支传入字面量组号，像素仍在运行时选择分支。权重随材质加载，既不写入着色器，也不使用 Vulkan 特化常量。 |
| [CUDA 最佳实践 §10.2.6、§12.1.2、§13.2](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)与 [Nsight Shader Profiler](https://docs.nvidia.com/nsight-graphics/UserGuide/shader-profiler.html) | 编译器可能合并、展开分支或采用谓词执行。索引常量加载可能涉及多种等待。 | 三路和六路指源代码中的选择方式。仅凭 OpenGL 时间戳无法确认最终指令、分歧次数、带宽或缓存瓶颈。 |

## 2. 计算如何保持等价？

一组的两个整数端点共用八维特征 $z$。取组号 $g$ 与连续位置 $s$，沿用原始解码

$$
D_g(z,s) = W_g z + b_g + s\left(B_g(A_g z)+c_g\right).
$$

$A_g z$ 有两维。LOD 0 和 1 同属组 0，分别用 $s=-0.5$ 和 $+0.5$。组内如 LOD 0.25，只计算一次 $D_0(z,-0.25)$。跨组如 LOD 1.5，分别在组 0 取 $+0.5$、组 1 取 $-0.5$，对两个原始输出等权插值。最后才钳位并归一化法线。LOD 5 只算最后一个端点。

[生成器](gpu019b.py)复用 [EXP-016 采样及后处理](../exp016/decoder016.comp)和 [EXP-019A UBO 代码](../exp019a/gpu019a.py)。原解码函数用整数层号除以二选择组。三路分支分别传入常量层号 0、2、4，仍从真实 LOD 单独传入 $s$。如果用常量层号重新计算 $s$，会丢失奇数端点和组内变化。新路径与原始 Rank2 共用纹理、参数对象、同模式同通道数的同一个 UBO 和绑定点。没有新增可训练参数。

| 版本 | 选择方式 | 组内小数 LOD 解码次数 | 用途 |
|---|---|---:|---|
| **group_rank2** | 按组三路 switch，保留秩 2 | 1 | 唯一主候选 |
| level_rank2 | 按整数端点六路 switch，保留秩 2 | 1 | 与主候选只改变选择粒度。编译器可能合并等价分支 |
| group_twice | 按组三路 switch，强制解码两个端点 | 2 | 与主候选比较组内折算一次的净收益。共用特征，不重复取样 |
| rank2 | 原始动态组索引 | 1 | 同权重原始实现 |
| switch_vec4 | 上轮 FP32 预合并六端点，按端点 switch | 2 | 当前部署速度对照 |
| B0_shared | 双链共享仿射，硬件三线性 | 1 | 项目耗时预算的分母 |
| G2_shared | 单链共享仿射 | 1 | 单链采样对照 |
| G2_direct6 | 独立训练的六端点，动态寻址 | 2 | 保留独立 BC7 块，只作结构对照 |

前五行源于同一份 Rank2。它们在整数端点各解码一次，跨组小数 LOD 都需要两套特征和两次解码。比较 `group_rank2` 与 `switch_vec4` 同时涉及矩阵形态、读取和运算变化。单因素解释只看另外两个新增对照和原始 Rank2。

## 3. 预先约定如何判断结果

1. **先验画质。** 对每材质 4,096 个固定测试 UV，检查 0–5 间隔 1/8 的 41 个 LOD。相对同权重 Rank2，原始参考、后处理参考和 GL 输出的最大绝对误差分别不得超过 0.0005。逐 LOD GL 对参考的 MAE ≤ 0.005，P99 ≤ 0.025。四个原始来源的 PSNR 与 EXP-016 逐点偏差 ≤ 0.01 dB。检查点、BC7、UV、部署参数和 EXP-019A 的 UBO 指纹均核验。
2. **另查边界。** 用上述 UV 的前 512 个，在 1–4 每个整数两侧各偏移 1/1024、0 与 5 向内偏移 1/1024，加每个区间内的 5/16，共 15 点。逐通道比较候选与原始 Rank2 的 GL 输出，最大绝对误差上限 0.0005。这组数据单列，不混入 41 点画质。每个计时场景还做 64×32 完整模式与核验模式回读，检查加权输出差和相对来源差均 ≤ 0.005。
3. **主比较。** 在连续 `ramp` 中，比较 `group_rank2` 对 `switch_vec4` 及对 `B0_shared` 的单次毫秒差。沿用项目的 +0.10 ms 预算。另列 9 / 10 通道的 UBO 是否均小于 2 KiB。预期原始布局为 1,488 / 1,632 B，展开版 1,952 / 2,160 B。源参数仍为 744 / 816 B，不会因改写着色器而降低磁盘 bpp。
4. **压力场景。** `mixed_50` 为优先复核项。若主候选相对 B0 的连续和交错中位差都低于 +0.10 ms，且相对六端点版在两种场景均未变慢，优先考虑按组实现。若只在交错时改善但连续时变慢，分别报告时间差与字节节省，不宣布普遍胜出。若连续超预算且交错没有改善，保留上轮实现。结论同时列三材质、三批各自方向及超预算轮次，方向不一致时注明。
5. **机制对照。** 固定 0、0.5、1.5、2.5 分离整数、组内和跨组。比较 `group_rank2` 与 `group_twice` 在 0.5、2.5 的差，固定 1.5 作为两者都要解码两次的对照。0 / 1 分块与交错使用同一对特征层，比较按组和按端点的变化。0.5 / 1.5 分块与交错还改变跨组路径和纹理局部性。随机 UV 固定 LOD 0.5。完整十场景沿用[上轮定义](../exp019a/plan019a.py)。

## 4. 计时、归档和复核

[本地执行单](AGENT_PROMPT.md)包含 Windows 环境、检查点路径、独立预检、Smoke、后台任务、暂停与续跑、校验和上传。上轮测试机为 RTX 5060，驱动 595.71。正式运行使用 NVIDIA OpenGL 4.3 原生 BC7 和 CUDA 参考，同一台机器上只需启动一次。三份 256² 材质，输出分辨率 2560×1440，8×8 工作组。每项预热 3 次，单个 GL 时间戳区间含 6 次调度及其单浮点写回和存储屏障。计时不含上传、绑定和预合并。

- [执行顺序](plan019b.py)按材质分三批。每批覆盖十个场景，打乱场景顺序，把各对分块和交错场景相邻放置，批次间轮换前后顺序。每场景按 [Williams 顺序](../exp019a/plan019a.py)测 16 轮，八种版本在每个位置以及每个有向相邻组合各出现两次。三批是一次调用内的重复测量，不是独立设备样本。
- 每条计时用 `gpu_ns / batch / 1e6` 换算单次 ms。按材质、`suite`（批次）、场景和轮次配对，先计算差值与相对百分比，再报中位数、四分位数、P95 和胜出轮数。保留尖峰。分块和交错跨场景比较分别取各自中位数，每材质每批单列。中断后复用已完整校验的材质，当前材质整体重测。各材质的 `invocation` 存在 run.json，禁止跨调用、跨实验配对。
- 本轮回答桌面全屏解码的实现成本，不测屏幕实际 LOD 分布、多材质切换、各向异性过滤或真实游戏帧率。详见[报告与复算说明](REPORT.md)和[派生表图](analysis/)。

| 文件 | 正式数据行与内容 |
|---|---|
| run.json、manifest.json | 设备、版本、源码与输入指纹、运行标识、协议、行数和文件哈希 |
| models.csv | 24 行，3 材质 × 8 版本，原始载荷及运行时 UBO 指纹和大小 |
| quality.csv | 984 行，每模型 41 点，参考和 GL 的画质、同权重输出差 |
| bounds.csv | 180 行，3 材质 × 4 个同源对照 × 15 个额外 LOD |
| dispatch.csv | 240 行，3 材质 × 10 场景 × 8 版本的完整着色器回读校验 |
| timings.csv | 11,520 行，3 材质 × 3 批 × 10 场景 × 16 轮 × 8 版本 |

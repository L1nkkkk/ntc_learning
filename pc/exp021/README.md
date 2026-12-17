# EXP-021 · LFNTC 在可玩场景与开源游戏中的验证方案

[PC 研究目录](../README.md) · [本地 Agent 部署单](AGENT_PROMPT.md) · [上一轮实测](../exp020a/REPORT.md) · [评测约定](../EVALUATION.md)

**021A 已完成本地原版环境检查。** Godot 的 [021B1–B4 脚本](../exp021b/README.md)和[合并执行单](../exp021b/AGENT_PROMPT.md)已单列。下文保留原始研究方案，当前脚本的九通道布局、原尺寸迁移、远端回退及静态场景边界以 021B 说明为准。[Godot 静态关卡报告](../exp021b/REPORT.md)已完成，其他游戏尚未测量神经材质。

## 选哪几款

| 顺序 | 项目与固定场景 | 为什么选它 | 第一轮要获得的证据 |
|---|---|---|---|
| 1 | [Godot TPS Demo](https://github.com/godotengine/tps-demo/tree/a82f15448e9b015440d3bbdf5e10801b260c4e9f)，单人关卡 | 可玩的官方引擎示例。地板、沥青、立柱和集装箱都有独立材质，便于在同一网格上切换解码器 | 原关卡可加载，核实贴图、通道和标量。优先在这里验证 B0 / G2 画质 |
| 2 | [SuperTuxKart 1.5](https://github.com/supertuxkart/stk-code/releases/tag/1.5)，Black Forest | 完整赛车游戏。内置回放、高速横移、远处路面、掠射角与遮挡，适合检验 020A 的动态结果 | 确认原版 OpenGL 高级管线能完成同一回放并生成性能记录。优先接入的完整游戏 |
| 3 | [Warzone 2100 4.7.0](https://github.com/Warzone2100/warzone2100/releases/tag/4.7.0)，HighGround | 完整即时战略游戏。俯视缩放与多层地形混合可检验多材质覆盖、数组存储和远景误差 | 核实地图、回放、地形质量与后端，评估独立地形适配的成本 |

先固定官方发布版本和源代码。下载链接、校验值、Windows 启动方式、许可和失败处理见[部署单](AGENT_PROMPT.md)。三款都可离线测试，不需要商业游戏账号。实验只使用原版离线功能和独立的公开源码工作副本。

## 这轮要验证什么

[020A](../exp020a/REPORT.md) 的 RTX 5060 数据只覆盖三份 256² 材质与 192×112 的受控画质窗口。重训 G2 256 相对 B0 256 少 20.01% 纹理字节，近景与连续内点分别低 0.041 和 0.865 dB。G2 224 对 B0 197 的近景高 0.830 dB，平均视频评分却低约 0.13 JOD。拉远至 LOD 2～2.5 后，四档相近纹理预算对照的渲染优势都消失。以下三件事决定它能否用于游戏。

1. 目标材质在真实视角下覆盖多少像素，主要使用哪些 LOD，画质差异集中在接缝、细小纹理、掠射面还是高光？
2. 在相同覆盖和过滤下，单链与缩小双链相比，能否保留更好的近景、运动画质和稳定性？
3. 替换后能释放多少资源，材质着色、整个场景的 GPU 时间及帧时间尾部增加多少？

[NVIDIA RTXNTC Renderer](https://github.com/NVIDIA-RTX/RTXNTC/blob/8311b54b4ae6ff54e488799f18ffd12b40e7742d/docs/Renderer.md) 区分原贴图、加载时转码和采样时推理。本轮要求在实际材质采样时解码。提前还原普通贴图仅可作为正确性检查。[AMD AF-NTC](https://gpuopen.com/learn/af-ntc-anisotropic-filtering-research/) 在测试平面上发现同容量缩小 BC7 并保留各向异性过滤很有竞争力，因此保留缩小双链及游戏原生过滤对照。[ColorVideoVDP](https://www.cl.cam.ac.uk/research/rainbow/projects/colorvideovdp/) 同时衡量空间和时间感知，需要完整对齐的视频，另做遮名 A/B 观察。

## 021A · 本地部署和可复现性检查

**本次给本地 Agent 的任务到这里为止。** 只准备原版、运行短检查并保存本地证据。每项独立记录版本、实际 GPU 和后端、可达场景、关键文件、原版运行记录和阻塞原因。菜单启动、关卡加载、可重复回放、LFNTC 实际接入四种状态分开。先完成可运行的项目，任何一项失败不影响其余两项。

## 021B · 先在 Godot 建立可对比的材质路径

以下为后续开发规范，部署阶段无需编写代码。

### 固定材质与接入检查

固定版本的 [structure.glb.import](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/structure.glb.import) 和 [props.glb.import](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/props.glb.import) 将模型映射到外部 `.tres`。首批选择下表六份，不依据测得的好坏换样。备用两份仅在原资源缺失、材质不兼容或确无可见几何时按顺序递补，保留原因。

| 原项目材质 | 用途 | 接入时保留 |
|---|---|---|
| [set_asphalt](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/set_asphalt.tres) | 不规则颗粒、地面斜视 | 法线强度 1.5 |
| [tile_simple_floor](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/tile_simple_floor.tres) | 重复地面、纵深拉远 | 法线强度 2.0 |
| [tile_anti_slip_metal](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/tile_anti_slip_metal.tres) | 密集纹路、反射 | 金属度系数 1.0、粗糙度系数 0.75，底色文件为 `tile_anti_slip_albedo.png` |
| [tile_rivet_panels](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/tile_rivet_panels.tres) | 铆钉与拼接边缘 | 法线与 ORM |
| [column](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/column.tres) | 近景立面、遮挡揭露 | 原 UV 和切线方向 |
| [container2](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/container2.tres) | 物件、多表面高光 | 金属度系数 0.5 |
| 备用 [tile_scifi_floor_panel](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/tile_scifi_floor_panel.tres)、[tile_tech_panels](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/level/geometry/models/tile_tech_panels.tres) | 平面与面板 | 同样逐项读资源 |

- 从原材质引用读取底色、切线空间法线和 ORM。底色按 sRGB，ORM 和法线按线性数据，R/G/B 分别为遮蔽、粗糙度、金属度。以导入设置和实际 shader 为准，避免重复转换。材质标量、法线强度、UV、寻址和切线手性在所有对照一致。排除透明、裁剪、发光、特殊混合和无完整贴图的面。统计排除的像素与字节。
- 原模型的 9/10 通道布局含高度，这六份材质没有独立高度贴图。首次适配可沿用 10 通道布局，固定最后的高度占位，屏蔽其训练损失、属性评分和着色，不计虚构的源图字节，仍计实际参数。与 020A 的全属性 PSNR 分开报告。每个材质独立训练。旧权重只用于端口一致性验证。
- 复用 [BC7 层与 FP16 参数拆包](../exp020a/inputs020.py)、[解码器](../exp016/decoder016.comp)、[按组选择](../exp019b/gpu019b.py) 和 [020 渲染参考](../exp020/render020.py)。移植到 Godot 空间材质的片元路径。原计算着色器不能直接替换 Godot 的标准材质。先用原图直采自定义 shader 与原材质对照，再启用解码。
- 先查询 [RenderingDevice](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/doc/classes/RenderingDevice.xml) 的 `DATA_FORMAT_BC7_UNORM_BLOCK` 采样能力。候选上传路径为 [Image.create_from_data](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/doc/classes/Image.xml) 的 `FORMAT_BPTC_RGBA` 与 [ImageTexture](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/doc/classes/ImageTexture.xml)。逐层核对字节、尺寸与实际绑定格式，保留学习到的全部 Mip，禁止 sRGB 解码、重新压缩或自动生成 Mip。对 197 等非整块边长单独验证，失败就标记该档不支持。
- 特征还原沿用 `(sample − 0.5) × 255 / 256`。采用源纹理尺寸和未回绕 UV 的屏幕导数确定逻辑 LOD。B0 的两条链分别取 L 与 max(0,L−1)，G2 从同一链读取偶、奇物理层，复用三组 Rank2 权重。按原顺序插值、钳位、归一化。单链仍需要多次采样。
- 对 4,096 个固定 UV × 41 个尺度与独立参考逐点比较，含跨组边界和回绕处。沿用 [原有校验](../exp020a/records020.py) 的 GL 参考误差要求，另查材质输出及着色差异。以抓帧或绑定清单证明 draw 实际只读预期纹理与参数。格式回退、权重错序、残留原贴图参与着色、静态对照不一致时先排错，暂停对应性能结论。

### 比较矩阵

| 方案 | 用法 |
|---|---|
| 原游戏原生材质 | 记录实际导入格式、过滤和性能，回答工程价值 |
| 同源未压缩直采 | 固定相同下采样、UV、着色器和过滤，作为受控画质参考。另保留原分辨率截图观察下采样损失 |
| B0 256 / G2 256 | 同主网格，分离去掉第二条链的收益 |
| B0 226 / G2 256 | 约 20% 节省档的相近纹理预算对照 |
| B0 256 / G2 224 | 相对全尺寸双链的节省与代价 |
| B0 197 / G2 224 | 接近同纹理字节，比较把预算用于空间分辨率的价值 |

首轮将相同源材质规范化为 256²，在所有受控分支固定同一输入。六份材质各训练五种编码，共 30 个模型，比较时复用同一模型。沿用 [020A 训练与选块预算](../exp020a/README.md)，同种子、1,500 步联合训练、128 步量化感知训练、一次选块和 128 步回拟合。非方图单列处理，避免拉伸后冒充原生画质。验证通过再扩大到 1K 或原尺寸并按实际 BC7 块重新匹配预算。现有模型只覆盖逻辑 LOD 0～5，记录超界像素比例，统一钳制的结果单列。扩大分辨率需先扩展远端尺度或设计并计费尾部回退。

以固定镜头导出每帧相机、投影、光照、可见实例、材质 ID 与实际 LOD 分布。冻结随机出生点、活动物体、动画、曝光和时间。正式比较复用同一轨迹，保留近景横移、拉远跨 LOD 1 和 2、地面掠射、金属高光四段。先在原版选好镜头并保存轨迹哈希。若片段缺少目标材质，先修正视角再冻结，不能事后按结果选择。全屏和参考确定的目标遮罩分别统计，报告屏幕覆盖率。

## 021C · 在正式游戏中逐级验证

**SuperTuxKart**　[1.5 的 Profiler](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/src/utils/profiler.cpp#L662-L718) 固定播放 `benchmark_black_forest.replay`。先查实际路面 draw 使用的 shader。[高级光照的法线材质](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/data/shaders/sp_normal_map.frag) 读第 0、2、3 层，颜色还可能参与换色。按真实通道语义接入并保留蒙版。优先选择可见的不透明多贴图材质，排除草木透明面和车身换色。若路面走混合 shader，另行标记，不能用其他 draw 代表路面。需同时改 [纹理上传](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/src/graphics/sp/sp_texture.cpp) 与着色路径，避免默认压缩缓存再次编码。按回放时刻和相机矩阵校验帧对齐。

**Warzone 2100**　[HighGround](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/data/mp/tests/highground.json) 生成的对局回放可固定模拟输入，仍需记录并重放相机平移、俯视和缩放。[高质量地形](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/data/base/shaders/terrain_combined_high.frag#L31-L47) 对地表与贴花分别读取颜色、法线、镜面和高度数组。保留镜面语义，不能直接套用金属度通道。先限定地表层，保持贴花、光照、混合权重和水面一致。按[实际数组分配](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/src/terrain.cpp)计费，部分替换后原数组若仍完整驻留，不能计为已回收。先确认对应后端和地形档实际生效。

## 统一测量与判断

- **画质**　固定 2560×1440、100% 内部渲染比例、SDR、同曝光。主测关闭动态分辨率、升频、插帧、TAA、运动模糊与 UI。先同一各向同性策略，再单列相同手动最多四点 AF。原生硬件 AF 与引擎 TAA 分开记录。每段 60 帧预热历史，随后固定模拟步长采 120 帧、30 fps。颜色转换一致后报告渲染 PSNR、预设一致的整段 JOD、法线角误差及遮名盲看结果。运动补偿残差需可靠运动矢量与遮挡掩码，缺失时标为不可用。逐帧配对前检查投影、轨迹、遮罩和重复帧。
- **速度**　独立跑无读回、无抓帧、无录屏的计时轮，关闭 VSync 和限帧并核实。每轮先稳定 120 帧，再重放相同 300 帧，做 12 轮正逆顺序平衡的配对。每个镜头先求轮内统计，再汇总配对差值的中位数和四分位数。分列帧时间 P50/P95/P99、场景 GPU、材质 pass 和 CPU。Godot 可用 [RenderingServer 的视口计时](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/doc/classes/RenderingServer.xml#L4105-L4113)，单视口不代表全部 GPU 工作。缺少可靠 pass 时间戳时留空。原游戏的 FPS 报告仅作为独立基线。
- **空间**　分别列出原始导入纹理、BC7 各 Mip 净字节、FP16 参数与元数据、实际运行时参数、分配量、可测驻留量。每方案独立冷启动，只加载当前分支。检查原图引用、缓存、复制、共享资源和完整数组。稳定后同一相机采样。分别给出目标材质、全部纹理以及整进程的变化。按纹理占比估算时，若可释放的目标资源只占全部纹理的 25%，局部省 20% 对应全局约 5%，尚未扣参数和对齐。无法观测驻留时注明缺失。
- **结论**　逐项目、逐镜头、逐材质报告。沿用原属性损失各小于 0.5 dB 与解码额外时间小于 0.10 ms 的独立目标。游戏整帧时间、尾部、驻留及人眼偏好单列，不把解码预算直接套到整帧。先做原版对原版的重复性检查，测量波动足以覆盖方案差异时标注不确定。任何受控比较缺少同一材质、同一视角、同一过滤或实际替换证据时，仅报告部署与诊断情况。

# 本地 Agent 部署单 · EXP-021A

在运行过 EXP-020A 的 Windows x64 桌面电脑上，准备两款开源游戏和一个可玩引擎项目。阅读 [EXP-021 方案](README.md)，**只做 021A 原版部署和短检查**。逐项尝试并回报结果。这里没有 LFNTC 游戏插件或训练入口。不要修改游戏或研究仓库的源码，不训练，不跑 021B/C，不写实验结论，不提交或上传任何文件。

## 1. 范围和目录

- 从 `L1nkkkk/ntc_learning` 的 `pc` 分支读取本文件。先看 `git status --short --branch` 和 `git remote get-url origin`。可用 `git fetch origin refs/heads/pc:refs/remotes/origin/pc` 后直接 `git show origin/pc:pc/exp021/README.md`，无需切换、重置或清理用户工作区。
- 使用普通用户权限，建议单独的短路径，如 `$env:LOCALAPPDATA\LFNTC\exp021a`。下设 `downloads`、`tools`、`projects`、`profiles` 和 `evidence`。不写入研究仓库或已有游戏安装，不覆盖旧记录。已有相同版本且校验通过则复用。只设子进程所需的环境变量，退出后恢复。不要安装驱动、全局依赖或启动联机服务。
- 先检查 x64、可用磁盘、活动桌面、GPU 和驱动。三个 Windows ZIP 共约 1.40 GB，另有 TPS 工程，固定提交的文件内容合计约 492 MB。建议留 10 GB 以上给解压、导入和缓存。用现有 Git 与系统解压工具即可。下载校验可并行，运行检查一次只开一个图形程序。长时间下载或首次导入时记录进度和最近日志，不因短暂无输出重启。
- 仅取下表原版发行包与固定工程版本。解压前以 `Get-FileHash -Algorithm SHA256 -LiteralPath <文件>` 核验。大小单位为字节。校验不符时停止使用该包，从同一官方地址重试并记录。不要静默升级、换第三方镜像或关闭安全检查。

| 发行包 | 大小 | GitHub 发布项 SHA-256 |
|---|---:|---|
| [Godot 4.7.2 标准版 Win64](https://github.com/godotengine/godot-builds/releases/download/4.7.2-stable/Godot_v4.7.2-stable_win64.exe.zip) | 86,013,866 | `731980f9608d61333e5baf54a2ef17210acc7a538446c0cb9969f002aca1e953` |
| [SuperTuxKart 1.5 Windows 便携包](https://github.com/supertuxkart/stk-code/releases/download/1.5/SuperTuxKart-1.5-win.zip) | 922,430,727 | `9df7e2d67e8562127a3bb633030f1bd4ee77fa9e7f0ae110897473025af8acdc` |
| [Warzone 2100 4.7.0 Windows x64 便携包](https://github.com/Warzone2100/warzone2100/releases/download/4.7.0/warzone2100_win_x64_archive.zip) | 392,936,210 | `2deed0a8cfe30a188681f1fea11d75fdcdef30075254b1cd90799868ce1c6104` |

以下是各程序的启动参数示例。由你在独立目录中找到实际 exe，补全路径、工作目录和日志路径。依次运行，保存各进程退出码。若无可用图形桌面，先完成下载、版本和静态资源检查，图形状态填 `blocked`。不要用无界面计时或软件渲染代替。

## 2. Godot TPS Demo · 首要部署项

1. 在 `projects` 下单独获取 [官方工程](https://github.com/godotengine/tps-demo/tree/a82f15448e9b015440d3bbdf5e10801b260c4e9f)。固定提交 `a82f15448e9b015440d3bbdf5e10801b260c4e9f`。新空目录可先 `git init`，添加上游 `https://github.com/godotengine/tps-demo.git`，然后 `git fetch --depth=1 origin a82f15448e9b015440d3bbdf5e10801b260c4e9f` 和 `git checkout --detach FETCH_HEAD`，核实 `git rev-parse HEAD` 与完整 SHA 相同。已有目录只检查，版本不符另建目录。上游[说明](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/README.md)明确当前版本无需 LFS，[项目设置](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/project.godot)禁用了 Blender 导入。
2. 将编辑器放在 `tools` 下，与项目目录分开。可在这份编辑器旁放空的 `_sc_` 文件隔离[编辑器设置](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/editor/file_system/editor_paths.cpp#L134-L146)。若已有同名项目的用户配置，使用独立测试用户环境或备份隔离，不覆盖个人设置。`--version` 应为 4.7.2 stable。用带控制台的可执行程序进行下列两次启动，第一项结束后核对导入错误再进入第二项。

```text
--path "<工程根>" --rendering-method forward_plus --rendering-driver vulkan --import --verbose --log-file "<独立导入日志>"
--path "<工程根>" --rendering-method forward_plus --rendering-driver vulkan --audio-driver Dummy --verbose --log-file "<独立运行日志>"
```

3. 确认渲染日志显示物理显卡、Vulkan 和 Forward+。项目默认 Windows 驱动为 D3D12，本方案明确选择 Vulkan。若 Vulkan 失败，允许另存一份默认驱动启动日志，单独标为备用路径。不要混用两次结果。`--import` 的参考见 [Godot 参数定义](https://github.com/godotengine/godot/blob/ed1daf0bf001b61586d9930840f2f1394092c079/main/main.cpp#L684-L701)。
4. 进入主菜单后选 **Play**，确认 `res://level/level.tscn` 中能看到场景并可移动视角，观察地面、立柱和金属面板后正常退出。仅启动到菜单不可算通过。不要选择 Host 或 Join，也不要用 `--headless` 启动游戏，[菜单脚本](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/menu/menu.gd#L118-L172) 会在无界面模式走主机分支。出生点可能随机，原版检查不要求完全相同的相机。
5. 只读清点 `level/geometry/models/` 下方案列出的六份 `.tres` 和两份备选。按 `ExtResource` 对应到原图，记录相对路径、PNG 宽高、通道、SHA-256、法线与材质系数、过滤模式和导入设置。查 `structure.glb.import` 或 `props.glb.import` 的实际引用。无法确认出现在画面里的材质标记为“仅静态引用”。[设置脚本](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/menu/settings.gd#L66-L80) 会重应用显示模式、VSync 和缩放，记实际值。
6. 只读确认研究工作区 `pc/runs/exp020a/full/45e43a544369e753/` 下是否仍有本地 `fit_pick.bc7`、`fit_pick.fp16`。若有，按材质与配置列数量，供后续检查解码一致性。若缺失只标记，原版部署仍可完成。不要把旧材质的权重直接套到游戏素材。

## 3. SuperTuxKart · 固定 Black Forest 回放

- 对应源码 [1.5](https://github.com/supertuxkart/stk-code/tree/1fb491f507216c5d181ccd85f29ff08eca003827)。在解压后的目录查找 `stk-code\build-x86_64\bin\supertuxkart.exe`，工作目录设成 exe 所在的 `bin`，保留其相对资源目录。[run_game.bat](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/tools/run_game.bat) 不转发参数，直接启动 x64 程序。
- 在启动它的进程内将 `SUPERTUXKART_SAVEDIR` 设为新建的绝对路径 `profiles\stk15`，先查 [配置目录逻辑](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/src/io/file_manager.cpp#L974-L981)。依次检查 `--version` 和 `--help`。运行一次原版内置回放。

```text
--render-driver=opengl --enable-dynamic-lights --windowed --screensize=1280x720 --no-sound --benchmark
```

- [驱动选择实现](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/src/graphics/irr_driver.cpp#L513-L554) 检查 `opengl`，须核对日志中实际驱动和高级光照是否启用。不要沿用其他版本的 `--benchmark-file`。[该版本基准](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/src/utils/profiler.cpp#L662-L718) 使用 `benchmark_black_forest.replay`。离线运行，跳过注册和联网选项。
- 通过条件为可见赛道、回放完成，以及本次新生成的 `*.perf-report-*.csv` 中有效帧数和总时间均为正。检查独立配置目录下的 `config-0.10` 和日志。如果进入结果页仍未落盘，使用游戏自带的保存结果按钮。只有日志、报错退出或跑到了别的赛道都要说明。当前数字只作原版运行证据。

## 4. Warzone 2100 · HighGround 地形

- 对应源码 [4.7.0](https://github.com/Warzone2100/warzone2100/tree/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392)。在包内找 `warzone2100.exe`，以其所在目录启动，保留完整数据目录。先新建 `profiles\wz470`，以下 `--configdir` 使用该绝对路径。先检查 `--version` 和 `--help`，再尝试可见窗口的离线测试局。参数名见 [clparse.cpp](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/src/clparse.cpp#L388-L437)。

```text
--configdir="<独立配置目录>" --gfxbackend=opengl --window --resolution=1280x720 --nosound --skirmish=highground.json --autogame
```

- 上游[读取逻辑](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/src/multiint.cpp#L5195-L5206) 自动补 `tests/`。确认 [highground.json](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/data/mp/tests/highground.json) 生效并进入 `Sk-HighGround`。观察至少 30 秒的可见地形和镜头缩放，然后正常退出该测试局。若发行包缺少测试配置，可通过内置本地遭遇战菜单选同地图，标记为手动回退。不要开启在线大厅。
- 记录地形档和纹理质量。若选择了高质量地形，也请区分“设置显示 High”与“抓帧已确认高质量 shader”。本阶段不用额外安装抓帧工具。
- 查 `replay/skirmish/` 中这次新生成的 `.wzrp`。若有，记录哈希，沿用同一配置目录和渲染选项，用 `--loadreplay="skirmish/<文件名>.wzrp"` 替换 `--skirmish` 和 `--autogame`，验证能读回同一地图。参数是相对回放目录的路径，见[解析逻辑](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/src/clparse.cpp#L938-L968)。如果短局没有形成有效回放，单列“场景可达，回放未验证”。不要反复长跑或拿其他回放充数。

## 5. 本地交付与回复

在 `evidence/<本轮时间>/` 留存版本与校验值、日志、材质清单、原版性能文件、可用回放和每项一张能判断场景的截图。避免截到桌面个人信息。保留上游版权与许可，[TPS Demo 素材 CC BY 3.0、代码 MIT](https://github.com/godotengine/tps-demo/blob/a82f15448e9b015440d3bbdf5e10801b260c4e9f/LICENSE.md)，[STK 代码 GPL、素材分项授权](https://github.com/supertuxkart/stk-code/blob/1fb491f507216c5d181ccd85f29ff08eca003827/COPYING)，[Warzone 2100 项目许可](https://github.com/Warzone2100/warzone2100/blob/7d3d8e51a61ceee89e6bf672a41337e1a9cd7392/README.md#licensing)。仅在本机保留第三方文件与画面。

回给用户一张中文状态表，每项填 `通过 / 部分通过 / 阻塞`，列出实际版本、GPU、后端、场景、回放或材质证据、证据目录。补充六份材质的原始尺寸、旧模型是否仍在、各失败项最短错误摘要。检查研究仓库没有新增改动。明确写出“本轮只验证原版部署，LFNTC 尚未接入”。停止在此阶段。

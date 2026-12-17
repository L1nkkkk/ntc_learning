# 给本地 Agent 的执行单 · EXP-021B1–B4

> **当前仓库已验收 B1～B3。** 恢复 B4 时请直接改用 [replay/AGENT_PROMPT.md](replay/AGENT_PROMPT.md)，不要执行下方旧版 launch、start 或重新训练。以下保留原始执行约定。

在 L1nkkkk/ntc_learning 的 `pc` 分支上一次完成 Godot TPS Demo 的 B1、B2、B3、B4。默认执行到 B4。只在用户明确指定某段时把终点改成该段。你负责环境、执行、监控、复核和推送已验收的原始数据。研究结论和报告由我后续处理。无需逐段请示，也不要动 021A 的原工程、其他游戏、源码、训练预算或用户工作。不要自行降档或删缓存。

## 开始前

使用 EXP-021A 所在 Windows x64 交互桌面、同一用户和 RTX 5060 Ti，保持屏幕会话和供电，关闭其他 GPU 重负载。不要在无图形会话的服务、远程软件 GPU、开启录制或驱动强制限帧时计时。B4 有多个独立窗口按顺序启动退出。至少留 15 GiB 空间。只用原来已导入的 Godot 4.7.2 Vulkan 项目。此轮无需 EXP-018 或 EXP-020A 模型。

在现有研究仓库根目录执行。上次检出路径在 `$HOME\Dev\ntcLab`。先看 git 状态和 `pc/runs/exp021b/job/current.json`。若已有任务在运行，先看 status 并持续监督，保持代码和环境不变。没有活动任务才同步。每条外部命令都检查退出码，遇到冲突保护现场，禁止 reset、强推、覆盖本地结果或重复启动。

```powershell
git remote get-url origin
git status --short --branch
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git switch pc
if ($LASTEXITCODE) { throw "inspect branch" }
git merge --ff-only origin/pc
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "inspect local changes" }
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "pc/exp021b/run_exp021b.py"
$base = Join-Path $env:LOCALAPPDATA "LFNTC/exp021a"
$end = "b4"
git -C "$base/projects/tps-demo" rev-parse HEAD
Get-ChildItem "$base/tools" -Recurse -Filter "Godot_v4.7.2-stable_win64_console.exe"
nvidia-smi
```

如果没有本地 pc 分支可从 origin/pc 创建跟踪分支。TPS HEAD 应为 `a82f15448e9b015440d3bbdf5e10801b260c4e9f`。如果 021A 的目录不同，向 launch 和 start 显式传 `--base` 或 `--project`、`--godot` 的绝对路径。不要复制原图进 Git。若所有目标阶段都已在远端，直接运行 verify，核验通过就返回远端提交。

复用现有 Python 3.12、torch 2.9.1+cu128 和验证依赖。虚拟环境缺失时在 `ntc_lab` 目录执行 `uv sync --frozen --extra validation --extra bcn` 后返回根目录。仅在缺少相应依赖时执行下列补装行。不要用 CPU 版 torch 覆盖 CUDA。所有命令在同一仓库根目录执行。

```powershell
uv pip install --python $py -r ntc_lab/requirements-exp012.txt pytest
uv pip install --python $py --no-deps --index-url https://download.pytorch.org/whl/cu128 "torchvision==0.24.1+cu128"
uv pip install --python $py "imageio>=2.19.5" "einops>=0.8.1" "ffmpeg-python==0.2.0" "huggingface-hub>=0.33.4,<1"
uv pip install --python $py --no-deps "cvvdp==0.5.7"
& $py -c "import torch,torchvision,pycvvdp,moderngl,OpenGL,ispc_texcomp,texture2ddecoder,pytest; print(torch.__version__,torch.cuda.get_device_name())"
```

## 一次启动四段

```powershell
& $py -u $run status
& $py -u $run launch --through $end --base $base
if ($LASTEXITCODE) { throw "preflight or start failed" }
& $py -u $run status
```

launch 顺序运行单测、设备和六材质检查、隔离的缩小版 smoke，再启动唯一后台正式队列。它返回成功时，正式实验可能刚启动。持续用 status 查看状态，通常每 1～2 分钟一次。观察日志时间、模型编号、当前 Godot 子进程与 GPU 使用，WAIT 是等待提示。不要仅因静默中断，避免启动第二份。用户要求暂停时用 `& $py -u $run pause`，等安全点。恢复同一份队列用 `& $py -u $run start --through $end --base $base`。不要将 smoke 或旧机器的数据拼进正式结果。

## 四段任务和单独启动提示词

以下四段也可分别发给本地 Agent。每次都先读本执行单，遵守共同的同步、环境、监控和上传约定。`--through` 为累积终点，后段自动验证已经完成的前段。已运行一键队列时不要再运行下面的命令。

### B1 · Godot 端口

请读取 pc/exp021b/AGENT_PROMPT.md，按执行单运行 `launch --through b1`。检查原 TPS 场景六种实际材质及几何锚点，用五种网格的已知合成输入验证 BC7 每层、FP16 权重、回绕及跨组 LOD。确认 5 个配置各 4096 UV × 41 LOD 全部通过。失败时留下原日志和失败配置。按末节只提交 b1 的两个已验证文件。

### B2 · 六材质的受控训练

请读取 pc/exp021b/AGENT_PROMPT.md，按执行单运行 `launch --through b2`。复用本机 B1 验收，直接从 TPS 原图生成 256² 九通道输入。六材质各训练 B0 256、G2 256、B0 226、G2 224、B0 197。每个模型做 1500 步联合训练、128 步 BC7 QAT、一次选块及 128 步回拟合，再用 Godot 检查。核对 30 个模型、1230 组 LOD 记录。保留模型供 B3/B4 用。按末节上传通过校验的增量。

### B3 · 原尺寸扩展

请读取 pc/exp021b/AGENT_PROMPT.md，按执行单运行 `launch --through b3`。沿用同一台电脑 B2 的 256 双链和单链解码器，分别做 256 尺寸的投影对照、1K、2K、4K 逐级投影和回拟合。只测源图能支持的分辨率，依次核对 12、12、6、4 个模型，共 34 个。记录远端回退额外字节和父模型哈希。不要将其写成 34 次原尺寸从零训练。按末节上传通过校验的增量。

### B4 · 真实关卡静态回放

请读取 pc/exp021b/AGENT_PROMPT.md，按执行单运行 `launch --through b4`。复用 B2 和 B3 本机包，在 TPS 静态关卡回放横移、拉远、掠射和高光。确认原版重复、原图移植、参考遮罩与候选视角对齐。所有着色分支保留同一盏固定补光。检查两个分辨率档共 10 个画质片段组合及原尺寸 12 轮 × 3 方案独立计时。保留本地 PNG，记录缺失的 GPU 时间戳或异常。不要把视口时间写成解码耗时。按末节完成上传并确认远端。

## 验收和上传

worker 为 completed 后核验到指定终点。若后段出现确定性失败，停止后续，保留现场，并将 `$end` 改为最后一个完整验收的前缀，仅上传此前缀。无通过阶段就不提交。先排除环境和路径问题。遇到着色器、材质、显存、指标、轨迹、哈希或程序错误，回传失败段、最后一个通过的阶段、关键错误和本地日志位置，保持原预算。若远端已有某阶段而本机缺失其下游所需模型，从原运行目录找回整套匹配的会话，禁止用不同模型替换。

```powershell
& $py -u $run verify --through $end
if ($LASTEXITCODE) { throw "verify failed" }
git status --short --branch
git diff --cached --name-only
```

确认暂存区没有用户文件，只添加通过校验的 `pc/exp021b/data/bN/manifest.json` 和 `raw.json`。以下命令按实际终点限定文件清单。不要上传贴图、截图、工程副本、权重、缓存、日志、本机路径或报告。禁止 git add -A。若无增量，核实 origin/pc 已含相同文件，直接返回。

```powershell
$files = @()
foreach ($b in "b1","b2","b3","b4") {
    $files += "pc/exp021b/data/$b/manifest.json","pc/exp021b/data/$b/raw.json"
    if ($b -eq $end) { break }
}
git add -- $files
if ($LASTEXITCODE) { throw "stage failed" }
git diff --cached --stat
git diff --cached --check
if ($LASTEXITCODE) { throw "diff check failed" }
git diff --cached --quiet -- $files
if ($LASTEXITCODE -eq 1) {
    git commit -m "pc: archive verified EXP-021B raw measurements through $end" -- $files
    if ($LASTEXITCODE) { throw "commit failed" }
    git push origin HEAD:pc
    if ($LASTEXITCODE) { throw "inspect remote, never force push" }
}
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git diff --exit-code origin/pc -- $files
if ($LASTEXITCODE) { throw "remote data mismatch" }
git rev-parse origin/pc
git status --short --branch
```

最终只反馈设备、完成阶段、verify 结果、远端提交号、原始数据文件数、保留的本地预览目录和异常。不要生成分析报告。

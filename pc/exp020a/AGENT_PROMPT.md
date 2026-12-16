# 本地 Agent 执行单 · PC EXP-020A + EXP-017A/B

请在运行过 EXP-018 的 Windows 电脑上，一次完成 L1nkkkk/ntc_learning 的 pc 分支联合实验。负责同步代码、准备依赖、预检、启动、跟踪、续跑、校验并推送原始数据，持续到远端确认。不要修改实验代码、删缓存、改预算、按结果挑样本或写分析报告。无需逐轮询问用户。不要在主分支执行，也不要提交仓库外的数据、日志、模型、原始素材或本机视频。

## 1. 同步并确认现状

在仓库根目录分段执行以下 PowerShell。先看 origin、状态和 `pc/runs/exp020a/job/current.json`。若已有本轮任务运行，保持当前源码和分支，直接到第 3 节监督。保留用户其他工作，不 reset、不强推。若发现本地提交或代码冲突，先检查并保护现场。每条外部命令检查退出码。

```powershell
git remote get-url origin
git status --short --branch
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git show-ref --verify --quiet refs/heads/pc
if ($LASTEXITCODE -eq 0) {
    git switch pc
} elseif ($LASTEXITCODE -eq 1) {
    git switch -c pc origin/pc
} else { throw "branch check failed" }
if ($LASTEXITCODE) { throw "switch failed" }
git merge --ff-only origin/pc
if ($LASTEXITCODE) { throw "ff-only failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "inspect local commits" }
git log -1 --oneline
$py = "ntc_lab/.venv/Scripts/python.exe"
$runner = "pc/exp020a/run_exp020a.py"
$inputs020 = @()
$env:PYTHONUTF8 = "1"
```

阅读 `pc/exp020a/README.md`。远端已含完整 `pc/exp020a/data` 时先 verify，核验后回报已有提交，避免重跑。本地已有完整数据也先校验。任何半成品先保留并定位原因。

## 2. 依赖和输入

复用原有 Python 3.12、CUDA torch 2.9.1+cu128 和 OpenGL 4.3 环境。若虚拟环境缺失，在 ntc_lab 目录执行 `uv sync --frozen --extra validation` 再回根目录。缺少 BC7 或 OpenGL 包时用 `uv pip install --python $py -r ntc_lab/requirements-exp012.txt`。缺少 pytest 时安装 pytest。不要用 CPU torch 覆盖原来的 CUDA 环境。

```powershell
& $py $runner status
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name()); assert torch.cuda.is_available()"
if ($LASTEXITCODE) { throw "inspect CUDA" }
& $py -c "import torchvision,pycvvdp; from importlib.metadata import version; print(torchvision.__version__,version('cvvdp')); assert version('cvvdp')=='0.5.7'"
```

若最后一条失败，在上述 cu128 环境补齐视频指标的运行依赖。torchvision 需匹配 torch 和 CUDA。使用张量接口，不需要系统 ffmpeg、EXR 工具或 Hugging Face 登录。仅在缺少时执行相应安装，保留已有的可用环境。

```powershell
uv pip install --python $py --no-deps --index-url https://download.pytorch.org/whl/cu128 "torchvision==0.24.1+cu128"
if ($LASTEXITCODE) { throw "torchvision install failed" }
uv pip install --python $py "imageio>=2.19.5" "einops>=0.8.1" "ffmpeg-python==0.2.0" "huggingface-hub>=0.33.4,<1"
if ($LASTEXITCODE) { throw "video dependencies failed" }
uv pip install --python $py --no-deps "cvvdp==0.5.7"
if ($LASTEXITCODE) { throw "cvvdp install failed" }
& $py -c "import torch,torchvision,pycvvdp; print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name())"
if ($LASTEXITCODE) { throw "verify environment" }
```

本轮只读取 EXP-018 正式会话的 6 对 `fit_pick.bc7` 和 `fit_pick.fp16`，位于 `pc/runs/exp018/full/<会话>/<材质>/<B0 或 G2>/`。程序扫描 full 下的会话，核对 78 个物理 Mip 和 6 份 FP16 的 SHA-256。无需 EXP-016 的训练检查点。若移动过，先找本机匹配的文件，可将 `$inputs020 += @("--cache018", "D:\实际路径\full")` 指向该父目录或具体会话。不要用其他权重替代。若源图位置不同，用 `$inputs020 += @("--pbr-root", "D:\实际路径\pbr_exp003")`。launch 会自动按哈希准备缺失源图。

## 3. 一次启动，跟踪至完成

```powershell
& $py -u $runner launch @inputs020
if ($LASTEXITCODE) { throw "preflight or launch failed" }
& $py $runner status
```

- launch 自动依次执行新版单测、正式预检、隔离 Smoke、后台 start。建议给前台预检留出至少 5 分钟超时或保持终端存活。确认 CHECK PASSED、SMOKE PASSED，确认 OpenGL 和 CUDA 指向同一张目标 NVIDIA GPU。禁止使用纯 CPU、软件 GL 或合成数据作为正式结果。若 launch 表示已存在正式数据，直接核验。
- 只启动一次。每 15–30 秒用 `& $py $runner status` 读取状态和末尾日志，跟踪到 completed，按阶段向用户更新。若本机进程繁忙，保持等待。WAIT 是心跳。完整日志在 `pc/runs/exp020a/job/`。运行过程中不切分支、不改源码、不清除任何既有缓存，也不擅自终止用户的其他进程。
- 每材质先直接复核两套旧权重，再跑九套新训练。每个新模型 1,500 步联合训练、128 步 BC7 全链 QAT、选块和 128 步回拟合。11 个配置都要跑 41 个 LOD、五个镜头、有无 TAA 和 ColorVideoVDP。最后一次性采集九组配对时间戳。
- 用户要求暂停时用 `& $py $runner pause`，待 paused 后停下。恢复或意外中断后，确认旧进程已退出，保留相同版本、依赖、输入参数，执行 `& $py $runner start --prepare-missing @inputs020`。若运行宿主无法保留后台进程，确认无活跃任务后用长时终端执行 `& $py -u $runner run --prepare-missing @inputs020` 并持续跟踪。status 和 pause 只管理后台任务。
- 出现错误先检查完整日志并修复路径、缺失依赖等可恢复问题，再原样继续。不要绕过校验、删失败样本或修改驱动设置。仍有阻塞时报告完整错误、阶段、日志路径、已保存配置数，不上传半成品。

## 4. 校验并只上传 10 份原始文件

```powershell
& $py $runner verify
if ($LASTEXITCODE) { throw "verification failed" }
$meta = Get-Content -Raw -Encoding UTF8 pc/exp020a/data/run.json | ConvertFrom-Json
$meta | Select-Object experiment,session,smoke,revision,cuda_gpu,invocation_seconds
$meta.gl
(Get-Content -Raw pc/exp020a/data/manifest.json | ConvertFrom-Json).rows
```

必须得到 VERIFIED。核对 models 33、levels 408、quality 1,353、frames 16,170、perception 330、samples 315、timings 3,024、memory 33。smoke 必须是 false。samples.csv 是可无损还原的原始 RGB8 观察值。完整 .npz 视频、.pt 检查点、.fp16、.bc7、日志和本地页面只留在 pc/runs/。若数据已在远端，不重复提交。

```powershell
$files = @("manifest.json","run.json","models.csv","levels.csv","quality.csv","frames.csv","perception.csv","samples.csv","timings.csv","memory.csv") | ForEach-Object { "pc/exp020a/data/$_" }
if ((git branch --show-current) -ne "pc") { throw "unexpected branch" }
if ($meta.revision -ne (git rev-parse HEAD)) { throw "inspect collection revision" }
git diff --cached --quiet
if ($LASTEXITCODE) { throw "protect existing index" }
git add -- $files
if ($LASTEXITCODE) { throw "stage failed" }
$staged = @(git diff --cached --name-only)
if ($staged.Count -ne 10 -or (Compare-Object $files $staged)) { throw "unexpected paths" }
git diff --cached --stat
git commit -m "Upload verified PC EXP-020A and 017A/B raw motion, rate and GPU measurements" -- $files
if ($LASTEXITCODE) { throw "commit failed" }
git push origin HEAD:refs/heads/pc
if ($LASTEXITCODE) { throw "inspect remote state, no force push" }
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "inspect remote head" }
git log -1 --oneline
```

回报远端提交号、设备、会话、耗时、表行数和校验结果。续跑时区分最后一次进程耗时与总时间。不要额外提交报告、改 main 或创建 PR。

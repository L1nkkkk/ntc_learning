# 本地 Agent 提示词 · PC EXP-018

请在运行 EXP-016 的 Windows 电脑上执行 `L1nkkkk/ntc_learning` 的 `pc` 分支实验 EXP-018。复用 EXP-016 的 12 个联合训练检查点，执行单链 Rank2 和双链 B0 的 BC7 量化感知训练、选块、回拟合与 OpenGL 核验。负责获取代码、预检、Smoke、运行、监控、校验及上传原始数据，跟踪到远端确认。只运行 EXP-018，保留 EXP-016 原始权重。不要修改实验代码、调阈值、选优后删数据或写分析报告。

## 1. 获取代码

在仓库根目录用 PowerShell 分段执行。先确认 origin 指向 `L1nkkkk/ntc_learning`。保留已有工作。遇到冲突、无关暂存文件、额外本地提交或实验代码本地变更时，先说明现状，不要覆盖。如果已有本轮任务运行，直接监控，期间不要切换分支或改动脚本。每条外部命令检查退出码。

```powershell
git remote get-url origin
git status --short --branch
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE -ne 0) { throw "fetch failed" }
git show-ref --verify --quiet refs/heads/pc
if ($LASTEXITCODE -eq 0) {
    git switch pc
} elseif ($LASTEXITCODE -eq 1) {
    git switch -c pc origin/pc
} else { throw "branch check failed" }
if ($LASTEXITCODE -ne 0) { throw "switch failed" }
git merge --ff-only origin/pc
if ($LASTEXITCODE -ne 0) { throw "fast-forward failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "inspect local commits" }
git log -1 --oneline
$runner = "pc/exp018/run_exp018.py"
$py = "ntc_lab/.venv/Scripts/python.exe"
```

阅读 [本轮说明](README.md) 和 [PC 评测约定](../EVALUATION.md)。若远端已经有本轮七份原始记录，直接按第 4 节 verify，核验通过后回报已有提交。若数据目录已有部分文件，保留并报告现状，不覆盖。

## 2. 环境与检查点

复用 EXP-016 的 Python 3.12、CUDA PyTorch、NVIDIA OpenGL 4.3 及 BC7 环境。若没有上述虚拟环境，在 `ntc_lab` 下执行 `uv sync --frozen --extra validation`，然后返回仓库根目录。缺少 BC7 或 GL 依赖时执行 `uv pip install --python $py -r ntc_lab/requirements-exp012.txt`。如仅缺 pytest，在该环境补齐 pytest。保留 CUDA 版 PyTorch。本轮不需要 ASTC 工具。

```powershell
& $py $runner status
$inputs018 = @("--prepare-missing")
```

若本轮任务正在运行，核对 `pc/runs/exp018/job/current.json` 中的参数与日志，直接监控。若本地已有正式数据，先按第 4 节校验，不覆盖或删文件。

本轮依赖上次运行保存在本地的 `pc/runs/exp016/full/1f7197e3f98fe97e/`。相对该目录，三份材质各用 `B0/shared` 和 `G2/rank2` 底下的 `joint/adapt.pt` 与 `joint/refit.pt`，共 12 个文件。Git 只保存了归档记录，不含这些权重。脚本会核对 EXP-016 的原始特征、解码器、BC7 载荷及逐 LOD 画质。保留此前所有实验的归档和缓存。

- 如果检查点移到其他目录，执行后续命令前先设置 `$inputs018 += @("--cache016", "D:\实际目录\1f7197e3f98fe97e")`，也可以传入该会话的父目录。只使用本轮对应的原始文件。
- 默认素材目录为 `datasets/pbr_exp003/`。若需改用已有素材路径，设置 `$inputs018 += @("--pbr-root", "D:\实际目录\pbr_exp003")`。`--prepare-missing` 只负责缺失的材质图像。预检和续跑使用同一组参数。
- 如果缺少原始检查点，检查本机已有 EXP-016 工作目录。仍然找不到时报告缺失的数量与路径并保留现场，不用别的会话替代。

```powershell
& $py -m pytest -q pc/exp018/test_exp018.py
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
& $py -u $runner check @inputs018
if ($LASTEXITCODE -ne 0) { throw "preflight failed" }
& $py -u $runner smoke
if ($LASTEXITCODE -ne 0) { throw "smoke failed" }
```

默认单测为 20 项通过、1 项可选 GL 跳过，打开可选项后会有 21 项通过。独立 smoke 仍须执行。预检确认 `GLSL PREFLIGHT PASSED: 8 active programs`、六次 `EXP-016 joint BC7 and decoder verified` 和 `CHECK PASSED`。合成测试确认 `SMOKE PASSED` 和 models 28。CUDA 及 OpenGL 应对应同一张目标 NVIDIA 显卡，EXP-016 的设备为 RTX 5060。若硬件不同请明确记录。预检失败时保留完整错误、驱动版本和失败配置，勿切换 CPU 或软件渲染生成正式数据。

## 3. 正式运行并监督到结束

只启动一次正式任务。三份材质各自跑 B0/shared 与 G2/rank2，每个架构自动执行 14 个对照。训练日志按每 32 步更新，单个优化阶段共 128 步。完整的三份材质共 84 个配置。

保持其他 GPU 负载尽量低，不终止用户正在运行的程序。正式运行不要加 `--smoke`。

```powershell
& $py $runner start @inputs018
if ($LASTEXITCODE -ne 0) { throw "start failed" }
& $py $runner status
```

- 启动成功仅表示任务已登记。每 10–20 秒运行 `& $py $runner status`，查看日志、当前材质、架构、`i/14` 和训练步数。持续跟踪至结束，向用户简短更新进度。`WAIT` 是运行心跳。
- 如用户要求暂停，用 `& $py $runner pause`，等到 paused，收到继续指令再恢复。意外中断时确认旧进程已退出，用原 start 命令续跑。同版本及同环境下，已完整校验的材质与架构组合会复用，中断的组合从头跑。
- 若宿主不保留后台进程，先确认没有活跃 worker，再用长时终端执行 `& $py -u $runner run @inputs018` 并跟踪终端。status 和 pause 只管理后台任务。
- 若失败，先检查日志，解决依赖、路径等环境问题后原样续跑。不要改驱动设置、删缓存、跳过配置或上传不完整数据。若无法解决，报告失败步骤、日志路径与最后错误。

## 4. 校验与上传

```powershell
& $py $runner verify
if ($LASTEXITCODE -ne 0) { throw "verification failed" }
$meta = Get-Content -Raw -Encoding UTF8 pc/exp018/data/run.json | ConvertFrom-Json
$meta | Select-Object experiment, smoke, revision, session016, cuda_gpu, invocation_seconds
$meta.gl
$meta.materials.PSObject.Properties | ForEach-Object {
    "$($_.Name) B0=$($_.Value.invocations.B0) G2=$($_.Value.invocations.G2)"
}
if ($meta.experiment -ne "EXP-018" -or $meta.smoke -ne $false -or
    $meta.gl.preflight -ne 8 -or $meta.session016 -notlike "1f7197e3f98fe97e*") {
    throw "inspect run metadata"
}
```

必须得到 `VERIFIED`，确认 CUDA 和 GL 设备正确，五张表的数据行数依次为 models 84、quality 3444、pairs 1596、levels 1092、optimization 72。若已有远端结果，验证后直接回报。对于本地新结果，只提交以下七个文件。保留检查点、日志与素材在本机。完整保留退化结果及离线耗时。`pc/runs/exp018/` 下的 `.bc7`、`.fp16`、日志和中间记录只留本地，勿提交。若分支已推进先核对差异，绝不强推或重置历史。

```powershell
$files = @("run.json","manifest.json","models.csv","quality.csv","pairs.csv","levels.csv","optimization.csv") |
    ForEach-Object { "pc/exp018/data/$_" }
if ((git branch --show-current) -ne "pc") { throw "unexpected branch" }
if ($meta.revision -ne (git rev-parse HEAD)) { throw "inspect original run revision" }
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) { throw "inspect existing staged files" }
git add -- $files
if ($LASTEXITCODE -ne 0) { throw "staging failed" }
$staged = @(git diff --cached --name-only)
if ($staged.Count -ne 7 -or (Compare-Object $files $staged)) { throw "inspect staged paths" }
git diff --cached --stat
git commit -m "Upload verified PC EXP-018 paired BC7 training and block-selection records" -- $files
if ($LASTEXITCODE -ne 0) { throw "commit failed" }
git push origin HEAD:refs/heads/pc
if ($LASTEXITCODE -ne 0) { throw "push failed" }
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE -ne 0) { throw "remote check failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "remote head differs" }
git log -1 --oneline
```

不要修改 main 或创建 PR。只回报远端分支与提交号、显卡、检查点来源、耗时、五张表行数及校验状态。经历暂停时区分最后一次调用耗时与总耗时。推送失败时说明本地提交及远端状态。结果解读和报告留待数据回传后完成。

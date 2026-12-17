# 本机 Agent 执行单 · 只恢复 EXP-021B4

请在 Windows 端原来执行 EXP-021B 的同一台 RTX 5060 Ti 上，同步 `L1nkkkk/ntc_learning` 的 `pc` 分支，只恢复 B4，持续跟踪到校验、上传和远端复核完成。仅返回数据和执行情况，不写分析报告。

## 保留原现场

- 在原研究仓库根目录执行。先核实 `git remote get-url origin`、`git status --short --branch` 和 `pc/runs/exp021b/job/current.json`。如已有正在运行的 B4，保持代码不变并监督现有任务。上一次 failed 记录只作诊断依据。
- 使用原来的 `ntc_lab/.venv/Scripts/python.exe`、`%LOCALAPPDATA%\LFNTC\exp021a`、Godot 4.7.2 Vulkan、原版 TPS Demo、驱动和 Python 依赖。保留 `pc/runs/exp021b/full/4111bad69d94b9e3` 下的模型、原 b4 现场与日志。额外留出至少 10 GiB 磁盘空间。
- 不重训 B1～B3，不执行旧 `launch` 或 `start`，不删除、覆盖或复制旧片段进新目录。不更改引擎项目、镜头、过滤、预算、45/35 dB 门槛或校验器。不得剔除错位帧。不要改动用户其他工作，不 reset、不强推。
- 在原 pc 分支且无冲突时执行以下命令。若 pc 分支有其他提交、工作区冲突或远端更新不兼容，先保护现场。每条外部命令检查退出码。

```powershell
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
if ((git branch --show-current) -ne "pc") { throw "check original pc worktree" }
git merge --ff-only origin/pc
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "inspect local changes" }
$py = "ntc_lab/.venv/Scripts/python.exe"
$b4 = "pc/exp021b/replay/run_b4.py"
& $py -u $b4 status
& $py -u pc/exp021b/run_exp021b.py verify --through b3
if ($LASTEXITCODE) { throw "verify original archive" }
& $py -m pytest -q pc/exp021b/replay/test_replay.py pc/exp021b/test_exp021b.py
if ($LASTEXITCODE) { throw "tests failed" }
```

若已存在 `pc/exp021b/data/b4`，直接运行下文新版 verify，检查是否已上传，不重复执行。前缀应为提交 `22dbaba` 的六个文件，B3 收据以 `fb5e5fcc` 开头。若任一必需模型缺失或环境哈希不符，先定位原目录及原环境，禁止通过跳过校验、替换模型或重训补救。

## 运行与监督

```powershell
& $py -u $b4 run
if ($LASTEXITCODE) { throw "check B4 log, keep all files" }
```

这是一条**前台长命令**。让宿主持续持有 PowerShell 进程直到退出。使用支持持续等待的命令会话或托管任务，轮询原会话。不要因单次工具等待超时关闭宿主，不使用会被沙箱 Job Object 回收的分离进程。若 021A 在自定义位置，用 `--base` 指向原部署根目录。保持图形桌面、关闭录制和额外 GPU 重负载。

1. 入口首先比对归档及本机 30 份 B2、12 份原尺寸 B3 模型，再用开启物理插值的合成工程启动两个独立进程。确认日志出现 `B4 CAMERA PASSED 120/120`。这一检查随 run 自动执行。
2. 在 `4111bad69d94b9e3/replay/<版本哈希>/` 中优先执行 `native-pull-af1`。对照组仍要通过 repeat 45 dB、imported 35 dB。此前通过的 pan 也按新相机协议重采。全部 10 组画质及 12 轮 × 3 方案计时保持原预算。
3. 可在另一个终端用 `& $py -u $b4 status` 查进度。用户要求暂停才用 `pause`。中断后用同一条 `run` 命令续跑。WAIT 表示在等待原生调用。若仍出现明确错误，保留新旧现场，返回最早错误、失败镜头、相机标记、目标区 PSNR 和本地日志路径。不得重复尝试直到碰巧通过。
4. 失败时不要提交 B4 的片段或重提已归档的 B1～B3。

## 仅上传两个 B4 文件

```powershell
& $py -u $b4 verify
if ($LASTEXITCODE) { throw "replay verification failed" }
& $py -u pc/exp021b/run_exp021b.py verify --through b4
if ($LASTEXITCODE) { throw "archive verification failed" }
git status --short --branch
git diff --cached --name-only
```

确认没有用户暂存内容、B1～B3 与源码均无更改。只允许两个指定文件。不提交模型、贴图、截图、缓存、日志或报告。

```powershell
$files = @("pc/exp021b/data/b4/manifest.json", "pc/exp021b/data/b4/raw.json")
git add -- $files
if ($LASTEXITCODE) { throw "stage failed" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff failed" }
git diff --cached --stat
git diff --cached --quiet -- $files
if ($LASTEXITCODE -eq 1) {
    git commit -m "pc: archive EXP-021B4 fixed-camera TPS replay" -- $files
    if ($LASTEXITCODE) { throw "commit failed" }
    git push origin HEAD:pc
    if ($LASTEXITCODE) { throw "inspect remote, no force push" }
}
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git diff --exit-code origin/pc -- $files
if ($LASTEXITCODE) { throw "remote mismatch" }
git rev-parse origin/pc
git status --short --branch
```

回传远端提交号、两次 verify 的结果、native-pull-af1 的 repeat 与 imported 值、完成的画质组与计时轮数、盲测图所在本地目录，以及任何异常。

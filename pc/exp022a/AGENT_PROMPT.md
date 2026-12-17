# 本机 Agent 执行单 · EXP-022A

在原来跑完 EXP-021B4 的 Windows RTX 5060 Ti 上，使用 `L1nkkkk/ntc_learning` 的 `pc` 分支。请完整执行 [EXP-022A](README.md)，持续跟踪至验收、上传、远端复核完成。只交原始数据和运行状态，报告由研究端另做。

## 一　保护原现场并同步

在原仓库根目录打开 PowerShell。先检查 `git remote get-url origin`、`git status --short --branch`、`git diff --cached --name-only` 和 `pc/runs/exp021b/job/current.json`、`pc/runs/exp022a/job/current.json`（若存在）。确认原 `pc` 工作区、原远端、没有用户暂存内容。以对应脚本的 `status` 和实际进程判断任务是否仍在运行。

- 如果 022A 已在执行，不改代码，不重复启动，持续跟踪原进程。已有 `pc/exp022a/data` 时先走第四步验证，不覆盖。如已有本地待推的归档提交，先核对仅含四个指定文件且父提交为远端当前版本，再接续上传。保留无关改动，遇到冲突、未知提交或其他 GPU 实验占用先查明情况。
- 复用 `ntc_lab/.venv/Scripts/python.exe`、驱动、CUDA、cvvdp 0.5.7 和原 `%LOCALAPPDATA%\LFNTC\exp021a`。官方 Godot 版本为 `4.7.2.stable.official.ed1daf0bf`，TPS Demo 固定在 `a82f15448e9b015440d3bbdf5e10801b260c4e9f`。若在自定义位置，给 `check`、`smoke`、`run` 追加相同的 `--base`，或 `--godot` 和 `--project`。
- 必须保留 `pc/runs/exp021b/full/4111bad69d94b9e3/` 内的 `b3` 和 `images/native`，包括 BC7 链、weights.fp16、values.f32、模型校验记录及从 0 和 6 开始的贴图。另留 10 GiB 以上空间。正式任务不重训、不重投影。若找不到原缓存，定位原克隆或已有备份，缺失则报告具体文件。不要拿合成数据补齐。
- 不修改实验代码、旧归档、校验器、材质、游戏、引擎或驱动。维持图形桌面可用，关闭录屏、叠加层、其他 GPU 负载和性能采集。下列外部命令逐条检查退出码，失败按第五步处理。

```powershell
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "pc/exp022a/run_exp022a.py"
$b4 = "pc/exp021b/replay/run_b4.py"
if ((git branch --show-current) -ne "pc") { throw "Use original pc worktree" }
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git merge --ff-only origin/pc
if ($LASTEXITCODE) { throw "inspect local changes" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "inspect branch history" }
git log -1 --oneline
& $py -u $b4 status
if ($LASTEXITCODE) { throw "B4 status failed" }
& $py -u $run status
if ($LASTEXITCODE) { throw "022A status failed" }
```

## 二　预检和冒烟

没有正在执行的任务且没有正式归档时运行。单元测试、B4 校验、预检和冒烟均通过才能进入正式采集。

```powershell
& $py -m pytest -q pc/exp022a/test_exp022a.py pc/exp021b/test_exp021b.py pc/exp021b/replay/test_replay.py pc/exp021b/analysis/test_summary21.py pc/exp020a/test_exp020a.py
if ($LASTEXITCODE) { throw "tests failed" }
& $py -u $b4 verify
if ($LASTEXITCODE) { throw "B4 archive verification failed" }
& $py -u $run check
if ($LASTEXITCODE) { throw "check failed" }
& $py -u $run smoke
if ($LASTEXITCODE) { throw "smoke failed" }
```

确认 B4 正式收据为 `b64b340511ba4a7c6ff475305f9d970bb37c67e04c8a4f0acf48e0aa9c713128`，出现 `B4 CAMERA PASSED 120/120`、`CHECK PASSED` 和 `VERIFIED EXP-022A smoke`。冒烟为合成小场景，允许在隔离目录自动补建合成模型。预期 `RD=1`、`clips=2`、`timing_runs=22`。V9 只测 Vulkan 计算着色器的显式半精度。仅在程序判定设备不支持时接受 `FP16=False`，如实回传，编译错误不能当作不支持处理。

## 三　正式采集与续跑

```powershell
& $py -u $run run
if ($LASTEXITCODE) { throw "inspect EXP-022A log and keep checkpoints" }
```

这是一条**前台长命令**。使用可以持续等待的 PowerShell 会话，轮询同一会话直到进程结束。不要关闭宿主或用脱离式后台进程。Windows Job Object 可能在宿主退出后回收任务。不要用旧实验的 launch、start 或训练入口。

1. 先采六材质 RD，随后 AF1 依次跑 pull、pan、ground、glint，AF4 跑 ground、glint。再运行两档各 12 轮的独立计时。最后一个条目应为 `Timing 132/132`。计时包含 136,800 帧。
2. `WAIT` 表示原生调用还在进行。需要进度时，在另一终端从仓库根目录执行 `& ntc_lab/.venv/Scripts/python.exe -u pc/exp022a/run_exp022a.py status`。检查最近阶段、PID、日志和 GPU 活动。不要以一段时间没有输出为由终止进程。
3. 用户要求暂停时才调用同入口的 `pause`，等到安全点。意外掉线先查 `status` 判断进程是否仍在。正常中断且进程已退出，可在同一环境用同一条 `run` 命令续跑，已完成的材质、镜头分支和计时进程会复用。遇到明确校验失败，保留现场，不重复运行直到偶然过线。
4. 不在正式计时中使用 Nsight。`profile` 是后续单独分析的可选入口，本轮默认不执行。不得用 profiler 结果替换正式数据。

## 四　只推送四个正式数据文件

如从新终端继续，请重新定义 `$py`、`$run` 和 `$b4`。先完成离线验收。期望 `VERIFIED EXP-022A formal`、`RD=6`、`clips=6`、`timing_runs=132`。先确认代码与旧数据未被改动，且没有其他暂存文件。

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "formal verification failed" }
git status --short --branch
git diff --cached --name-only
git diff --exit-code -- pc/exp021b pc/exp022a
if ($LASTEXITCODE) { throw "inspect tracked edits" }
$files = @(
    "pc/exp022a/data/manifest.json"
    "pc/exp022a/data/probes.json"
    "pc/exp022a/data/quality.json"
    "pc/exp022a/data/timings.json"
)
$other = @(git diff --cached --name-only | Where-Object { $_ -notin $files })
if ($LASTEXITCODE -or $other.Count) { throw "inspect staging area" }
git add -- $files
if ($LASTEXITCODE) { throw "stage failed" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff failed" }
git diff --cached --stat
git diff --cached --quiet -- $files
$change = $LASTEXITCODE
if ($change -gt 1) { throw "inspect staged files" }
if ($change -eq 1) {
    git commit -m "pc: archive EXP-022A decoder measurements" -- $files
    if ($LASTEXITCODE) { throw "commit failed" }
    git push origin HEAD:pc
    if ($LASTEXITCODE) { throw "inspect remote, no force push" }
}
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git diff --exit-code origin/pc -- $files
if ($LASTEXITCODE) { throw "remote mismatch" }
git ls-tree -r --name-only origin/pc -- pc/exp022a/data
git rev-parse origin/pc
git status --short --branch
```

若四个文件已在远端且一致，直接报告该提交，不再提交。禁止强推、reset、改分支历史或用 `git add .`。贴图、权重、视频、截图、日志、SPIR-V、缓存和报告全部留在本机。

## 五　完成或失败时回传

成功时只回复设备与驱动、执行的代码版本、测试和预检结果、正式验收整行（含收据和 FP16 标记）、远端 SHA、四个文件的远端一致性、工作区状态、本地运行目录和异常。无需评估优劣或生成报告。

失败时停止依赖该步骤的后续命令。保留 `pc/runs/exp022a/job/` 的任务日志和 `pc/runs/exp022a/full/<会话>/` 或 `smoke/<会话>/` 下对应的 `godot.log`、`settings.json`、检查点和现场。回传最早错误、命令及退出码、设备、阶段、材质或镜头、方案、已完成的进度和路径。不要上传不完整数据、跳过失败样本或改验收阈值。

# 本机 Agent 执行单 · EXP-026 单链 LOD 与推理

请在原来跑 TRAIN-001 的 Windows RTX 5060 Ti 上，使用 `L1nkkkk/ntc_learning` 的 `pc` 分支，执行 [Sponza 单链 LOD、BC7 和推理对照](README.md)。你负责同步、预检、缩小版测试、正式运行、验收、上传数据和指定截图，并持续跟踪到结束。一次跑完 A 到 E，后续分析、盲测和报告交给我。不要提交报告、源纹理、模型、日志、视频、查看器产物或其他实验的文件。

## 1. 同步并查重

从仓库根目录用 PowerShell 操作。先检查 git status、当前任务和工作树。已有无关改动或其他训练任务时保留现场，避免干扰。有独立 pc worktree 就复用它，保留 training 的工作区与缓存。若有本轮待推提交或已生成的 data，核对后直接走验收上传，避免重复训练。先检查 `pc/runs/exp026/job/current.json` 和正在运行的进程，已有本轮活动任务时不要更新其工作区。若远端已有本轮归档，优先拉取并验收远端。

```powershell
git status --short --branch
git worktree list
git fetch origin refs/heads/pc:refs/remotes/origin/pc refs/heads/training:refs/remotes/origin/training
if ($LASTEXITCODE) { throw "fetch failed" }
git switch pc
if ($LASTEXITCODE) { throw "use the existing pc worktree" }
git merge --ff-only origin/pc
if ($LASTEXITCODE) { throw "inspect diverging commits" }
git log -1 --oneline
git log -1 --oneline -- pc/exp026/run_exp026.py
$pin = "6bd635a27488cd161926731e13760906fedcc8cf"
git cat-file -e "${pin}^{commit}"
if ($LASTEXITCODE) { git fetch origin $pin }
git cat-file -e "${pin}:training/train001/joint001.py"
if ($LASTEXITCODE) { throw "missing pinned trainer" }
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "pc/exp026/run_exp026.py"
$archive = "pc/exp026/tools/archive26.py"
$dest = "pc/exp026/data"
$opt = @()
git lfs version
if ($LASTEXITCODE) { throw "Git LFS required" }
& $py -u $run status
if ($LASTEXITCODE) { throw "status failed" }
```

若尚无本地 pc 分支，用 `git switch --track origin/pc`。复用原 ntc_lab 的 CUDA 环境和 Godot 4.7.2 控制台可执行文件。不同 worktree 可将 `$py` 改成原虚拟环境的绝对路径。默认查找 `%LOCALAPPDATA%\LFNTC\exp021a\tools` 或 PATH 中的 godot。若需指定位置，设置 `$opt = @("--godot","实际的 Godot_v4.7.2-stable_win64_console.exe 路径")`。无需 TPS 项目、下载其他游戏、修改引擎或切换到 training。

如果已有活动 worker，监控已有日志，不再启动。正式归档已存在则跳到第 4 步。新实验确认 HEAD 与 origin/pc 一致，首次正式运行前预留 30 GiB，建议 35 GiB，关闭其他 GPU 密集任务并保持图形桌面可用。重新运行会扣除同一会话已占用的空间。复用原来跑 EXP-025 的环境，避免升级包或清理 `pc/runs`。

## 2. 测试与预检

```powershell
& $py -m pytest -q pc/exp026/test_exp026.py pc/exp025/test_exp025.py pc/exp022a/test_exp022a.py pc/exp021b/test_exp021b.py pc/exp021b/replay/test_replay.py pc/exp023a/test_exp023a.py
if ($LASTEXITCODE) { throw "tests failed" }
& $py -u $run check @opt
if ($LASTEXITCODE) { throw "check failed" }
& $py -u $run smoke @opt
if ($LASTEXITCODE) { throw "smoke failed" }
```

复用 `pc/runs/exp025/assets` 的 Khronos 场景，缓存缺失时首次下载约 50 MiB。71 个文件逐个验哈希，断网后可原命令续传。预检会用合成特征分别检查 913²、952² 和 1024² 的完整 BC7 链及 Vulkan 读回，三组通过后需看到 `CHECK PASSED`。缩小版须输出 `VERIFIED EXP-026 smoke models=44 LOD=1804 RD=1440 viewport=8 PNG=60` 及收据。它不产生正式归档。

## 3. 正式执行

```powershell
& $py -u $run run @opt
if ($LASTEXITCODE) { throw "preserve logs and checkpoints" }
```

使用前台长命令并轮询同一会话，避免宿主回收脱离终端的进程。根据 EXP-025 耗时按工作量粗算，训练和编码约 6 小时，另加诊断、渲染、校验和上传。建议给一晚的时间。超出估算时先看最新进度，不因估算到点主动打断。

1. 先跑 mask、reference、repeat、bc7，锁定相机与设备。A 到 C 按立柱、石板路、红布、石雕顺序，两个种子共 64 条轨迹、192,000 个主训练步，加 24 份复用浮点权重的编码对照。QAT、选块和回拟合另计。
2. D 逐材质运行原生 BC7 的 Vulkan 读回和计时。第二个种子只做读回。E 固定种子 0，补齐 9 个神经方案的画质回放，之后单独跑 8 轮 × 8 个视口计时进程。所有计时都由程序自动完成，期间保持 GPU 空闲，避免其他训练和游戏。
3. 一条 `run` 命令会完成全部阶段、生成归档并导出两份本地查看器。无需人工选模型、截图或启动 Godot 编辑器。

- 等待原生库或 Godot 时会打印 WAIT。另开终端可以运行 `& $py -u $run status` 查看状态。日志保存在 `pc/runs/exp026/job/`。
- 用户要求暂停时可用 `& $py -u $run pause`，等同一进程退出。重新执行同一条 run 命令可复用完整模型、检查点和已验收的回放。若终端退出，先查进程、状态和日志再决定是否续跑。
- 若因断网、工具会话中断或执行目录问题停下，修复环境后继续。出现确定性校验失败则保留最早错误和现场，停止该流程。不要私改代码、改训练预算、跳材质、降低阈值、用 CPU 代替正式 CUDA、重置分支或强推。

## 4. 验收与本机查看器

已有远端归档时，先运行 `git lfs pull --include="pc/exp026/data/screenshots/**" --exclude=""` 获取真实截图。

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "archive verification failed" }
& $py -u $run viewer
if ($LASTEXITCODE) { throw "viewer export failed" }
git status --short
```

要求 `VERIFIED EXP-026 formal models=88 LOD=3608 RD=25920 viewport=64 PNG=60`。保留输出中的正式 `compare.html`、`compare-holdout.html` 和同级 `captures` 路径。已拉取其他机器的正式归档时只能复原静帧查看器。本机没有权重或运动缓存无需补训。

## 5. 仅上传通过验收的 63 个文件

允许提交的内容为正式 `raw.json`、`manifest.json`、`CREDITS.md` 和五个机位各 12 张 PNG。每个机位收录 reference、bc7、mask、b0_full、b0_matched、g2_full、g2_xr2、shift_r2、shift_xr2、phase_xr2、shift952、g2_basis。先检查已有暂存区，不能混入其他文件。确认仓库 LFS 过滤器和 pre-push hook 可用。若未配置，使用 `git lfs install --local`，已有自定义钩子时不要覆盖。

新生成但尚未提交的完整归档使用以下命令。若已提交，跳过这个代码块。

```powershell
git add -- $dest
if ($LASTEXITCODE) { throw "staging failed" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff check failed" }
git diff --cached --stat
& $py $archive staged
if ($LASTEXITCODE) { throw "expected 63 files and 60 LFS pointers" }
git commit -m "pc: archive EXP-026 Sponza LOD measurements and aligned Godot screenshots" -- $dest
if ($LASTEXITCODE) { throw "commit failed" }
```

对于待推提交，确认只有本轮允许的清单。若远端已有相同归档，仅核对，不重复提交。远端出现不相关的新提交先检查，禁止强推。

```powershell
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) {
    if ((git rev-parse HEAD^) -ne (git rev-parse origin/pc)) { throw "inspect branch history" }
    $changed = @(git diff --name-only origin/pc HEAD)
    if ($LASTEXITCODE -or $changed.Count -ne 63 -or @($changed | Where-Object { $_ -notlike "$dest/*" }).Count) { throw "unexpected commit" }
    git push origin HEAD:pc
    if ($LASTEXITCODE) { throw "push failed" }
}
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch after push failed" }
& $py $archive remote
if ($LASTEXITCODE) { throw "remote LFS verification failed" }
git status --short --branch
```

最后一步会在临时空 LFS 仓中重新拉取指定截图，逐个核对 SHA-256。若指针已推送但对象缺失，先核对本机对象和清单，仅补传本轮缺少的对象，再次运行 remote。遇到远端限额或无写权限时明确记录原因并保留归档，不能将 LFS 指针存在当作验收成功。

## 6. 回传

成功只回复设备和驱动、代码 SHA、测试和预检状态、正式 VERIFIED 整行、REMOTE VERIFIED 整行、远端 pc 提交 SHA、工作区状态、本机正式 compare.html、compare-holdout.html 与 captures 位置。有异常时附具体情况。失败则回复首个异常、退出码、所在材质或回放、日志与会话路径。未经正式验收不要上传部分数据。

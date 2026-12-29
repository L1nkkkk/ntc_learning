# FBR-001　Windows 本地执行单

请在跑通过 EXP-028 的 Windows RTX 5060 Ti 上执行。研究仓库为 `L1nkkkk/ntc_learning`，实验分支为 `codex/fbr-001-5060ti`。按本单前台运行、持续等待到结束，只上传校验通过的两个原始数据文件。保留模型和日志，分析由发起方完成。

## 1　查重并准备工作树

先核对 origin、工作树、现有任务和 `pc/runs/fbr001/status.json`。如有活跃的 `run_fbr001.py`，接管等待，避免重复启动。旧状态文件要结合 PID、命令行和进度日志判断。不要覆盖未提交数据，不要重置或清理其他工作树。

以下 PowerShell 从已有研究仓库根目录开始。优先用原实验的 Python 3.12、PyTorch 2.9.1+cu128、Godot 4.7.2.stable.official.ed1daf0bf 与 Sponza 缓存。若分散在不同工作树，按现有位置设置绝对路径。保留原有 Python 环境。依赖包括 numpy、Pillow、pytest、ispc-texcomp 1.0.1、texture2ddecoder 1.0.6 和原 PC 项目依赖。预留至少 2 GiB 工作空间。

```powershell
$ErrorActionPreference = "Stop"
git remote -v
git status -sb
git worktree list
$branch = "codex/fbr-001-5060ti"
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "fetch failed" }
$py = (Resolve-Path ntc_lab/.venv/Scripts/python.exe).Path
$assets = (Resolve-Path pc/runs/exp025/assets).Path
$wt = Join-Path (Split-Path (Get-Location).Path -Parent) "ntc-fbr001"
if (!(Test-Path $wt)) {
    git worktree add --detach $wt "origin/$branch"
    if ($LASTEXITCODE) { throw "worktree failed" }
}
Set-Location $wt
git status -sb
git log -1 --oneline
```

已有专用工作树就复用它。先确认它属于这个仓库和分支历史。干净且落后时才执行 `git merge --ff-only "origin/$branch"`。若当前已在正确的干净工作树，可直接使用。若本地仅剩未推送的数据，保留现场，核验数据和远端差异后再处理。不要在其他工作树上执行合并。每步检查外部命令的退出码。

如果本地确实缺少 Sponza 缓存，把上面的 `$assets` 改成专用工作树中的新路径，并只在 `check` 这一步追加 `--prepare-missing`。它使用 EXP-025 的官方清单与 SHA-256，遇到已有不同内容的文件会失败。已有素材优先复用。

## 2　测试和执行

```powershell
$run = "pc/fbr001/run_fbr001.py"
$opt = @("--assets", $assets)
# $opt += @("--godot", "原 Godot 控制台版 exe 的绝对路径")
# $opt += @("--work", "D:\LFNTC\runs\fbr001")
& $py -u $run status @opt
if ($LASTEXITCODE) { throw "status failed" }
```

先检查远端和本地 `pc/fbr001/data/`。两份文件均存在时直接执行 `verify`，远端已一致就跳过训练和重复推送。仅有一份时先保留现场，核对来源和会话。没有归档、没有活动进程才启动下列队列。所有命令保持相同工作目录和参数。

```powershell
& $py -m pytest -q -rs pc/fbr001/test_fbr001.py
if ($LASTEXITCODE) { throw "tests failed" }
& $py -u $run check @opt
if ($LASTEXITCODE) { throw "check failed" }
& $py -u $run smoke @opt
if ($LASTEXITCODE) { throw "smoke failed" }
& $py -u $run run @opt
if ($LASTEXITCODE) { throw "inspect local session and log" }
& $py -u $run verify
if ($LASTEXITCODE) { throw "archive failed" }
```

- 预期 12 项测试通过。CUDA 测试跳过时核查当前 Python 与显卡。`check` 核对四套原图、CUDA 型号、编码器版本、可用工作盘和 Godot 版本。`smoke` 使用红布、8 步共同起点和每组 8 步续训，实际验证 Vulkan 和归档结构。两者均通过再继续。严禁以 `dev`、软件 Vulkan 或旧快照代替。
- `run` 在本机生成 8 个共同起点、48 条续训、96 个主导出与 16 个诊断导出。固定 512²、K=5、BC7。无需旧 LF2 模型。选型前不读取留出结果。没有候选过线也算一轮完整实验，按原结果上传。
- 使用前台子进程并持续等待。不要使用 DETACHED_PROCESS 或会回收子进程的后台 Job。默认日志在 `pc/runs/fbr001/progress.log`，当前状态在同目录的 `status.json`。训练每 64 步或约 20 秒更新，编码和原生读回阶段可能更久。可由另一终端执行 `status`，不必终止队列。
- 进程意外中断时，确认无活跃实例后从中断的命令继续，原会话自动复用已验收项目和每 256 步的恢复文件。遇到编译、CUDA、校验或哈希错误，保留现场并报告命令、首个异常和日志路径。不要更改阈值、代码、预算、驱动或跳过材质。

## 3　只提交两份文件

收到 `VERIFIED FBR-001 formal` 后，确认当前 HEAD 是远端实验代码提交，且无其他暂存或未提交的研究改动。若远端已推进，先核查内容，切勿强推。下面的提交段仅用于新生成的完整归档。

```powershell
$files = @("pc/fbr001/data/manifest.json", "pc/fbr001/data/raw.json")
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "refresh failed" }
if ((git rev-parse HEAD) -ne (git rev-parse "origin/$branch")) { throw "inspect remote changes" }
git status --short
git add -- $files
if ($LASTEXITCODE) { throw "stage failed" }
git diff --cached --stat
git commit --only -m "data: archive FBR-001 RTX 5060 Ti paired screening" -- $files
if ($LASTEXITCODE) { throw "commit failed" }
git push origin "HEAD:refs/heads/$branch"
if ($LASTEXITCODE) { throw "push failed" }
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "refetch failed" }
git diff --exit-code "origin/$branch" -- $files
if ($LASTEXITCODE) { throw "remote mismatch" }
git rev-parse "origin/$branch"
git status -sb
```

不要上传素材、模型、探针目录、环境、缓存或报告。返回远端提交号、两份文件路径、测试数量、正式校验收据、设备、总墙钟时间、会话路径和异常情况即可。保留本地工作树与模型便于后续渲染。

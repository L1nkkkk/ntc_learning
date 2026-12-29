# FBR-001 v0.3　Windows RTX 5060 Ti 原生 1K 训练

请在跑通过 EXP-028 的 Windows RTX 5060 Ti 上执行。研究仓库为 `L1nkkkk/ntc_learning`，实验分支为 `codex/fbr-001-5060ti`。按本单前台运行、持续等待到结束，只上传校验通过的两个原始数据文件。保留模型和日志，分析由发起方完成。

**先确认取到 v0.3。** `smoke` 使用 512²，`run` 必须是原生 1024²、K6 主试验加 K5 对照。旧版 `806e3b0` 只有 512²，不能继续按该版运行。新版无须传入分辨率或历史模型目录。

## 1　查重并准备工作树

先核对 origin、工作树、现有任务和 `pc/runs/fbr001/status.json`。如有活跃的 `run_fbr001.py`，接管等待，避免重复启动。旧状态文件要结合 PID、命令行和进度日志判断。不要覆盖未提交数据，不要重置或清理其他工作树。

以下 PowerShell 从已有研究仓库根目录开始。优先用原实验的 Python 3.12、PyTorch 2.9.1+cu128、Godot 4.7.2.stable.official.ed1daf0bf 与 Sponza 缓存。若分散在不同工作树，按现有位置设置绝对路径。保留原有 Python 环境。依赖包括 numpy、Pillow、pytest、ispc-texcomp 1.0.1、texture2ddecoder 1.0.6 和原 PC 项目依赖。预留至少 6 GiB 工作空间。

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

同步后检查执行单标题为 v0.3，目录里有 `references.json` 和 `fbr_history.py`。若只有旧版 512² 数据，保留旧工作树与会话，使用干净的 1K 实验工作树和不同的 `--work` 路径。旧数据不能覆盖到新版。先检查远端和本地 `pc/fbr001/data/`。两份文件均存在时直接执行 `verify`，远端已一致就跳过训练和重复推送。仅有一份时先保留现场，核对来源和会话。没有归档、没有活动进程才启动下列队列。所有命令保持相同工作目录和参数。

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

- 预期 21 项测试通过，其中 2 项分别在 CUDA 上实测 1K K6、K5 的反传和断点恢复。出现跳过先查 Python 与设备。
- `check` 核对四套旧输入、两套历史 UV 指纹和 Windows CUDA 设备。使用未训练的 1K 特征在 RTX 5060 Ti 上验证 K6、K5 的 Godot Vulkan 读回。`smoke` 仅使用 512² 红布，8 步起点和每组 8 步续训。两个阶段都通过才启动正式训练。不得用 `dev`、`dev1k` 或软件 Vulkan 替代正式阶段。
- `run` 自动完成四材质、两种子的原生 1K 主试验。日志应出现 `1024 K6 cell 1/8`。每条轨迹 1,024 步，每步 4,096 个 UV，11 个整数层和 10 个中点。K6 完成后锁定配方，再自动开始 `1024 K5 cell 1/8`。不要手动换 K 或另起任务。
- K6 有 48 条续训、96 份主导出与 16 份诊断。K5 再做基准及入选训练组，产生 16 或 32 份导出。总共 73,728 或 81,920 次训练更新。即使没有候选过线，脚本仍会复核 J 的两种导出并完成历史对照，应照常验证和上传。
- `verify` 必须打印 `VERIFIED FBR-001 formal`。两套历史评分、逐 LOD 留出和固定尺度 K5−K6 差值都在同一份 raw.json 内。无需重训 B0、XR2 或 FR，保留本机模型便于以后做等预算训练与 GPU 计时。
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
git commit --only -m "data: archive FBR-001 1K K6 and K5 RTX 5060 Ti screening" -- $files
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

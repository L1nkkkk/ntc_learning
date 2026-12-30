# FBR-004 Fast　Windows 执行单

请在上次完成 FBR-003 的 RTX 5060 Ti 电脑上执行 `L1nkkkk/ntc_learning` 的 `codex/fbr-004-fast-5060ti` 分支。**前台托管到结束，通过验证后只推送本轮数据和实验脚本生成的 48 张截图。** 无需撰写报告。保持代码、环境、驱动、输入、预算及验收条件不变。实验结果不论正负，都要保留。

## 1　确认工作树、进程和依赖

先查看 `git remote -v`、`git status -sb`、`git worktree list`，查找已有 `run_fbr004.py`、Godot 进程及本轮工作目录。已有本版任务就接管等待。若原版 6858ccb 已在训练，保留现场，勿终止或并发启动第二套正式队列。原版运行目录不可用作加速版缓存。已完成就直接验证远端。勿重启同一队列、重置仓库、清缓存、改其他分支或强推。

以下在原仓库根目录的 PowerShell 运行。按实际位置设置路径。`$repo` 指向存放 Python、EXP-025 资产和 EXP-028 模型的原工作树。实验使用独立工作树和本地目录，路径宜短。新任务建议预留 **55 GiB** 以上可用空间，可将 `$work` 改为例如 `D:\F4Fast`。若已有会话，必须用原来的 `$wt` 和 `$work`。FBR-003 的历史记录已在 Git 中，**无需旧 FBR-001 训练缓存**。

```powershell
$ErrorActionPreference = "Stop"
$branch = "codex/fbr-004-fast-5060ti"
$repo = (Get-Location).Path
$wt = Join-Path (Split-Path $repo -Parent) "ntc-fbr004-fast"
$work = Join-Path $wt "pc\runs\fbr004-fast"
$assets = Join-Path $repo "pc\runs\exp025\assets"
$models = Join-Path $repo "pc\runs\exp028"
$py = Join-Path $repo "ntc_lab\.venv\Scripts\python.exe"
git lfs version
if ($LASTEXITCODE) { throw "Git LFS required" }
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "fetch failed" }
if (!(Test-Path -LiteralPath $wt)) {
    $priorSmudge = $env:GIT_LFS_SKIP_SMUDGE
    try {
        $env:GIT_LFS_SKIP_SMUDGE = "1"
        git worktree add --detach $wt "origin/$branch"
        if ($LASTEXITCODE) { throw "worktree failed" }
    } finally {
        $env:GIT_LFS_SKIP_SMUDGE = $priorSmudge
    }
}
Set-Location -LiteralPath $wt
git status -sb
git log -1 --oneline
git merge-base --is-ancestor 6858ccb911376a7059cd6ec5f0df6f70998f9637 HEAD
if ($LASTEXITCODE) { throw "wrong FBR-004 base" }
```

只在同仓库、专用工作树干净、无私有提交且落后时才用 `git merge --ff-only "origin/$branch"`。首次启动前核对脚本提交和远端 HEAD 一致。已有本地未推结果则先保留现场并核查差异。若检出的是已完成归档且 PNG 仍是 LFS 指针，先在干净的专用树执行 `git lfs pull --include="pc/fbr004/data/screens/*.png" --exclude="" origin` 获取图片实物，随后执行 `verify-all`。

- `$assets` 需包含 EXP-025 完整 Sponza 缓存、`Sponza.gltf` 及依赖。`$models` 为 EXP-028 运行根目录，或 `full\997060b99a0efb36\models`。保留 21 套 bc7、reference、tail、b0_full、shift_xr2、FR3 控制模型，脚本会从历史参数装入 FR1。
- 使用原 Python 3.12、PyTorch 2.9.1+cu128、NumPy 2.5.5、Pillow 13.0.0、ispc_texcomp 1.0.1、texture2ddecoder 1.0.6、zstandard 0.25.0 和 pytest。缺 zstandard 时包装脚本会用 uv 装入 `$work\deps`，可将用户 `.local\bin` 加入当前进程 PATH。
- Godot 4.7.2.stable.official.ed1daf0bf，CUDA 和 Vulkan 均选同一台 RTX 5060 Ti。确认供电与休眠设置。性能轮避开游戏、录屏或其他 GPU 负载。不要自行结束用户的程序。

## 2　自动筛选加速实现并运行

`all` 已包括 [加速预检](ACCELERATION.md)。无需人工修改参数，也无需另外运行候选。若只是单独复核加速选择，可在下面定义函数后执行 `Invoke-Fbr004Task "check"`。完整委托按 `all` 一次执行，前台托管到结束。

```powershell
$entry = Join-Path $wt "pc\fbr004\run_windows.ps1"
$opt = @("-Repo",$repo,"-Models28",$models,"-Assets",$assets,"-Python",$py,"-Work",$work)
# 若未自动找到旧 Godot，可附加下行参数，换成实际路径。
# $opt += @("-Godot","D:\...\Godot_v4.7.2-stable_win64_console.exe")
function Invoke-Fbr004Task([string]$TaskName) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $entry @opt -Task $TaskName
    if ($LASTEXITCODE) { throw "FBR-004 stopped at $TaskName" }
}
Invoke-Fbr004Task "status"
```

确认无并发运行后执行以下命令，并持续等待到结束。包装脚本不做任何 Git 写操作。

```powershell
Invoke-Fbr004Task "all"
```

`all` 执行状态检查、FBR-001 至 004 回归测试、预检、独立的 1K smoke、quality、validation、benchmark、verify-all。已有三份清单时只复验。正式测试必须全部通过且无跳过，禁用 CPU 代理数据、`dev` 数据和缩小预算。Smoke 只检查全部路径能运行，不计入正式样本。

**加速预检需要时间。** 首次运行时，`check` 会在各自独立的进程里测五种 GPU 实现。先核对逐步数值，再用三轮短测筛选，随后按顺序用真实 1K 地板跑三类完整 9,000 步配对确认。日志中 `pilot`、`qualification` 和 `full calibration` 均属预检，不计入 441 条正式轨迹。首个通过的实现统一用于全队列。某个候选被标为 `mismatch`、`cuda_906`、`capture` 或 `memory` 时由脚本继续筛选。若没有实现过关，`ENGINE eager` 表示自动采用原训练路径。以脚本退出状态判断是否失败。

保留 `$work\acceleration.json` 及 `$work\qualification`。选速收据和原始计时自动随 quality 清单归档，无需额外提交这些本地文件。选速完成后先简短告知 `ENGINE`、候选计时和训练时长推算，随后继续托管。不得把试跑加速比称作整轮加速比。

**这是长任务。** 使用前台长会话持续托管，勿使用可能随命令环境被回收的 detached 子进程。根据 `$work\progress.log`、`$work\status.json`、进程 PID 和 CPU/GPU 活动判断状态。看到心跳或在编码、归档核对、Godot 预热时很久不换行，先查进程，勿因短暂无新输出打断。训练按 441 条轨迹计数，部署结果按 5,607 份计数。前八例先选型，冻结后会再次访问这些缓存。

## 3　中断与恢复

- 暂停可在 `$work` 建空文件 `pause`，等下一进度点退出。核对进程已停后仅移走本轮暂停标记，按相同路径再执行 `all`。断点保存于训练阶段末及每 1,024 步。未落盘的段或当前编码有可能重做。预检按候选和阶段缓存，当前未完成的预检可能从头运行。正式训练恢复时继续使用锁定的加速实现。保留 `lock.json`、模型、状态和整个工作树。
- 预检提示 `BENCH INPUTS MISSING` 时，到已有工作树核对 EXP-028 目录和完整场景。只有计时对照缺失时仍应完成前两阶段。修复缓存路径后可执行 `bench` 和 `verify-all`。未找到原始材质、模型或环境时，保留现场并回报确切缺失项，不用自制替代物。
- `verify` 仅验收从 quality 开始、已经连续封存的阶段。`verify-all` 要求三阶段和全部截图。质量门槛未通过也要跑完，不可根据留出集更换配方或删除数据。若确有阻塞，上传已通过 `verify` 的完整前缀，保留失败阶段，回报首次失败命令、报错末尾、会话目录和日志。若验证本身报错，禁止将报错阶段作为已验收数据上传。

## 4　验证并推送到实验分支

成功时应看到 `ALL THREE PHASES VERIFIED`。quality 和 validation 各有 63 份 `.json.gz` 与 1 个清单，benchmark 有 55 份 `.json.gz` 与 1 个清单，screens 有 48 张 PNG，共 232 个文件。按仓库属性将 PNG 经 Git LFS 上传。**本地模型、原始纹理、临时工程、缓存、日志及个人路径不得提交。**

以下示例为完整成功流程。仅有前缀通过时，按实际情况缩短 `$phases`，并把首行改为 `Invoke-Fbr004Task "verify"`。截图仅随完整 benchmark 上传。若已有失败推送留下的本地提交，先重新验收并核对与远端之差，只有全为本轮允许的数据时才恢复推送。

```powershell
Invoke-Fbr004Task "verify-all"
$phases = @("quality","validation","benchmark")
$prefix = "pc/fbr004/data"
$before = @(git diff --cached --name-only)
if ($LASTEXITCODE -or $before.Count) { throw "inspect index first" }
$allow = @()
foreach ($phase in $phases) {
    $dir = "$prefix/$phase"
    $manifest = Get-Content -LiteralPath "$dir/manifest.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    $allow += "$dir/manifest.json"
    $allow += @($manifest.parts.PSObject.Properties.Name | ForEach-Object { "$dir/$($_).json.gz" })
}
$pictures = @()
if ($phases -contains "benchmark") {
    $pictures = @(Get-ChildItem -LiteralPath "$prefix/screens" -File -Filter *.png | ForEach-Object { "$prefix/screens/$($_.Name)" })
    $allow += $pictures
    if ($pictures.Count -ne 48 -or $allow.Count -ne 232) { throw "archive count" }
}
for ($j = 0; $j -lt $allow.Count; $j += 25) {
    $batch = $allow[$j..([Math]::Min($allow.Count - 1,$j + 24))]
    git add "--" @batch
    if ($LASTEXITCODE) { throw "stage failed" }
}
foreach ($file in $pictures) {
    $oid = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    $pointer = @(git show ":$file")
    if ($LASTEXITCODE -or $pointer -notcontains "oid sha256:$oid") { throw "bad LFS pointer $file" }
}
$pending = @(git diff --cached --name-only)
if ($LASTEXITCODE -or @($pending | Where-Object { $_ -notin $allow }).Count) { throw "invalid staged paths" }
git diff --cached --stat
if ($pending.Count) {
    git commit -m "data: archive verified FBR-004 Fast Windows measurements"
    if ($LASTEXITCODE) { throw "commit failed" }
}
git merge-base --is-ancestor "origin/$branch" HEAD
if ($LASTEXITCODE) { throw "non-fast-forward" }
$delta = @(git diff --name-only "origin/$branch" HEAD)
if ($LASTEXITCODE -or @($delta | Where-Object { $_ -notin $allow }).Count) { throw "unexpected commits" }
if ($delta.Count) {
    if ($pictures.Count) {
        git lfs push origin HEAD
        if ($LASTEXITCODE) { throw "LFS push failed" }
    }
    git push origin "HEAD:refs/heads/$branch"
    if ($LASTEXITCODE) { throw "push failed, preserve local commit" }
}
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "fetch after push failed" }
$remote = git rev-parse "origin/$branch"
if ($LASTEXITCODE -or $remote -ne (git rev-parse HEAD)) { throw "remote HEAD mismatch" }
git diff --exit-code "origin/$branch" "--" "$prefix"
if ($LASTEXITCODE) { throw "remote data mismatch" }
git status -sb
Write-Output $remote
```

只推 `codex/fbr-004-fast-5060ti`。最后回复远端 SHA、测试结果、选中的训练实现、实测训练加速比或回退原因、每阶段收据、文件数量、设备、运行总时长、本地缓存位置及异常。若与 FBR-003 的字节复现不全，同时带回 `quality/manifest.json` 中的 `decision.historical_matches`。不做结果筛选或报告。

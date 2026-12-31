# FBR-005 Windows 执行单

请在完成 FBR-004 的 **Windows RTX 5060 Ti** 本机，前台运行 `L1nkkkk/ntc_learning` 的 `codex/fbr-005-pure-ramp-5060ti` 分支，持续等到结束。使用 [FBR-005 固定协议](README.md) 和 [42 条正式训练轨迹](matrix.csv)。只上传通过核验的实验数据与脚本截取的对比图。无需写报告、重训旧方案或根据结果追加样本。

## 1　沿用环境和缓存

先看原仓库 `git remote -v`、`git status -sb`、`git worktree list`，检查现存 `run_fbr005.py` 和 Godot 进程、本轮状态与远端归档。若已在运行，接管等待。若完整远端归档通过复验，直接回报。不要改用户分支、清缓存、重置工作区、强推、关闭用户程序或启动第二套队列。

在原仓库根目录开 PowerShell。下方为常见路径，请按本机实际目录设置，保持前后命令在同一会话执行。原 Python 和资产可能在另一个工作树。找不到时，根据 FBR-004 的历史日志、相邻工作树及原运行目录定位。

```powershell
$ErrorActionPreference = "Stop"
$branch = "codex/fbr-005-pure-ramp-5060ti"
$base = "c4862b597c379f7538fe90a54a9790a149482db3"
$repo = (Get-Location).Path
$parent = Split-Path $repo -Parent
$wt = Join-Path $parent "ntc-fbr005"
$work = Join-Path $wt "pc\runs\fbr005"
$assets = Join-Path $repo "pc\runs\exp025\assets"
$models = Join-Path $repo "pc\runs\exp028"
$f4 = Join-Path $parent "ntc-fbr004-fast\pc\runs\fbr004-fast"
$py = Join-Path $repo "ntc_lab\.venv\Scripts\python.exe"
git lfs version
if ($LASTEXITCODE) { throw "Git LFS required for scene images" }
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "fetch failed" }
if (!(Test-Path -LiteralPath $wt)) {
    $oldSmudge = $env:GIT_LFS_SKIP_SMUDGE
    try {
        $env:GIT_LFS_SKIP_SMUDGE = "1"
        git worktree add --detach $wt "origin/$branch"
        if ($LASTEXITCODE) { throw "worktree failed" }
    } finally {
        $env:GIT_LFS_SKIP_SMUDGE = $oldSmudge
    }
}
Set-Location -LiteralPath $wt
git status -sb
git log -1 --oneline
git merge-base --is-ancestor $base HEAD
if ($LASTEXITCODE) { throw "wrong base" }
```

- 检查 `$wt` 是这次的专用工作树。新跑时应与 `origin/$branch` 同提交。旧专用树干净、没有待推提交且落后时只用 `git merge --ff-only "origin/$branch"`。有本地结果时先保留，核实差异。截图若是 LFS 指针，在已同步的干净专用树执行 `git lfs pull --include="pc/fbr005/data/screens/*.png" --exclude="" origin`。不用拉历史截图。
- 复用 Python 3.12、PyTorch 2.9.1+cu128、NumPy 2.5.5、Pillow 13.0.0、ispc_texcomp 1.0.1、texture2ddecoder 1.0.6、zstandard 0.25.0 和 pytest。包装脚本先查原环境与旧工作目录的 `deps`，缺 zstandard 时通过 `uv` 装入本轮本地目录。Godot 沿用 4.7.2.stable.official.ed1daf0bf 控制台版，Forward+ Vulkan。
- `$assets` 需要完整 Sponza 缓存，含 `Sponza.gltf`、`Sponza.bin` 和贴图。`$models` 可传 EXP-028 的 `full\997060b99a0efb36\models` 或外层运行根。`$f4` 可传 FBR-004 Fast 工作根或 `full\<会话>\cases`。若此前用了 D 盘等自定义路径，务必先找原来的 `floor-1701\float\dual_adj_refit.bin` 与 `weave\b0_full\weights.fp16`。旧模型对照检查全部 21 份，确实缺失时脚本会记录并跳过该组，禁止补训旧模型。
- 本轮建议预留 15 GiB 可用磁盘空间。可将 `$work` 设置到例如 `D:\F5`，续跑用原目录。接电、避免睡眠，实机计时阶段避免其他重 GPU 任务。

## 2　前台运行

```powershell
$entry = Join-Path $wt "pc\fbr005\run_windows.ps1"
$opt = @("-Repo",$repo,"-Python",$py,"-Work",$work,"-Assets",$assets,"-Models28",$models,"-Fbr4",$f4)
# 若不能自动找到旧 Godot，在下一行填本机路径并去掉行首注释
# $opt += @("-Godot","D:\Tools\Godot_v4.7.2-stable_win64_console.exe")
function Invoke-Fbr005Task([string]$TaskName) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $entry @opt -Task $TaskName
    if ($LASTEXITCODE -ne 0) { throw "FBR-005 stopped at $TaskName" }
}
Invoke-Fbr005Task "status"
```

确认没有本轮活动进程后运行下行。使用可持续轮询的前台长会话，避免命令沙箱结束时回收后台进程。

```powershell
Invoke-Fbr005Task "all"
```

`all` 依次运行单元测试、资产检查、CUDA Graph 独立预检、两模型 1K 短训与实际 Shader 探针、42 条正式轨迹、BC7 部署、画质归档和实机对照。正式步数为每条 9,000，批量 4,096，种子 1701。烟测每模型 8 步，与正式目录隔离。禁止将 CPU、dev 或烟测输出上传为正式数据。

- CUDA Graph 预检失败时自动退到普通 CUDA，仍跑完整预算。`pilot.log` 和 `environment.json` 保留原因与选用实现。主动告知用户所选实现、完成第一对材质后打印的剩余画质阶段估时。预检速比不代表整轮加速。
- 保留 `progress.log`、`status.json`、所有检查点和本地模型。脚本自动输出心跳。需要暂停时在 `$work` 建立空文件 `pause`，等待进程退出。在确认可恢复后仅移走自己的暂停标记，再执行相同的 `all`。按最近的 1,024 步断点或段末恢复；未落盘的一段、当前导出或一次未完成的 Godot 进程可能重做。不要仅因一段时间没新进度就打断。
- 若出现 `Native smoke deferred`，先保留 `probe_failure.log`，让训练继续。Godot 在质量阶段封存后重试。若此时仍受阻，优先验证并上传完整的 `quality`。外部路径修复后再次执行 `all`，已封存的质量阶段只复验。也可用 `run` 只完成质量阶段、`bench` 只执行质量阶段之后的原生测试。`bench` 不会触发旧模型训练。
- 有异常先检查日志和路径，不改变训练协议、源码、材质、验证阈值或驱动。原生完整成功以 `ALL VERIFIED` 为准。`verify` 验证已封存阶段，`verify-all` 要求全部阶段和所有图片。完整成功应有 21 个质量分片、1 个质量清单、1 个原生分片、1 个原生清单，以及 24、30 或 36 张 PNG。当前两组、原图、传统三张 BC7 各 6 张，旧 B0 和固定 F6 各可再提供 6 张。

## 3　只提交验收通过的数据

完整成功使用以下代码。若原生阶段中断且只有完整 `quality` 通过，将 `$complete` 改为 `$false`。未经核验的部分留在本机。任何阶段的清单校验报错都先停下查明。已有本地未推提交时，先复验并确认提交仅含允许的文件，勿重复提交。

```powershell
$complete = $true
if ($complete) { Invoke-Fbr005Task "verify-all" } else { Invoke-Fbr005Task "verify" }
$prefix = "pc/fbr005/data"
$prior = @(git diff --cached --name-only)
if ($LASTEXITCODE -or $prior.Count) { throw "inspect index first" }
$allow = @("$prefix/quality/manifest.json")
$allow += @(Get-ChildItem -LiteralPath "$prefix/quality" -File -Filter "*.json.gz" | ForEach-Object { "$prefix/quality/$($_.Name)" })
if ($allow.Count -ne 22) { throw "quality count" }
$images = @()
if ($complete) {
    $allow += @("$prefix/benchmark/manifest.json","$prefix/benchmark/native.json.gz")
    $images = @(Get-ChildItem -LiteralPath "$prefix/screens" -File -Filter "*.png" | ForEach-Object { "$prefix/screens/$($_.Name)" })
    if ($images.Count -notin @(24,30,36)) { throw "unexpected PNG count" }
    $allow += $images
}
git add -- @allow
if ($LASTEXITCODE) { throw "stage failed" }
foreach ($file in $images) {
    $oid = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash.ToLowerInvariant()
    $pointer = @(git show ":$file")
    if ($LASTEXITCODE -or $pointer -notcontains "oid sha256:$oid") { throw "bad LFS pointer $file" }
}
$pending = @(git diff --cached --name-only)
if ($LASTEXITCODE -or @($pending | Where-Object { $_ -notin $allow }).Count) { throw "unexpected staged files" }
git diff --cached --stat
if ($pending.Count) {
    git commit -m "data: archive verified FBR-005 Windows measurements"
    if ($LASTEXITCODE) { throw "commit failed" }
}
git merge-base --is-ancestor "origin/$branch" HEAD
if ($LASTEXITCODE) { throw "do not force-push" }
$delta = @(git diff --name-only "origin/$branch" HEAD)
if ($LASTEXITCODE -or @($delta | Where-Object { $_ -notin $allow }).Count) { throw "unexpected commits" }
if ($delta.Count) {
    if ($images.Count) {
        git lfs push origin HEAD
        if ($LASTEXITCODE) { throw "LFS push failed" }
    }
    git push origin "HEAD:refs/heads/$branch"
    if ($LASTEXITCODE) { throw "preserve local commit" }
}
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "fetch failed" }
$remote = git rev-parse "origin/$branch"
if ($LASTEXITCODE -or $remote -ne (git rev-parse HEAD)) { throw "remote HEAD mismatch" }
git diff --exit-code "origin/$branch" -- "$prefix"
if ($LASTEXITCODE) { throw "data mismatch" }
git status -sb
Write-Output $remote
```

不要提交原图、模型、优化器、日志、本地路径、临时工程或其他目录。只推 `codex/fbr-005-pure-ramp-5060ti`。最后告知远端提交号、测试数、选用的 CUDA 实现、实际完成的训练数、计时对照是否缺失、验收收据、截图数量、本地工作目录、总耗时与异常。若失败带回第一条失败命令、报错尾部及日志路径。

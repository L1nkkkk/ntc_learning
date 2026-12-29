# FBR-003　交给 Windows 本地 agent 的执行单

请在上次完成 FBR-002 的 RTX 5060 Ti 电脑上执行 `L1nkkkk/ntc_learning` 的 `codex/fbr-003-5060ti` 分支。**全程前台托管，持续等到完整实验结束，验收后只上传本轮数据和脚本生成的 48 张场景图。** 不写实验报告，不改源码、输入材质、协议、步数、种子、阈值、着色器或分辨率，不改驱动。无需重跑 FBR-001、FBR-002、EXP-028。结果即便阴性也要保留。

### 1　先找已有工作树、任务和缓存

检查原仓库的 `git status -sb`、`git remote -v`、`git worktree list`、当前 `run_fbr003.py` 和 Godot 进程。检查远端本实验分支是否已归档 `pc/fbr003/data`。已有进程先接管等待，不要并发启动。若已完成直接复验和核对远端，跳过重复运行。已有未推结果、工作树有修改或远端非快进，务必保留现场，禁止重置、删除缓存或强推。

从原仓库根目录打开 PowerShell，先核对以下示例路径。可用 `git worktree list` 和上次 FBR-002 的执行路径定位旧缓存。`$repo` 是原 Python、Sponza、EXP-028 所在主工作树。`$wt` 为本轮专用工作树，`$work` 为本轮本地缓存。主仓库不用切分支。

```powershell
$ErrorActionPreference = "Stop"
$branch = "codex/fbr-003-5060ti"
$repo = (Get-Location).Path
$parent = Split-Path $repo -Parent
$wt = Join-Path $parent "ntc-fbr003"
$source = Join-Path $parent "ntc-fbr001\pc\runs\fbr001"
$assets = Join-Path $repo "pc\runs\exp025\assets"
$models = Join-Path $repo "pc\runs\exp028"
$py = Join-Path $repo "ntc_lab\.venv\Scripts\python.exe"
$work = Join-Path $wt "pc\runs\fbr003"
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "fetch failed" }
if (!(Test-Path -LiteralPath $wt)) {
    git worktree add --detach $wt "origin/$branch"
    if ($LASTEXITCODE) { throw "worktree failed" }
}
Set-Location -LiteralPath $wt
git status -sb
git log -1 --oneline
git merge-base --is-ancestor 49660bc47ee6501db915b8392768134e7d8e9c98 HEAD
if ($LASTEXITCODE) { throw "wrong FBR-002 base" }
```

已有专用工作树只在确认同仓库、无本地修改、无私有提交且落后时执行 `git merge --ff-only "origin/$branch"`。开始新实验前确认 HEAD 等于远端实验分支。工作盘建议至少 50 GiB 可用，路径尽量短。若 `$work` 不在专用树，也可用例如 `D:\F3`。已有实验必须用原 `$work`，不要另建会话绕过锁。

- `$source` 指向 FBR-001 根目录，或直接指向 `full\00db4f048005e6ad\k6`。四套 floor、weave、column、crest 各 1701 和 1702 的 `P\fit.json` 与 `P\end.npz` 都要在。脚本会核对已存在的 D0、D1。旧文件有问题先定位真正的原目录。
- `$models` 指向 EXP-028 运行根目录，或 `full\997060b99a0efb36\models`。要有全部 21 套的 bc7、reference、tail、b0_full、shift_xr2、FR3。FR1 由脚本从历史 FP16 参数恢复。
- `$assets` 为原 EXP-025 的 Sponza 完整缓存，含 `Sponza.gltf` 和关联文件。使用原 Python 3.12、PyTorch 2.9.1+cu128、NumPy 2.5.5、Pillow 13.0.0、ispc_texcomp 1.0.1、texture2ddecoder 1.0.6、pytest 和 Godot 4.7.2.stable.official.ed1daf0bf。缺 zstandard 时包装脚本会用 uv 只装到本轮工作目录的 deps。若系统里 uv 没上 PATH，先查用户的 `.local\bin`。
- CUDA 和 Vulkan 都要识别 RTX 5060 Ti。保证接电且不休眠，性能采集时关闭会抢 GPU 的游戏、视频和录屏。不要擅自结束用户正在用的应用。不要以 CPU、WARP、llvmpipe 或 `dev` 结果替代正式实验。

### 2　启动完整队列

```powershell
$entry = Join-Path $wt "pc\fbr003\run_windows.ps1"
$opt = @("-Repo",$repo,"-Source",$source,"-Models28",$models,"-Assets",$assets,"-Python",$py,"-Work",$work)
# 若自动发现不了旧 Godot，在下行传原 console.exe 的路径。
# $opt += @("-Godot","D:\...\Godot_v4.7.2-stable_win64_console.exe")
function Invoke-Fbr003Task([string]$TaskName) {
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $entry @opt -Task $TaskName
    if ($LASTEXITCODE) { throw "FBR-003 halted at $TaskName" }
}
Invoke-Fbr003Task "status"
```

先核对 status 中的 PID、状态、缓存和目录。确认没有重复任务后执行一次下行命令。

```powershell
Invoke-Fbr003Task "all"
```

`all` 包括 FBR-001/002/003 测试、check、隔离的真实 1K smoke、完整四阶段和 verify-all。测试必须全过，不允许跳过原生 CUDA。不要把 smoke 的短训练当正式结果。完整任务是长任务。按命令环境提供的前台长会话持续轮询，不使用会被工作区回收的 detached 子进程。看到 `heartbeat`、`F0 1024x1024 all blocks`、`QAT` 或旧 RD 预热较久，先检查 CPU/GPU 占用、日志和进程，不能只凭无新输出判断卡死。

### 3　中断、续跑和依赖失效

- 状态在 `$work\status.json` 与 `$work\progress.log`。人为暂停优先在 `$work` 建立空文件 `pause`，等下一个进度点退出。确认需要继续且任务已停后移走本轮的暂停标记，再用完全相同的路径运行 `all`。
- 每个训练段保存 Adam 与步号，续训段另外保存采样流。已验收的编码、曲线、GPU 任务和场景轮次会复用。未完成的当前导出可能需要从该检查点重新编码。不要清空缓存、更改 `selection.json` 或用已有留出结果重新挑模型。
- `check` 若报告 `BENCH DEPENDENCY MISSING`，先查完整的 EXP-028 工作树与模型缓存。完整命令会在正式训练前提示。若确认只有历史场景对照缺失，仍需依次运行 `Invoke-Fbr003Task "run"`、`"validate"`、`"mobility"` 并 `"verify"`，保留并上传通过的三份归档。旧控制缓存找到后可单独运行 `"bench"` 和 `"verify-all"`。原八份 P 或材质本身缺失时不能重建替代它们。
- 若只有某独立阶段失败，先查日志和环境。保留能完整验收的独立阶段。`validate` 和 `mobility` 只依赖 quality，`bench` 依赖 quality、validation 和旧模型。禁止删掉失败的材质、跳过不好的结果或修改判据。若有代码错误请提供命令、首个失败位置和完整错误末尾，留现场给发起方修。
- `verify` 只核对已封存阶段，`verify-all` 必须四份全部通过。即使脚本报告 `quality_pass=false`，仍应做完验证与上传。保留证据比正向结果更重要。

### 4　仅提交通过的原始数据和截图

成功完成时应有 quality、validation、mobility 各 63 个 `.json.gz` 和一个 `manifest.json`，benchmark 有 55 个 `.json.gz` 和一个 `manifest.json`，另有 screens 下 48 张 PNG，合计 296 个文件。确认 git lfs 可用，PNG 应按仓库已有属性正常推送。不要改 .gitattributes 或遗留未上传的 LFS 对象。下面是完整成功时的操作。某阶段未通过时，只将 `$phases` 改为通过 `verify` 的阶段列表。screens 必须与完整 benchmark 同时提交。

```powershell
$phases = @("quality","validation","mobility","benchmark")
$before = git diff --cached --name-only
if ($before) { throw "unrelated staged files, inspect first" }
$allow = @()
foreach ($phase in $phases) {
    $dir = "pc/fbr003/data/$phase"
    $manifest = Get-Content -LiteralPath "$dir/manifest.json" -Raw -Encoding UTF8 | ConvertFrom-Json
    $allow += "$dir/manifest.json"
    $allow += @($manifest.parts.PSObject.Properties.Name | ForEach-Object { "$dir/$($_).json.gz" })
}
if ($phases -contains "benchmark") {
    git lfs version
    if ($LASTEXITCODE) { throw "Git LFS unavailable" }
    $allow += @(Get-ChildItem -LiteralPath pc/fbr003/data/screens -File -Filter *.png | ForEach-Object { "pc/fbr003/data/screens/$($_.Name)" })
}
if ($phases.Count -eq 4 -and $allow.Count -ne 296) { throw "unexpected count" }
for ($j=0; $j -lt $allow.Count; $j+=30) {
    $batch = $allow[$j..([Math]::Min($allow.Count - 1,$j+29))]
    git add "--" @batch
    if ($LASTEXITCODE) { throw "stage failed" }
}
$pending = @(git diff --cached --name-only)
if (@($pending | Where-Object { $_ -notin $allow }).Count) { throw "non-data changes" }
git diff --cached --stat
if ($pending.Count) {
    git commit -m "data: archive verified FBR-003 Windows measurements"
    if ($LASTEXITCODE) { throw "commit failed" }
    git push origin "HEAD:refs/heads/$branch"
    if ($LASTEXITCODE) { throw "push failed, preserve local commit" }
}
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "remote verification failed" }
git diff --exit-code "origin/$branch" HEAD "--" "pc/fbr003/data"
if ($LASTEXITCODE) { throw "archive differs from remote" }
git rev-parse HEAD
git rev-parse "origin/$branch"
git status -sb
```

禁止上传 `pc/runs`、`.pt`、`.npz`、`.bin`、原纹理、RGB 流、临时工程、Godot 日志或个人路径。不要推 main、pc 或其他实验分支。最终回报远端提交、每阶段收据、测试与计数、设备与总耗时、异常及本地运行目录即可，数据分析留给发起方。

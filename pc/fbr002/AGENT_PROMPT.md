# FBR-002 v1.0　Windows RTX 5060 Ti 本机执行单

请在上次完成 FBR-001 的 Windows 电脑执行 `L1nkkkk/ntc_learning` 的 `codex/fbr-002-5060ti` 分支。全程以前台子进程托管并等待到结束。只回传验收通过的归档，报告由发起方写。本轮复用 24 份 1K 浮点末点，**不要训练任何模型，不要更新驱动或改源码、候选、阈值和预算**。不下载替代素材或模型。

## 1　确认分支、任务和路径

先看 `git status -sb`、`git remote -v`、`git worktree list`、`Get-CimInstance Win32_Process` 中的 `run_fbr002.py` 和 Godot。已有同任务请接管等待。不要重复启动、清理工作树或覆盖未推数据。核对远端是否已有 `pc/fbr002/data/manifest.json` 与 `raw.json`。已有成对归档先运行 `verify` 并按第 4 节处理。只有一份、存在非快进或有未推送结果时先保留现场。核对来源，不得用重置或强推解决。

从原主仓库根目录启动 PowerShell。以下按 FBR-001 的默认并列工作树举例。先查实并替换不符合本机的路径，包括自定义工作盘、空格和中文路径。运行项目原 Python，无需切换主仓库分支。

```powershell
$ErrorActionPreference = "Stop"
$branch = "codex/fbr-002-5060ti"
$repo = (Get-Location).Path
$parent = Split-Path $repo -Parent
$wt = Join-Path $parent "ntc-fbr002"
$prev = Join-Path $parent "ntc-fbr001"
$py = Join-Path $repo "ntc_lab\.venv\Scripts\python.exe"
$assets = Join-Path $repo "pc\runs\exp025\assets"
$oldWork = Join-Path $prev "pc\runs\fbr001"
$old28 = Join-Path $repo "pc\runs\exp028"
$work = Join-Path $wt "pc\runs\fbr002"
git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
if ($LASTEXITCODE) { throw "fetch failed" }
if (!(Test-Path -LiteralPath $wt)) {
    git worktree add --detach $wt "origin/$branch"
    if ($LASTEXITCODE) { throw "worktree failed" }
}
Set-Location -LiteralPath $wt
git status -sb
git log -1 --oneline
git merge-base --is-ancestor 9ced20f14e57787cbe7292f398bc5d6874b79251 HEAD
if ($LASTEXITCODE) { throw "wrong history" }
```

已有专用工作树确认属于该仓库、干净、落后且没有私有提交，才允许 `git merge --ff-only "origin/$branch"`。新运行前确认 HEAD 等于 origin 上本实验分支。保留已有的 ntc-fbr001 和 EXP-028 工作树。

- `$oldWork` 必须指向包含 `full\00db4f048005e6ad\k6` 的**旧运行根目录**，也可直接传这个 k6 目录。优先查上次 `status.json`、`progress.log` 和已知工作树。每个材质和种子均需 J、A、P 的 `end.npz` 和 `fit.json`。D0/D1 成品若缺失，脚本会在新目录重建并核对旧指纹。已有成品校验失败不得丢弃重建。缺少浮点末点请列出具体文件和查找过的目录，不允许从 BC7 反推或重训。
- `$assets` 为原 EXP-025 Sponza 缓存，应含 `Sponza.gltf`。原 Python 3.12、PyTorch 2.9.1+cu128、ispc_texcomp 1.0.1、texture2ddecoder 1.0.6、NumPy、Pillow、pytest、zstandard 以及 Godot 4.7.2.stable.official.ed1daf0bf。原生 Vulkan 与 CUDA 都应为 RTX 5060 Ti。正式主队列预留至少 3 GiB，若晋级准备额外 2 GiB。
- `$old28` 仅晋级后使用。可以指向旧 EXP-028 运行根目录，或直接指向 `full\997060b99a0efb36\models`。该处应包含 floor、weave、column、crest 的真实 BC7、reference、tail、FR3、b0_full、shift_xr2。缺失时仍应完成主归档上传。不得自动补训旧对照。
- 若 Godot 未在标准路径，给 `$opt` 追加 `@("--godot", "实际 console.exe 完整路径")`。目录短一些，避免 Windows 长路径限制。`--work` 始终指向新的专用目录。

## 2　先跑预检与隔离样例

```powershell
$runner = "pc/fbr002/run_fbr002.py"
$opt = @("--source",$oldWork,"--assets",$assets,"--work",$work,"--models28",$old28)
function Invoke-Fbr002Step([string]$step) {
    & $py -u $runner $step @opt
    if ($LASTEXITCODE) { throw "FBR-002 failed at $step" }
}
Invoke-Fbr002Step "status"
```

确认没有已完成归档和活动任务后执行。

```powershell
& $py -m pytest -q -rs pc/fbr002/test_fbr002.py pc/fbr001/test_fbr001.py
if ($LASTEXITCODE) { throw "tests failed" }
Invoke-Fbr002Step "check"
Invoke-Fbr002Step "smoke"
```

测试应全部通过，旧套件两项 CUDA 测试如被跳过先排环境。`check` 必须打印 `CHECK PASSED`。`smoke` 在隔离的 1K 初始化网格完成 14 条导出和 405,632 条原生探针，打印 `SMOKE PASSED`。禁止以 `dev`、模拟 CUDA 或软件 Vulkan 作为本机正式通行证。

## 3　正式前台运行和恢复

```powershell
Invoke-Fbr002Step "run"
Invoke-Fbr002Step "verify"
```

- 先跑红布 J、石雕 P 两份完整样例，随后展开到 24 个末点。按末点执行七种 F6 编码、两个反馈开关。每个点集 336 条记录 × 81 个 LOD。主队列大部分是 CPU BC7 搜索和评测，CUDA 占用低很正常。第一次 ETA 只覆盖编码。
- 持续等待前台返回。不要用 DETACHED_PROCESS 或会回收子进程的短命 Job。`$work\progress.log` 有阶段与心跳，`$work\status.json` 有 PID。可在另一终端运行 `status`。若有 `pause` 标记需查是谁暂停，不能擅自清理。中断后检查无进程，以同参数、同环境重试被中断命令。不得编辑收据、删除验证锁、换工作目录重选留出。
- 验证集锁定唯一配方后才运行留出。`winner J.D0.0` 表示按预定规则回退，属于有效阴性结论。无需启动性能对照。其他赢家自动运行两种子四材质共 16 包原生读回。正式验收必须精确出现 `VERIFIED FBR-002 formal`。
- 在新会话核验完成前不要公开任何旧中间结果。若正式阶段抛错，保留首条异常、命令、日志、会话和未完成产物。外部程序环境问题可以在不更改协议的情况下恢复，不能通过放宽门槛、跳过样本来继续。

## 4　先上传主归档，再判断性能对照

仅在对应 `verify` 成功后上传。下列函数只提交明确列出的文件，提交前确认没有其他暂存内容、源码更改或待处理的归档，确认 origin 正确。每次上推前后核对远端分支，不强推，不新建 PR。重复任务已一致时跳过本次提交。

```powershell
function Publish-Fbr002Pair([string]$folder,[string]$message) {
    $pair = @("pc/fbr002/$folder/manifest.json","pc/fbr002/$folder/raw.json")
    git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
    if ($LASTEXITCODE) { throw "refresh failed" }
    if ((git rev-parse HEAD) -ne (git rev-parse "origin/$branch")) { throw "inspect local and remote commits" }
    git diff --cached --quiet
    if ($LASTEXITCODE) { throw "inspect staging area" }
    git status -sb
    git add -- $pair
    if ($LASTEXITCODE) { throw "stage failed" }
    git diff --cached --stat
    git diff --cached --quiet
    $delta = $LASTEXITCODE
    if ($delta -eq 0) { return }
    if ($delta -ne 1) { throw "diff failed" }
    git commit --only -m $message -- $pair
    if ($LASTEXITCODE) { throw "commit failed" }
    git push origin "HEAD:refs/heads/$branch"
    if ($LASTEXITCODE) { throw "push failed, keep local commit" }
    git fetch origin "refs/heads/$($branch):refs/remotes/origin/$branch"
    if ($LASTEXITCODE) { throw "refetch failed" }
    git diff --exit-code "origin/$branch" -- $pair
    if ($LASTEXITCODE) { throw "remote mismatch" }
    git rev-parse "origin/$branch"
}
Invoke-Fbr002Step "verify"
Publish-Fbr002Pair "data" "data: archive FBR-002 paired 1K BC7 search and feedback"
```

**只有当 winner 不等于 J.D0.0 时才需要下面的性能组。** 同机同驱动、相同会话的 `outputs` 目录和原 EXP-028 四套成品都要在。确认没有其他高 GPU 负载，使用同一电源配置和原 Godot。已有性能归档只做 `verify-bench`，已同步则不重复提交。

```powershell
Invoke-Fbr002Step "bench"
Invoke-Fbr002Step "verify-bench"
Publish-Fbr002Pair "performance" "data: archive FBR-002 Vulkan and Sponza comparison"
git status -sb
```

验收需出现 `VERIFIED FBR-002 performance`。场景加载和 GPU 计时可能较久，原始现场在 `$work\full\<会话>\gpu`。若旧对照实物确实找不到或性能组失败，保留已验收的主提交，回报性能阻塞。主归档通过后不能为获得另一赢家而重跑。

**只上传上述 JSON 对**。保存原图、截图、盲测图、模型、日志、探针和工作树供后续分析，不要提交它们。不写报告。最后返回远端提交号、文件列表、测试数量、设备、主档与性能档校验收据、晋级标签、各阶段墙钟耗时、本地会话目录、截图位置和异常情况。

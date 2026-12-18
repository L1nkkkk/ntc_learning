# 本机 Agent 执行单 · TRAIN-009

请在之前运行 TRAIN-008 的 Windows RTX 5060 Ti 上，用 `L1nkkkk/ntc_learning` 的 **training** 分支，执行 [Shift XR2 分层 BC7 编码实验](README.md)。从查重、测试、预检、缩小版、正式队列到验收和推送一次做完，持续监控到结束。只交两份通过校验的数值文件，研究结论、报告、图表后续由我处理。不要改实验代码、关掉检查、缩小预算、替换材质或调参。实验假设未得到支持也照常上传有效数据。

## 1　准备与查重

先检查工作区、工作树列表和正在运行的进程。已有 TRAIN-009 任务就监控原进程，保持工作目录和版本不变。若已有其他 GPU 训练，避免并发。保留既有缓存、日志和无关改动。优先复用已有 training worktree。若需单独创建工作树，可在原仓库旁执行 `git worktree add ../ntc-training training`，没有本地 training 分支时改用 `git worktree add --track -b training ../ntc-training origin/training`。切到对应工作树根目录继续。

```powershell
git status --short --branch
git worktree list
git fetch origin refs/heads/training:refs/remotes/origin/training refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
```

以下在 training 工作树的仓库根目录执行。若本地已有尚未推送的数据提交，先检查差异并保留它。若存在分叉，先查明，不重置或强推。

```powershell
if ((git branch --show-current) -ne "training") { throw "use training worktree" }
git merge --ff-only origin/training
if ($LASTEXITCODE) { throw "inspect local branch history" }
git log -1 --oneline
git log -1 --oneline -- training/train009/run_train009.py
git merge-base --is-ancestor 87c40398a684f35eb59897d8dd94e129f2dd6e95 HEAD
if ($LASTEXITCODE) { throw "missing TRAIN-008 report dependency" }
git diff --exit-code origin/training -- training/train008 training/train009/*.py
if ($LASTEXITCODE) { throw "local training sources differ" }
foreach ($pin in @("35bf84c43e1f7e5fd29967cf7b349fffa491ab2d","6bd635a27488cd161926731e13760906fedcc8cf")) {
    git cat-file -e "${pin}^{commit}"
    if ($LASTEXITCODE) { git fetch origin $pin }
    git cat-file -e "${pin}^{commit}"
    if ($LASTEXITCODE) { throw "missing pinned commit" }
}
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "training/train009/run_train009.py"
$dest = "training/train009/data"
$opt = @()
```

如果 training 工作树没有虚拟环境，直接将 `$py` 设为原 PC 工作树的 `ntc_lab/.venv/Scripts/python.exe` 绝对路径。复用已有 Python 3.12、CUDA 版 PyTorch、ispc_texcomp、texture2ddecoder、pytest。Godot 自动查找 `%LOCALAPPDATA%/LFNTC/exp021a/tools` 或 PATH 中的 godot。可设 `$opt = @("--assets","原PC工作树的绝对路径/pc/runs/exp025/assets","--godot","Godot_v4.7.2-stable_win64_console.exe 的绝对路径")`，两组参数可独立指定。优先复用 TRAIN-008 或 EXP-025 已有的 71 份 Sponza 资产。缺失文件由脚本自动下载，校验不符时保留旧文件并报告。无需改动 PC 分支或引擎。

```powershell
& $py -u $run status
if ($LASTEXITCODE) { throw "status failed" }
git status --short --branch
```

远端、本机或待推提交已有 `$dest` 时先按第 4 步验收，验收通过后复用，不重复跑。若数据不全或校验失败，保留现场和日志，不能自行删除或覆盖。首次运行确认本地训练源码与远端一致，建议空闲空间 20 GiB 以上，保持桌面图形会话可用，接电并避免休眠。

## 2　按顺序测试和预检

```powershell
& $py -m pytest -q training/train009/test_train009.py training/train008/test_train008.py
if ($LASTEXITCODE) { throw "unit tests failed" }
& $py -u $run check @opt
if ($LASTEXITCODE) { throw "preflight failed" }
& $py -u $run smoke @opt
if ($LASTEXITCODE) { throw "smoke failed" }
```

预期两轮合计 40 项测试通过、`CHECK PASSED` 和 `VERIFIED TRAIN-009 smoke 36 models smoke_only 2 timed`。check 要求 RTX 5060 Ti 和 Godot 4.7.2.stable.official.ed1daf0bf，验证 1K 资产、UV 和原生 BC7。smoke 使用 128²，独立目录，不能上传。失败时保留最后错误及相应 Godot 或 worker 日志位置。

## 3　前台一次运行，持续托管

```powershell
& $py -u $run run @opt
if ($LASTEXITCODE) { throw "inspect TRAIN-009 worker log" }
```

请用支持长时运行的前台命令或可继续轮询的同一终端会话，等待进程真实退出。按 TRAIN-008 历史耗时建议先留 2～3 小时，实际取决于资格筛选、回放和机器负载，不设置这个时长为中止条件。不要用脱离外层任务管理的后台进程。测量期间避免游戏、录屏、其他 GPU 任务及切换电源模式。日志位于 `training/runs/train009/job/`。每隔 10 秒可能显示 `WAIT`，只表示上一次进度输出后经过的时间。CPU 编码、QAT 建表、着色器编译和回放都可能有一段等待。

- 另开终端用同一 Python 运行 `& $py -u $run status` 查看 PID、最近日志和状态。活跃时不要启动第二份。
- 确需暂停时用 `& $py -u $run pause`，等待原进程安全退出。恢复时用相同版本、环境、工作树和参数重发原命令。已完成单元会校验复用。训练会读取最近保存的 Adam 和随机流状态。进入正式计时后，恢复也会重新预热。被打断的单个正式计时模型从原图重来，以免混入恢复开销。
- `validation_failed` 和 `holdout_failed` 都是有效的研究结果。此时跳过配对计时并继续场景回放。只有 `qualified` 才有两次预热和 48 次正式计时。不要凭画质、耗时或中间结果人工选择方案。遇到真实异常先排查路径、设备、资产、空间或进程托管，能在不改实验的前提下恢复就继续。无法恢复时报告精确阶段、最后错误、会话和日志，保留现场。

## 4　验收，只提交两份 JSON

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "archive verification failed" }
git status --short --branch
git diff --cached --stat
```

必须看到 `VERIFIED TRAIN-009 formal 72 models`、下面三种组合之一及末尾的收据。

| 资格 | 独立计时记录 |
|---|---|
| `validation_failed` | `0 timed` |
| `holdout_failed` | `0 timed` |
| `qualified` | `48 timed` |

完整会话在 `training/runs/train009/full/<会话号>/`。保留其中的模型、回放和 `preview/` 下的 44 张 PNG，方便后续看图。

正式结果仅限 `training/train009/data/manifest.json`、`training/train009/data/raw.json`。不要提交模型、源码、原图、截图、日志、运行目录或报告。验收过的归档若尚未提交，且无其他暂存改动，再执行下列命令。已有符合范围的待推提交则直接核对推送条件。

```powershell
$files = @("$dest/manifest.json","$dest/raw.json")
git diff --cached --quiet
if ($LASTEXITCODE) { throw "preserve existing staged changes" }
git add -- $files
if ($LASTEXITCODE) { throw "staging failed" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff check failed" }
$staged = @(git diff --cached --name-only)
if ($staged.Count -ne 2 -or @(Compare-Object $files $staged).Count) { throw "check staged files" }
git commit -m "training: archive TRAIN-009 Shift XR2 BC7 layer and replay measurements" -- $files
if ($LASTEXITCODE) { throw "commit failed" }
```

```powershell
$files = @("$dest/manifest.json","$dest/raw.json")
git fetch origin refs/heads/training:refs/remotes/origin/training
if ($LASTEXITCODE) { throw "fetch failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/training)) {
    if ((git rev-parse "HEAD^") -ne (git rev-parse origin/training)) { throw "inspect branch history" }
    $changed = @(git diff --name-only origin/training HEAD)
    if ($LASTEXITCODE -or $changed.Count -ne 2 -or @(Compare-Object $files $changed).Count) { throw "unexpected commit contents" }
    git push origin HEAD:refs/heads/training
    if ($LASTEXITCODE) { throw "push failed" }
}
git fetch origin refs/heads/training:refs/remotes/origin/training
if ($LASTEXITCODE) { throw "verification fetch failed" }
git diff --exit-code origin/training -- $files
if ($LASTEXITCODE) { throw "remote archive differs" }
git ls-tree -r --name-only origin/training -- $dest
git rev-parse origin/training
git status --short --branch
```

若远端已有相同归档，不重复提交或推送。最后只反馈远端提交 SHA、两文件清单、验收收据、资格状态、计时条数、运行用时和本机预览目录路径。如有异常附阶段与日志路径。无需代写分析或报告。

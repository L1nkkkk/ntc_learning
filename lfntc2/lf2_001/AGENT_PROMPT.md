# 本地 Agent 执行单 · LF2-001

请在之前跑 TRAIN-009 的 Windows 单卡 RTX 5060 Ti 16 GB 上，完成 `L1nkkkk/ntc_learning` 的 [LF2-001](README.md)。全程使用 **lfntc2** 分支。依次完成查重、测试、预检、缩小版、正式实验、验收与数据推送。前台托管到进程退出，长时间运行时保持轮询。**只上传通过正式校验的两份 JSON**。分析、报告、截图和性能结论由研究者另做。

## 1　准备独立工作树

先检查 Git 工作树、当前分支、未提交文件及正在运行的训练和 Godot 进程。已有本实验在运行就监控原任务。不要切走其他工作树的分支，不要覆盖未提交文件。建议留出 12 GiB 以上空间。维持可用的桌面、同一电源模式，避免休眠、游戏、录屏和其他 GPU 任务。

```powershell
git status --short --branch
git worktree list
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2 refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
```

优先复用 `lfntc2` 工作树。没有本地分支时执行 `git worktree add --no-track -b lfntc2 ../ntc-lf2 origin/lfntc2`。已有本地分支但未挂载时执行 `git worktree add ../ntc-lf2 lfntc2`。首次创建用显式远端引用，兼容只跟踪部分分支的旧克隆。切到该工作树根目录，后续均在这里执行。如仓库配置 Git LFS，可在新建工作树时只对当前进程临时设置 `GIT_LFS_SKIP_SMUDGE=1`，本轮从原来的 Sponza 缓存读取素材。

```powershell
if ((git branch --show-current) -ne "lfntc2") { throw "wrong worktree" }
git merge --ff-only origin/lfntc2
if ($LASTEXITCODE) { throw "inspect branch divergence" }
git log -1 --oneline
git log -1 --oneline -- lfntc2/lf2_001/run_lf2.py
git merge-base --is-ancestor 6fa0452220ec0e614a9c6162bde236601b31f5be HEAD
if ($LASTEXITCODE) { throw "wrong parent" }
foreach ($pin in @("35bf84c43e1f7e5fd29967cf7b349fffa491ab2d","6bd635a27488cd161926731e13760906fedcc8cf")) {
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { git fetch origin $pin }
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { throw "missing frozen dependency" }
}
git diff --exit-code origin/lfntc2 -- lfntc2/lf2_001/*.py training/train008 training/train009/*.py
if ($LASTEXITCODE) { throw "changed experiment files" }
$run = "lfntc2/lf2_001/run_lf2.py"
$dest = "lfntc2/lf2_001/data"
$py = "ntc_lab/.venv/Scripts/python.exe"
$opt = @()
```

复用旧工作树的 Python 3.12 环境。若新工作树没有虚拟环境，把 `$py` 改为原 training 或 PC 工作树中 `ntc_lab/.venv/Scripts/python.exe` 的绝对路径。使用 CUDA 版 PyTorch 2.9.1、Pillow、NumPy、ispc_texcomp、texture2ddecoder 和 pytest。不要无故升级驱动或换 PyTorch。Godot 4.7.2 控制台版默认从 `%LOCALAPPDATA%/LFNTC/exp021a/tools` 或 PATH 寻找。

优先定位之前 EXP-025 或 TRAIN-009 使用的 71 个资产。找到后将 `$opt` 设为 `@("--assets","原工作树的绝对路径/pc/runs/exp025/assets")`。必要时追加 `$opt += @("--godot","Godot_v4.7.2-stable_win64_console.exe 的绝对路径")`。不指定资产时脚本会按锁定清单准备并核验缺失文件。每次恢复都传同一组参数。

```powershell
& $py -u $run status
if ($LASTEXITCODE) { throw "status failed" }
git status --short --branch
git log --oneline origin/lfntc2..HEAD
git ls-tree -r --name-only origin/lfntc2 -- $dest
```

若本地或远端已有正式数据，先去第 4 节核验，核验通过就复用。若有未推送数据提交，先检查提交范围再补推。数据不完整、来源不一致或有无关的本地提交时先保留现场，避免覆盖或一并推送。

## 2　测试与预检

**从旧版 `11b0637` 的 906 失败处恢复**　先在原来的 `lfntc2` 工作树中按第 1 节快进远端，确认有 `lfntc2/lf2_001/graph_probe.py`。沿用已找到的 Python、Godot 和素材位置。从下面整套测试重新开始。旧版只执行过失败测试时，无需清理缓存或安装驱动。

```powershell
& $py -m pytest -q -rs lfntc2/lf2_001/test_lf2.py training/train009/test_train009.py training/train008/test_train008.py
if ($LASTEXITCODE) { throw "tests failed" }
& $py -u $run check @opt
if ($LASTEXITCODE) { throw "preflight failed" }
& $py -u $run smoke @opt
if ($LASTEXITCODE) { throw "smoke failed" }
```

记录 `test_cuda_graph_live_inputs` 的状态。它会在独立进程内实际尝试 CUDA Graph，核对 A→B→A 三次回放和一次 Adam 更新后的梯度。只有脚本自行识别的 `CUDA Graph unavailable (906), eager passed` 可作为硬件能力缺失继续，此时 pytest 会显示跳过原因。若提示 `CUDA Graph requires hardware`，请排查 Python 环境和显卡识别。遇到真正的测试失败立即停下，不能使用 `-k` 排除测试或改退出码。

确认 `CHECK PASSED` 和 `VERIFIED LF2-001 smoke`。本机必须识别到同一张 RTX 5060 Ti 和 Godot Vulkan Forward+。缩小版的模型数由批量试探决定，结果留在本地。

## 3　正式队列

```powershell
& $py -u $run run @opt
if ($LASTEXITCODE) { throw "inspect LF2-001 log and last checkpoint" }
```

- 使用能长时间存活、允许轮询的前台终端。可先预留 2～3 小时窗口，实际用时依赖图捕获、批量、B0 复用和计时资格，不要按该窗口中止。避免 PowerShell 后台 Job 或父任务退出时会回收的 detached 子进程。
- 日志保存在 `lfntc2/runs/lf2_001/`。可从另一个终端执行 `& $py -u $run status` 查看工作锁、最近阶段和日志名。`WAIT` 只表示距上一条进度的时间。不要因为一段时间无输出而启动第二份任务。
- 主训练最长每 256 步原子保存 Adam、随机流、步号和权重。确需暂停时在一次保存完成后用 Ctrl+C，确认进程结束后原命令续跑。已验收单元按会话和输入摘要复用。中断的编码、单次独立计时或补跑 B0 从该单元起点重来。中断后保留 `lfntc2/runs/lf2_001`。
- 缩小版和正式队列各自重新探测 Graph。探测使用同步子进程，主进程等待子进程退出时可能连续显示 `WAIT`。若再现 CUDA 906，脚本会保存本地 `graph_rejected.log`，丢弃这次试跑结果并从头重测所有非图路径。以正式 `raw.json` 的 `pilot.checks.graph` 和 `pilot.engine` 确认实际状态。不要手动指定训练器。
- 批量探测遇显存保护停止升档、图路径被自动排除、历史 B0 不匹配触发重训、`validation_failed` 或 `holdout_failed` 均可产生有效结果。以脚本退出码和正式校验为准。不改代码、不减步数、不手动挑选快路径、不用 CPU 代跑正式任务。
- 遇到真实报错先检查路径、依赖、已有进程和磁盘。能在原协议内解决就继续。确实无法恢复时保留现场，回报精确阶段、会话号、日志尾部和退出码，禁止提交部分数据。

## 4　验收和上传

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "archive verification failed" }
git status --short --branch
git diff --cached --stat
```

应看到 `VERIFIED LF2-001 formal`、72 或 74 个 Shift XR2 模型以及收据。`qualified` 对应 12 次计时，另外两种资格结果对应 0 次。另有八个 B0 对照已核验。无加速收益也照常上传。

若原先无正式数据，先核对远端无新数据、暂存区没有无关文件。只提交本次两份 JSON。不要提交权重、图像、缓存、日志、临时文件、实验源码或总结。

```powershell
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2
if ($LASTEXITCODE) { throw "fetch failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/lfntc2)) { throw "inspect new commits first" }
git diff --cached --quiet
if ($LASTEXITCODE) { throw "unexpected staged files" }
git add -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "staging failed" }
$files = @(git diff --cached --name-only)
if (($files -join "|") -ne "$dest/manifest.json|$dest/raw.json") { throw "unexpected file set" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff check failed" }
git commit -m "lfntc2: archive verified LF2-001 RTX 5060 Ti measurements" -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "commit failed" }
git push origin HEAD:refs/heads/lfntc2
if ($LASTEXITCODE) { throw "preserve local commit and inspect remote" }
```

远端已有通过校验的相同数据则跳过上述提交操作。最后核对远端内容。

```powershell
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2
if ($LASTEXITCODE) { throw "remote check failed" }
git ls-tree -r --name-only origin/lfntc2 -- $dest
git diff --exit-code origin/lfntc2 -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "remote data mismatch" }
git log -1 --format=%H origin/lfntc2 -- $dest
git status --short --branch
```

只需回复远端数据提交号、正式校验行、两份文件路径、正式 Graph 探测是否通过、入选训练器、是否复用已有任务以及异常情况。不要另写研究报告。

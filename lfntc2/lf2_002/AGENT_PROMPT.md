# Windows 本地执行单 · LF2-002 教师训练

请在之前执行 LF2-001 的 Windows 单卡 RTX 5060 Ti 16 GB 电脑上，使用 `L1nkkkk/ntc_learning` 的 `lfntc2` 分支完成[本轮教师训练](README.md)。从预检到正式结束全程前台托管。保存全部权重供下一轮蒸馏。只推送通过校验的 `manifest.json` 与 `raw.json`。不做结果分析，不写报告，不改动训练代码和预算。

## 1　定位工作树与环境

先检查 Git 状态、现有训练进程和工作树。若 LF2-002 已在运行，监控原进程并直接从验收继续。保持桌面通电、避免休眠，训练期间尽量避免其他显存和磁盘占用较高的任务。建议预留 10 GiB 可用空间。无需启动 Godot。

```powershell
git status --short --branch
git worktree list
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2 refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
```

优先复用之前的 `lfntc2` 工作树，已有其他工作时不要强制切换、清空或覆盖。若本地没有这个分支，用 `git worktree add --no-track -b lfntc2 ../ntc-lf2 origin/lfntc2` 新建。若本地已存在分支但没有工作树，用 `git worktree add ../ntc-lf2 lfntc2`。切到该工作树仓库根目录执行下列命令。

```powershell
if ((git branch --show-current) -ne "lfntc2") { throw "wrong worktree" }
git merge --ff-only origin/lfntc2
if ($LASTEXITCODE) { throw "inspect divergence" }
git log -1 --oneline
git log -1 --oneline -- lfntc2/lf2_002/run_lf2_002.py
foreach ($pin in @("35bf84c43e1f7e5fd29967cf7b349fffa491ab2d","6bd635a27488cd161926731e13760906fedcc8cf")) {
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { git fetch origin $pin }
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { throw "missing frozen dependency" }
}
$run = "lfntc2/lf2_002/run_lf2_002.py"
$dest = "lfntc2/lf2_002/data"
$py = "ntc_lab/.venv/Scripts/python.exe"
$opt = @()
git diff --exit-code origin/lfntc2 -- lfntc2/lf2_002/*.py lfntc2/lf2_001/*.py training/train008/*.py training/train009/*.py
if ($LASTEXITCODE) { throw "experiment files changed" }
git log --oneline origin/lfntc2..HEAD
git ls-tree -r --name-only origin/lfntc2 -- $dest
```

复用之前的 Python 3.12、PyTorch 2.9.1+cu128、NumPy、Pillow、pytest、ispc_texcomp、texture2ddecoder。当前工作树没有虚拟环境时，将 `$py` 改为原工作树中 `ntc_lab/.venv/Scripts/python.exe` 的绝对路径。优先复用以前的 Sponza 缓存，将 `$opt` 设为 `@("--assets","原工作树的绝对路径/pc/runs/exp025/assets")`，目录内应有 Sponza.gltf。若原缓存不可用，保留空参数，脚本会在当前工作树下载并核对 glTF 和 12 张所需贴图。不要覆盖哈希异常的素材。

```powershell
& $py -u $run status
if ($LASTEXITCODE) { throw "status failed" }
git status --short --branch
```

若远端或工作树已经有正式数据，先核对来源并转到第 3 节。若已有本地数据提交未推送，复核文件列表后再补推。确认没有其他训练进程、工作树冲突、无关本地提交或既有正式数据后，执行下一节。

## 2　前台运行至结束

```powershell
& $py -u $run all @opt
if ($LASTEXITCODE) { throw "inspect the last LF2-002 stage and log" }
```

`all` 使用独立前台子进程依次运行 LF2-002 测试、正式 GPU 预检、真实素材缩小版、完整队列和本机权重验收。任一阶段失败时停止。使用可轮询的长任务终端，持续等待至退出，避免设置短超时。避免 detached、Start-Job 或会回收子进程的临时命令沙箱。

- 测试应执行真实 CUDA 反向和断点恢复。若跳过 `Live CUDA requires a GPU`，检查 Python 与显卡环境。预检需要 `CHECK PASSED`。缩小版需要 `VERIFIED LF2-002 smoke`，包含 23 份快照。
- 完整队列先在 256² 红布与立柱上各试 14 个配置，再运行 1K 红布、立柱、石板路和石雕。每种 1K 材质训练两套教师和 XR2 对照。保持自动选型，出现负结果也按原协议结束并提交。
- 每个分支打印进度和当前模型 ETA。`WAIT` 表示距上一条进度的时间。日志在 `lfntc2/runs/lf2_002/`，`status` 会给出上次日志、会话和步骤。单模型 ETA 不含验证、写盘与后续模型。可在另一个终端执行 `& $py -u $run status`。不要因为等待而启动第二个队列。
- 若用户要求暂停，训练阶段另开终端执行 `& $py -u $run pause`，等待原进程在安全边界保存并退出。暂停产生的中断退出码是预期行为。恢复时传相同 Python、素材路径和参数，重发 `all`。运行中断时也按此恢复。正式训练最多每 500 步或到验证点保存 Adam、权重、步号和采样流，已完成的分支按摘要复用。
- 失败先检查工作目录、缓存、显存、磁盘、驱动和残留进程。可修复的环境问题修复后继续。不能绕过验收、更改源码或用 CPU 代跑正式训练。确实无法恢复时，保留现场，记录命令、阶段、退出码、日志末尾和最后检查点。不要推送半成品。

## 3　验收与仅上传数据

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "archive verification failed" }
& $py -u $run verify-local
if ($LASTEXITCODE) { throw "missing or invalid local models" }
git status --short --branch
git diff --cached --stat
```

预期看到 `LOCAL WEIGHTS OK 64 snapshots` 和 `VERIFIED LF2-002 formal 4 teachers 64 snapshots` 及收据。保留 `lfntc2/runs/lf2_002/full/<会话号>/` 整个目录，尤其是 `index.json` 和所有 `.pt`。若远端已有同一归档而当前机器缺权重，核对原工作树位置并报告情况，避免重跑覆盖。

新产物仅提交两份 JSON。若有未暂存的其他文件，保持原样，不得纳入提交。若已存在相同远端数据，跳过提交和推送。

```powershell
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2
if ($LASTEXITCODE) { throw "refresh failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/lfntc2)) { throw "inspect new commits first" }
git diff --cached --quiet
if ($LASTEXITCODE) { throw "unexpected staged files" }
git add -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "staging failed" }
$files = @(git diff --cached --name-only)
if (($files -join "|") -ne "$dest/manifest.json|$dest/raw.json") { throw "unexpected file set" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff check failed" }
git commit -m "lfntc2: archive verified LF2-002 teacher training measurements" -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "commit failed" }
git push origin HEAD:refs/heads/lfntc2
if ($LASTEXITCODE) { throw "preserve local results and inspect remote" }
```

最后核对远端内容，不能强推。

```powershell
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2
if ($LASTEXITCODE) { throw "remote refresh failed" }
git ls-tree -r --name-only origin/lfntc2 -- $dest
git diff --exit-code origin/lfntc2 -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "remote data mismatch" }
git log -1 --format=%H origin/lfntc2 -- $dest
git status --short --branch
```

只回复远端数据提交号、正式校验行、本地 `index.json` 的绝对路径、两份 JSON 路径、总用时、是否续跑及异常。不要上传图片、模型、缓存和日志。

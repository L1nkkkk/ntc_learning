# Windows 执行单 · LF2-004

请在跑完 LF2-003 的 Windows 电脑上执行 [LF2-004](README.md)，使用 `L1nkkkk/ntc_learning` 的 `lfntc2` 分支。一次跑完 B0 1024 与 B0 913 的训练、编码和 Godot Vulkan 验收，持续轮询到结束。保留所有本机缓存。仅上传通过验收的两份正式数据，后续报告由研究端编写。

## 1　定位原工作树

先核对已有进程、工作树和远端数据。如果 LF2-004 已经在运行，就监控原进程。若已有完整归档，准备好下方路径变量后跳至步骤 4。不要发起重复训练。

```powershell
git status --short --branch
git worktree list
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2 refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git ls-tree -r --name-only origin/lfntc2 -- lfntc2/lf2_004/data
```

优先进入 LF2-003 原工作树。若当前目录属于其他分支，使用 `git worktree list` 找到 `lfntc2` 已有工作树。没有时可从 `origin/lfntc2` 新建独立工作树。不要切换其他人在用的工作树或覆盖其修改。进入目标仓库根目录后运行下列命令。

```powershell
if ((git branch --show-current) -ne "lfntc2") { throw "wrong worktree" }
git merge --ff-only origin/lfntc2
if ($LASTEXITCODE) { throw "inspect divergence" }
git log -1 --oneline
git log --oneline origin/lfntc2..HEAD
git diff --exit-code origin/lfntc2 -- lfntc2/lf2_004/*.py lfntc2/lf2_003 lfntc2/lf2_002 lfntc2/lf2_001/*.py training/train008/*.py training/train009/*.py
if ($LASTEXITCODE) { throw "experiment files changed" }
foreach ($pin in @("35bf84c43e1f7e5fd29967cf7b349fffa491ab2d","6bd635a27488cd161926731e13760906fedcc8cf")) {
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { git fetch origin $pin }
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { throw "missing frozen dependency" }
}
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "lfntc2/lf2_004/run_lf2_004.py"
$dest = "lfntc2/lf2_004/data"
$opt = @()
```

## 2　沿用原环境

- 使用 RTX 5060 Ti 16 GB、Python 3.12.14、PyTorch 2.9.1+cu128、NumPy 2.5.5、Pillow 13.0.0、ispc_texcomp 1.0.1、texture2ddecoder 1.0.6 和原 pytest 环境。优先复用 LF2-003 的解释器，必要时设置 `$py` 为其绝对路径。磁盘初次运行需有 6 GiB 可用空间。保留桌面会话，避免休眠。
- 已有 XR2 对照直接读仓库的 LF2-002、LF2-003 数值归档。无需寻找教师权重、旧 XR2 模型或旧 B0 模型。不要重跑旧实验或运行 `analysis/pilot` 小实验。
- Sponza 素材默认在 `pc/runs/exp025/assets`，可用 `$opt += @("--assets", "含 Sponza.gltf 的原缓存绝对路径")`。程序只补齐缺失的 glTF 和 12 张源图。Godot 4.7.2.stable.official.ed1daf0bf 控制台程序默认查找 EXP-021A 工具目录或 PATH，需要时用 `$opt += @("--godot", "Godot 控制台程序绝对路径")`。无需打开编辑器、TPS 关卡或修改引擎。

```powershell
& $py -u $run status
if ($LASTEXITCODE) { throw "status failed" }
git status --short --branch
```

## 3　一次前台运行

```powershell
& $py -u $run all @opt
if ($LASTEXITCODE) { throw "inspect LF2-004 log and last completed unit" }
```

`all` 依次运行单元测试、正式输入预检、20 份小模型 Smoke、正式 80 份 B0 模型与原机实物验收。看到 `VERIFIED LF2-003 formal 76 Vulkan models` 仅代表历史依赖通过。等到 `VERIFIED LF2-004 formal 80 Vulkan models` 并确认整个进程退出码为零。训练中会反复输出进度，Godot 窗口会多次启动。用可持续等待的长命令终端保持前台进程，切勿用短超时或 detached 任务。

两种双链均在每个材质上从头训练 3,000 步 L3，再沿同一轨迹追加 6,000 步 L11。每 500 步写断点，已验收的单元可以复用。不得改动训练预算、随机种子、模型、门槛或 Shader。预检若报告原图、Mip、初始化或 UV 不一致，先复核原解释器、设备、缓存与版本，不替换摘要。

另一个终端可用 `& $py -u $run status` 查看进度。只有用户要求暂停时才发 `& $py -u $run pause`，等待本单元结束。暂停或外部中断后，用原命令、相同解释器和路径恢复，复用已有收据。日志和进度在 `lfntc2/runs/lf2_004/`，`last.json` 指向最近任务日志。若校验失败，保留现场，记录失败单元、异常、堆栈与日志路径，不上传半成品。

## 4　验收与上传

如果归档来自远端且本机没有该会话，只做 `verify` 和远端一致性检查，不重新训练。新产生的归档必须在原机同时通过以下两项验收。

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "portable verification failed" }
& $py -u $run verify-local @opt
if ($LASTEXITCODE) { throw "local verification failed" }
git status --short --branch
git diff --cached --stat
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2
if ($LASTEXITCODE) { throw "remote refresh failed" }
git ls-tree -r --name-only origin/lfntc2 -- $dest
```

预期 `VERIFIED LF2-004 formal 80 Vulkan models` 和相同收据。保留本机 `lfntc2/runs/lf2_004/full/<会话前16位>/`。远端已有相同数据就跳过提交与推送。如果当前机器只拿到了远端归档而没有本地实物，做 `verify` 并明确说明本地校验未完成，不重复跑。如果仅有已验收的本地数据提交，先核对其文件和分支再补推。

仅在远端没有本轮归档、分支与远端同步且暂存区为空时提交新数据。保留其他未提交修改。远端若已变化先检查差异，避免覆盖和强推。

```powershell
if ((git rev-parse HEAD) -ne (git rev-parse origin/lfntc2)) { throw "inspect branch before upload" }
if (@(git diff --cached --name-only).Count) { throw "unrelated staged files" }
git add -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "staging failed" }
$files = @(git diff --cached --name-only)
if (($files -join "|") -ne "$dest/manifest.json|$dest/raw.json") { throw "unexpected file set" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff check failed" }
git commit -m "Archive LF2-004 paired dual-chain continuation and Vulkan measurements" -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "commit failed" }
git push origin HEAD:refs/heads/lfntc2
if ($LASTEXITCODE) { throw "preserve local results and inspect remote" }
```

最后复查远端。

```powershell
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2
if ($LASTEXITCODE) { throw "remote refresh failed" }
git diff --exit-code origin/lfntc2 -- "$dest/manifest.json" "$dest/raw.json"
if ($LASTEXITCODE) { throw "remote data mismatch" }
git log -1 --format=%H origin/lfntc2 -- $dest
git status --short --branch
```

只回复远端数据提交号、正式校验行、两份 JSON 路径、本地 `index.json` 绝对路径、总用时、是否续跑及异常。不写研究报告，不提交权重、原图、截图、缓存或日志。

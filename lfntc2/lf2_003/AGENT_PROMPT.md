# Windows 执行单 · LF2-003

请在完成 LF2-002 教师训练的原 Windows 电脑上执行 [LF2-003](README.md)。仓库 `L1nkkkk/ntc_learning`，分支 `lfntc2`。一轮跑完 A、B、C、同源 B0 和 Godot 读回，持续等到结束。只上传通过验收的 `manifest.json` 和 `raw.json`，由研究端分析。保留 LF2-002 的全部权重及本轮所有本地缓存，不修改代码、步数、门槛、种子或 Shader。

## 1　定位原工作树

先核对已有进程、工作树和远端数据。如果 LF2-003 已经在运行，就监控原进程。若已有完整归档，跳到步骤 4。不要发起重复训练。

```powershell
git status --short --branch
git worktree list
git fetch origin refs/heads/lfntc2:refs/remotes/origin/lfntc2 refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git ls-tree -r --name-only origin/lfntc2 -- lfntc2/lf2_003/data
```

优先进入 LF2-002 原工作树。若当前目录属于其他分支，使用 `git worktree list` 找到 `lfntc2` 已有工作树。没有时可从 `origin/lfntc2` 新建独立工作树。不要切换其他人在用的工作树或覆盖其修改。进入目标仓库根目录后运行下列命令。

```powershell
if ((git branch --show-current) -ne "lfntc2") { throw "wrong worktree" }
git merge --ff-only origin/lfntc2
if ($LASTEXITCODE) { throw "inspect divergence" }
git log -1 --oneline
git log --oneline origin/lfntc2..HEAD
git diff --exit-code origin/lfntc2 -- lfntc2/lf2_003/*.py lfntc2/lf2_002 lfntc2/lf2_001/*.py training/train008/*.py training/train009/*.py
if ($LASTEXITCODE) { throw "experiment files changed" }
foreach ($pin in @("35bf84c43e1f7e5fd29967cf7b349fffa491ab2d","6bd635a27488cd161926731e13760906fedcc8cf")) {
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { git fetch origin $pin }
    git cat-file -e "$($pin)^{commit}"
    if ($LASTEXITCODE) { throw "missing frozen dependency" }
}
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "lfntc2/lf2_003/run_lf2_003.py"
$dest = "lfntc2/lf2_003/data"
$opt = @()
```

## 2　复用原权重和环境

- 原始归档为 `23fe151`。会话目录为 `lfntc2/runs/lf2_002/full/d758fb5c7b89e187`。其中要有 `index.json`，以及 `main/{weave,column,floor,crest}/` 各自的 `warm.pt`、`xr2/step1500.pt`、`xr2/step3000.pt`、`xr2/step6000.pt`、`base/step6000.pt` 和 `large/step6000.pt`。脚本只读这些输入。权重不在 Git 中，缺失时先检查 `git worktree list` 和原机训练目录。若在其他位置，执行 `$opt += @("--teachers", "实际会话目录绝对路径")`，参数指向包含 `index.json` 的目录。
- 沿用原训练机 RTX 5060 Ti 16 GB、Python 3.12、PyTorch 2.9.1+cu128 及原 NumPy、Pillow、pytest、ispc_texcomp、texture2ddecoder。必要时把 `$py` 改为原工作树的解释器绝对路径。默认素材目录为 `pc/runs/exp025/assets`。可通过 `$opt += @("--assets", "原 Sponza 缓存绝对路径")` 指向含 `Sponza.gltf` 的目录。脚本只补齐缺少的 glTF 和 12 张源图。
- Godot 需 `4.7.2.stable.official.ed1daf0bf` 的控制台版，脚本会查 EXP-021A 的默认工具目录和 PATH。未找到时用 `$opt += @("--godot", "原 Godot 控制台 exe 绝对路径")`。无需打开编辑器或 TPS 关卡。保留交互式桌面，关闭休眠，至少预留 3 GiB 本地磁盘。
- 哈希异常时确认使用同一台电脑、同一解释器和源图。浮点重建可能依赖平台。不要改哈希、跳过检查、替换模型或重新训练教师。只有在用户机器上通过正式预检后才继续。

```powershell
& $py -u $run status
if ($LASTEXITCODE) { throw "status failed" }
git status --short --branch
```

## 3　一次前台运行

```powershell
& $py -u $run all @opt
if ($LASTEXITCODE) { throw "inspect LF2-003 log and last completed unit" }
```

`all` 依次运行本轮单元测试、24 份输入预检、128² 单材质 19 个模型的独立 Smoke、正式四材质 76 个模型及本地实物验收。Smoke 使用独立小模型，不占用正式权重。使用可持续轮询的长命令终端，保持前台进程，等到结束。不要使用 detached、Start-Job、短超时或会在命令返回后清理子进程的方式。Godot 独立窗口会多次出现。

另一个终端可用 `& $py -u $run status` 查看进度。只有用户要求暂停时才发 `& $py -u $run pause`，等待本单元结束。暂停或外部中断后，用原命令、相同解释器和路径恢复，复用已有收据。日志和进度在 `lfntc2/runs/lf2_003/`，`last.json` 指向最近任务日志。若校验失败，保留现场，记录失败单元、异常、堆栈与日志路径，不上传半成品。

## 4　验收与上传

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

预期 `VERIFIED LF2-003 formal 76 Vulkan models` 和相同收据。保留本机 `lfntc2/runs/lf2_003/full/<会话前16位>/`。远端已有相同数据就跳过提交与推送。如果当前机器只拿到了远端归档而没有本地实物，做 `verify` 并明确说明本地校验未完成，不重复跑。如果仅有已验收的本地数据提交，先核对其文件和分支再补推。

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
git commit -m "lfntc2: archive verified LF2-003 BC7 and Vulkan measurements" -- "$dest/manifest.json" "$dest/raw.json"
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

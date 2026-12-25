# 本机 Agent 执行单 · EXP-027 / LRO

在跑过 EXP-026 或 LF2-004R 的 Windows RTX 5060 Ti 电脑上完成本次实验。使用 `L1nkkkk/ntc_learning` 的 `pc` 分支。请自行检查环境、查找模型、执行、等待、验收并上传完整数据。只回传收据和状态，后续报告由我完成。**无需训练，不修改实验代码或原始缓存，不换驱动，不替换缺失模型，不运行 Mac 实验。**

## 1　同步和查重

从仓库根目录执行。先看 `git status -sb`、`git remote -v`、`git worktree list`、正在跑的 Python / Godot 进程和 `pc/runs/exp027/status.json`。有本轮活动进程时等待该任务，避免更新运行中的工作区。旧心跳未必代表仍在运行，核对 PID 和命令行。其他 GPU 密集任务结束后再开始正式计时。

优先复用已有 `pc` 工作树。若只有 `lfntc2` 工作区，保留它和模型，另用 `git worktree add` 建立独立的 `pc` 工作树。保留本地改动，不清理缓存，不强制切换。确认本地分支和 origin 后执行下列命令。任一步返回非零立即检查原因。

```powershell
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git merge --ff-only origin/pc
if ($LASTEXITCODE) { throw "inspect branch history" }
git status -sb
git log -1 --oneline
git log -1 --oneline -- pc/exp027/run_exp027.py
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "pc/exp027/run_exp027.py"
$opt = @()
```

复用 EXP-026 或 LF2-004 的 Python 3.12 解释器，可将 `$py` 改为那个工作树的绝对路径。沿用 PyTorch/CUDA、NumPy、Pillow、ispc_texcomp、texture2ddecoder、pytest 和 Godot 4.7.2.stable.official.ed1daf0bf。缺依赖先找已有环境。`$opt` 可按实际路径添加以下参数，不要原样复制示例路径。

- `$opt += @("--godot", "Godot 控制台版 exe 的绝对路径")`。默认会在本机 LFNTC/exp021a/tools 和 PATH 下寻找。
- `$opt += @("--assets", "完整 Sponza 原缓存绝对路径")`。优先 `pc/runs/exp025/assets`，应含 `Sponza.gltf`。原流程校验 71 个文件，仅补缺失项。
- `$opt += @("--models", "另一工作树或某个模型缓存根目录")`，可重复。默认按 `git worktree list` 查 `lfntc2/runs/lf2_003`、`lfntc2/runs/lf2_004`、`pc/runs/exp026/models`。如果是独立 clone，请主动补路径。优先 LF2-003 的 `joint-alc` 与 LF2-004 的 `full-joint-alc`，备选为同批 EXP-026。每种配置要有 floor、weave、column、crest 四套 1024² 的 seed 0 文件，八份 ID 必须属于同一批。

```powershell
& $py -u $run status @opt
if ($LASTEXITCODE) { throw "status failed" }
```

如果远端或本地已有完整 `pc/exp027/data/`，跳至第 3 节复核，避免重复运行。只有部分归档时先保留现场，检查运行目录中的 `archive` 和状态，不要覆盖文件。如果没有完整模型，先查 Windows 上原实验的各个工作区和可访问的本机备份，补 `--models` 再预检。仍缺失时回传缺失键和搜索路径，不要自动重训。

## 2　一次执行

至少留 2 GiB 可用磁盘，保持显示桌面可用和电源模式稳定。**前台运行并等到结束**。用可持续读取的长命令会话或同一终端轮询，避免 detached / Job Object 被回收。正式数据不在性能分析器下跑。

```powershell
& $py -m pytest -q pc/exp027 pc/exp026/test_exp026.py
if ($LASTEXITCODE) { throw "tests failed" }
& $py -u $run check @opt
if ($LASTEXITCODE) { throw "preflight failed" }
& $py -u $run smoke @opt
if ($LASTEXITCODE) { throw "smoke failed" }
& $py -u $run run @opt
if ($LASTEXITCODE) { throw "inspect the last RD or viewport log" }
```

`check` 应显示所选模型和 `CHECK PASSED`。`smoke` 使用合成权重、缩小场景与独立归档。`run` 会依次执行 AF、相机掩码、四材质低秩筛选和 Vulkan 读回/计时，然后跑 8 轮 × 4 方案的双路线视口。每 25 秒有心跳，可用另一终端执行 `status`。程序很长时间没有刷新时查进程和对应路径下的 `godot.log`，不能只凭一次无输出判失败。

同机同版本意外中断时，在确认没有残留进程后重新执行原命令，自动复用验收过的材质和视口。不要并行重开。如果同一错误持续复现，请保留失败阶段、终端末尾和日志位置。不要删掉失败样本、放宽阈值、用其他 GPU 冒充正式实机或上传半套结果。

## 3　验收和上传

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "receipt failed" }
git fetch origin pc
if ($LASTEXITCODE) { throw "fetch failed" }
git status -sb
git log --oneline origin/pc..HEAD
git diff --cached --name-only
```

必须得到 `VERIFIED formal`。已有同一归档就跳过重复提交。未提交的数据必须在同一实验代码上生成。重新检查远端，若有冲突或其他待推内容，保留现场并说明。硬件计数器需要单独采集，原机已有可用工具和权限时按 [计数器说明](tools/README.md) 另存本地，告知日志位置。缺少工具或权限时如实保留 `not_collected`，不改变设置或编造数字。

只有当暂存区干净、当前分支为 `pc`、推送范围仅含本轮已验收归档时才执行以下步骤。已存在本轮待推提交可直接复核后推送。

```powershell
git add -- pc/exp027/data/manifest.json pc/exp027/data/raw.json
git diff --cached --check
if ($LASTEXITCODE) { throw "staged check failed" }
git diff --cached --name-only
git commit --only -m "pc: archive EXP-027 paired Vulkan, Chain and AF measurements" -- pc/exp027/data/manifest.json pc/exp027/data/raw.json
if ($LASTEXITCODE) { throw "check existing commit" }
git push origin HEAD:refs/heads/pc
if ($LASTEXITCODE) { throw "inspect remote head" }
git fetch origin pc
git diff --exit-code origin/pc -- pc/exp027/data/manifest.json pc/exp027/data/raw.json
if ($LASTEXITCODE) { throw "remote verification failed" }
git rev-parse origin/pc
git status -sb
```

最终只回复远端提交号、GPU/驱动、模型组、测试与正式收据、上传文件数、跳过项、计数器状态及异常。不要生成报告或提交二进制、模型、原图、日志、缓存和无关文件。

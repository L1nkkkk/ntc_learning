# Windows 本地执行单 · EXP-028

请在之前执行 EXP-027 的 Windows RTX 5060 Ti 电脑上完成本轮实验，持续等到结束。研究仓库为 `L1nkkkk/ntc_learning`，分支 `pc`。可读取本地 LF2 模型缓存。用前台进程并持续托管，不通过 DETACHED_PROCESS 或后台 Job 启动。只上传校验过的原始数值和场景截图，分析报告由发起方完成。

## 1　同步、查重、预留空间

- 先查正在运行的 Python / Godot 进程、`pc/runs/exp028/status.json`、工作树和未提交改动。已有活动任务就接管等待，避免再开一份。只用干净的 `pc` 工作树，保留其他分支的训练缓存和用户改动。必要时另建工作树。
- 从仓库根目录执行。每条外部命令均检查退出码，有异常先停在失败阶段、查日志并保留现场。不要自行修改实验代码、阈值、数据、材质顺序、预算和环境驱动。测试和正式实验分目录保存。
- 全量包含 84 份神经部署包。如果能复用原有 8 份，则新训 76 份。预留至少 35 GiB 空间和数小时独占 GPU 的时间。若其他盘空间更充裕，统一追加 `--work D:\...`，所有命令保持同一路径。正式计时期间关闭录屏、游戏和高 GPU 负载任务，保留相同电源配置。

```powershell
git status -sb
git remote -v
git worktree list
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch pc failed" }
git merge --ff-only origin/pc
if ($LASTEXITCODE) { throw "inspect local history" }
git log -1 --oneline -- pc/exp028/run_exp028.py
git cat-file -e '6bd635a27488cd161926731e13760906fedcc8cf^{commit}'
if ($LASTEXITCODE) { git fetch origin 6bd635a27488cd161926731e13760906fedcc8cf }
if ($LASTEXITCODE) { throw "missing pinned TRAIN-001 history" }
$py = (Resolve-Path ntc_lab/.venv/Scripts/python.exe).Path
$run = "pc/exp028/run_exp028.py"
$opt = @()
```

若当前工作树没有 `.venv`，把 `$py` 设为运行过 EXP-027 或 LF2-004 的现有 Python 3.12 CUDA 环境绝对路径。确认 PyTorch 可见 RTX 5060 Ti。若仅缺 `zstandard`，使用 `uv pip install --python $py zstandard==0.25.0`，不要同步或升级现有 Torch。使用 Godot `4.7.2.stable.official.ed1daf0bf`。脚本会搜索 `%LOCALAPPDATA%/LFNTC/exp021a/tools` 和 PATH，可按需补参数。

```powershell
# $opt += @("--godot", "已有 Godot 控制台 exe 的绝对路径")
# $opt += @("--assets", "含 Sponza.gltf 的 exp025/assets 绝对路径")
# $opt += @("--models", "另一个 lfntc2 工作树或模型目录的绝对路径")
# $opt += @("--work", "D:\LFNTC\runs\exp028")
& $py $run status @opt
& $py -m pytest -q pc/exp028/test_exp028.py
if ($LASTEXITCODE) { throw "tests failed" }
```

若已有 `pc/exp028/data/manifest.json`，直接执行下方 `verify`，核对本地和远端，已完整上传则跳过重跑与重复提交。旧状态文件可能过期，结合 PID、进程命令行和心跳判断。若本地只有未推送数据，先保护好它们再同步。

## 2　前台执行

```powershell
& $py -u $run check @opt
if ($LASTEXITCODE) { throw "check failed" }
& $py -u $run smoke @opt
if ($LASTEXITCODE) { throw "smoke failed" }
& $py -u $run run @opt
if ($LASTEXITCODE) { throw "inspect saved stage and logs" }
& $py -u $run verify
if ($LASTEXITCODE) { throw "verify failed" }
```

- `check` 核对 71 个固定源文件、21 套 1K PBR、TRAIN-001 历史代码、设备和 LF2 缓存。若提示 0 份可复用，先查同机的独立 clone 和旧工作树，补上 `--models` 再检查。只接受 EXP-027 清单中的完整八份 LF2 导出。确实没有时，脚本可按统一预算训练全部 84 份。不要拿 EXP-026 权重替代。
- `smoke` 使用两套真实材质的 128² 缩图，跑短训练、编码、Vulkan、视口计时、截图和验收。`run` 才执行正式 1K。状态约每 25 秒更新。长任务按环境允许的最长时间托管等待和轮询，勿因一段时间没有终端输出就中断。
- 如需根据用户要求暂停，在工作目录建立空文件 `pause`。到保存点后进程退出。恢复前移走该标记，重新执行同一条命令。无论系统中断还是用户暂停，都先确认原进程和 Godot 子进程已结束。L3 与 L11 每 500 步保存模型、Adam 和采样状态。编码中断从已保存的浮点模型重做该套编码，已验收的模型、独立读回、完整画质组、遮罩和各计时轮次均可复用。不要删除 `pc/runs`。
- 失败时只回复失败阶段、最后错误、运行目录、相应 `godot.log` 和可恢复进度。不要上传残缺数据。所有实验性能结果都保留，包括比传统 BC7 慢的配置。

## 3　只提交通过验收的 32 个文件

确认 `VERIFIED EXP-028 formal`，并检查分支和工作区。只允许 `pc/exp028/data/manifest.json`、`raw.json` 和 `screenshots` 下 5 个机位各 6 张 PNG。原图、特征、模型、运行目录、日志、CSV、摘要和其他文件全部留在本机。提交前逐项核对文件列表。

```powershell
$files = @("pc/exp028/data/manifest.json","pc/exp028/data/raw.json")
$files += @(Get-ChildItem pc/exp028/data/screenshots -Recurse -File -Filter *.png | ForEach-Object { Resolve-Path -Relative $_.FullName })
if ($files.Count -ne 32) { throw "expected 32 files" }
git add -- $files
if ($LASTEXITCODE) { throw "staging failed" }
git diff --cached --check -- pc/exp028/data
if ($LASTEXITCODE) { throw "staged check failed" }
git diff --cached --name-only
git commit --only -m "pc: archive EXP-028 Sponza coverage, GPU measurements and renders" -- $files
if ($LASTEXITCODE) { throw "check existing commit" }
git push origin HEAD:refs/heads/pc
if ($LASTEXITCODE) { throw "inspect remote head, never force push" }
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git diff --exit-code origin/pc -- pc/exp028/data
if ($LASTEXITCODE) { throw "remote mismatch" }
git rev-parse origin/pc
git status -sb
```

最后只回复远端提交、GPU 和驱动、复用与新训套数、测试结果、正式验收收据、上传文件数、运行目录、总耗时和异常。无需代写报告。

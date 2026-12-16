# 本地 Agent 提示词 · PC EXP-016

请在 Windows 上执行 `L1nkkkk/ntc_learning` 的 `pc` 分支实验 EXP-016。负责拉取代码、检查环境、运行、监控、校验和上传原始数据，跟踪到远端提交确认完成。不要修改训练设置或实验代码，不写报告、不分析胜负、不启动后续实验。脚本已入库，无需附件。

## 1. 获取代码

在仓库根目录用 PowerShell 分段执行。先确认 origin 指向 `L1nkkkk/ntc_learning`。保留已有工作。遇到冲突、无关暂存文件、额外本地提交或实验代码本地变更时，先说明现状，不要覆盖。如果已有本轮任务运行，直接监控，期间不要切换分支或改动脚本。每条外部命令检查退出码。

```powershell
git remote get-url origin
git status --short --branch
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE -ne 0) { throw "fetch failed" }
git show-ref --verify --quiet refs/heads/pc
if ($LASTEXITCODE -eq 0) {
    git switch pc
} elseif ($LASTEXITCODE -eq 1) {
    git switch -c pc origin/pc
} else { throw "branch check failed" }
if ($LASTEXITCODE -ne 0) { throw "switch failed" }
git merge --ff-only origin/pc
if ($LASTEXITCODE -ne 0) { throw "fast-forward failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "inspect local commits" }
git log -1 --oneline
$runner = "pc/exp016/run_exp016.py"
$py = "ntc_lab/.venv/Scripts/python.exe"
```

阅读 `pc/exp016/README.md` 及 `pc/EVALUATION.md`。若远端已经有本轮七份数据，先执行第 4 节的 verify，确认后直接回报现有提交，不重复运行或提交。

## 2. 环境和预检

复用 EXP-015 的 Python 3.12、CUDA PyTorch、NVIDIA OpenGL 4.3 及 BC7 环境。若没有上述虚拟环境，在 `ntc_lab` 下执行 `uv sync --frozen --extra validation`，然后返回仓库根目录。缺少 BC7 或 GL 依赖时执行 `uv pip install --python $py -r ntc_lab/requirements-exp012.txt`。如仅缺 pytest，在此环境补齐 pytest。保留 CUDA 版 PyTorch。正式运行不需要 ASTC 工具。

```powershell
& $py $runner status
```

看到 running 时核对本轮日志和 `pc/runs/exp016/job/current.json` 的 options，避免重复启动。如果已有本地 `pc/exp016/data/` 结果，跳到第 4 节核验，勿覆盖。从旧版 `acc476e` 的着色器编译失败恢复时，请先快进到含 UBO 修复的 pc 分支。保留旧的 smoke 缓存和日志，新版按代码指纹自动隔离。首次启动或更新后依次运行以下命令。

```powershell
& $py -m pytest -q pc/exp016/test_exp016.py
if ($LASTEXITCODE -ne 0) { throw "tests failed" }
& $py -u $runner check --prepare-missing
if ($LASTEXITCODE -ne 0) { throw "preflight failed" }
& $py -u $runner smoke
if ($LASTEXITCODE -ne 0) { throw "smoke failed" }
```

检查 `GLSL PREFLIGHT PASSED: 80 programs (std140 vec4)`、`CHECK PASSED`、`SMOKE PASSED` 和预期显卡。预检包括 9、10 通道的 check 与 full 模式。若再次出现驱动编译或输出校验错误，保留完整报错、配置名、通道数、模式和驱动版本，勿跳过 mlp32、切换 CPU 或修改驱动设置。

若有多块 GPU，检查 CUDA 与 OpenGL 的设备名。素材默认在 `datasets/pbr_exp003/`，`--prepare-missing` 只补齐缺失素材并核验来源。如使用自定义素材目录，check、start 和续跑都加相同的 `--pbr-root <绝对路径>`。脚本会自动核对 EXP-015 浮点检查点的逐层哈希，缺失或不符时在本轮工作目录重建。无需手工拷贝权重。

## 3. 正式运行并监督到结束

为减少计时干扰，避免同时启动其他 GPU 重负载作业，保留用户正在进行的进程。正式运行不要加 `--smoke`。

```powershell
& $py $runner start --prepare-missing
if ($LASTEXITCODE -ne 0) { throw "start failed" }
& $py $runner status
```

- 启动命令只负责后台登记。每 30–60 秒执行一次 `& $py $runner status`，持续跟踪到完成。在状态中查看日志路径、当前材质、模型序号、阶段和保存步数。向用户简短更新进度。局部 ETA 只涵盖当前训练阶段。
- 正式范围为 3 份 256² 材质，每材质 20 个冻结解码器、9 个固定网格训练和 9 个联合训练，共 114 条模型记录。每个模型测 41 个 LOD。每份材质的 20 个冻结配置另测 6 个 1440p 场景，每场景 11 轮。
- `WAIT` 为心跳。暂时没有新训练行时，结合 GPU 活动、日志与检查点时间判断。暂停用 `& $py $runner pause`，等状态变为 `paused`。用户要求暂停时，等用户明确继续再恢复。意外中断后确认旧进程已退出，用原来的 start 参数恢复。会复用兼容的训练检查点，评测和计时会重新执行。
- 若宿主不保留后台进程，确认没有活跃 worker 后，在长时终端执行 `& $py -u $runner run --prepare-missing`，直接跟踪终端。status 和 pause 只针对后台任务。
- 看到 `failed` 时检查日志与退出原因。解决环境问题后原样续跑。不要更改协议、放宽阈值、删缓存、跳样本或用 CPU 生成正式结果。若无法解决，保留现场并报告失败步骤、日志路径与最后的错误。

## 4. 校验并上传七个原始文件

```powershell
& $py $runner verify
if ($LASTEXITCODE -ne 0) { throw "verification failed" }
$meta = Get-Content -Raw -Encoding UTF8 pc/exp016/data/run.json | ConvertFrom-Json
$meta | Select-Object experiment, smoke, revision, cuda_gpu, invocation_seconds
$meta.gl
$meta.materials.PSObject.Properties | ForEach-Object {
    "$($_.Name) B0=$($_.Value.backbones.B0.source) G2=$($_.Value.backbones.G2.source)"
}
```

必须得到 `VERIFIED`，且 `smoke=false`，CUDA 与 GL 为预期硬件。核对行数如下。

| 文件 | 数据行 |
|---|---:|
| models.csv | 114 |
| quality.csv | 4,674 |
| pairs.csv | 2,166 |
| boundary.csv | 456 |
| timings.csv | 3,960 |

任何字段或行数异常均不上传。若七个文件已在远端，校验后直接报告。新结果只提交以下七份，模型、缓存、日志、素材、图表和报告留在本地。若分支已推进，先核对差异，绝不强推或重置历史。

```powershell
$files = @("run.json","manifest.json","models.csv","quality.csv","pairs.csv","boundary.csv","timings.csv") |
    ForEach-Object { "pc/exp016/data/$_" }
if ((git branch --show-current) -ne "pc") { throw "unexpected branch" }
if ($meta.revision -ne (git rev-parse HEAD)) { throw "inspect original run revision" }
git diff --cached --quiet
if ($LASTEXITCODE -ne 0) { throw "inspect existing staged files" }
git add -- $files
if ($LASTEXITCODE -ne 0) { throw "staging failed" }
$staged = @(git diff --cached --name-only)
if ($staged.Count -ne 7 -or (Compare-Object $files $staged)) { throw "inspect staged paths" }
git diff --cached --stat
git commit -m "Upload verified PC EXP-016 BC7 decoder and GPU measurements" -- $files
if ($LASTEXITCODE -ne 0) { throw "commit failed" }
git push origin HEAD:refs/heads/pc
if ($LASTEXITCODE -ne 0) { throw "push failed" }
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE -ne 0) { throw "remote check failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) { throw "remote head differs" }
git log -1 --oneline
```

不要修改 main 或创建 PR。只回报分支、远端 commit、显卡、训练起点复用或重建情况、实际耗时、五张表行数及校验结果。若经历暂停，区分最后一次调用耗时与整个任务耗时。若推送失败，明确说明本地提交和远端状态。

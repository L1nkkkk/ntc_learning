# 本地执行单 · TRAIN-001 首轮

在 `L1nkkkk/ntc_learning` 的 `training` 分支执行 [TRAIN-001 预试](PILOT.md)，直到校验完成并推送原始数据。只做 913 合成验收、256² 简单地板复核、1K 简单地板 R/S 对照和脚本内置的选块消融。不要扩展到其他种子、材质、2K、4K、独立计时和游戏回放。不要修改源码、配置、阈值、训练预算或素材。只需报告运行状态、校验与提交信息，分析和出图交给后续会话。

## 1. 保护工作区，同步训练分支

使用之前执行 EXP-021A/021B 的 Windows 交互桌面和 RTX 5060 Ti，保持供电和桌面会话。仓库通常在 `$HOME\Dev\ntcLab`。从研究仓库根目录执行。确认 origin 地址、工作区与暂存区状态。检查同一克隆有没有使用中的 PC 或训练任务，尤其是 `training/runs/train001/pilot/job/current.json`。有 TRAIN-001 活动任务时使用现有入口的 `status` 并继续监督。其他实验正在使用该克隆时保护现场，避免切换分支或占用同一 GPU。

以下针对没有活动任务的干净工作区。每条命令都检查退出码。遇到已有本地结果先保护并核验，禁止 reset、clean、强推或覆盖文件。原克隆里被忽略的模型和虚拟环境应继续保留。

```powershell
git remote get-url origin
git status --short --branch
git fetch origin refs/heads/training:refs/remotes/origin/training
if ($LASTEXITCODE) { throw "fetch training failed" }
git show-ref --verify --quiet refs/heads/training
if ($LASTEXITCODE -eq 0) {
    git switch training
} elseif ($LASTEXITCODE -eq 1) {
    git switch -c training --track origin/training
} else {
    throw "inspect refs"
}
if ($LASTEXITCODE) { throw "switch failed" }
git merge --ff-only origin/training
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne (git rev-parse origin/training)) { throw "inspect local changes" }
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "training/train001/run_train001.py"
$data = "training/train001/data/pilot"
$env:PYTHONUTF8 = "1"
```

读当前分支的本文件和 `PILOT.md`。若远端已有完整的三个文件，直接运行 `& $py -u $run verify`，成功便返回提交号与收据，不重复训练或推送。若上次只完成本地校验，确认会话及远端无冲突后只补上传。缺文件、旧版本归档或不明的本地提交需要先查明来源。

## 2. 使用原环境

复用 `ntc_lab/.venv`，之前版本为 Python 3.12、PyTorch 2.9.1+cu128。缺环境时在 `ntc_lab` 下使用 `uv sync --frozen --extra validation --extra bcn` 并返回根目录。仅按缺失项参考 [021B 依赖说明](../../pc/exp021b/AGENT_PROMPT.md)，保留已有 CUDA 版 torch。不要运行旧实验。确认 Godot `4.7.2.stable.official.ed1daf0bf` 和导入完毕的 TPS Demo `a82f15448e9b015440d3bbdf5e10801b260c4e9f`。默认安装目录 `$env:LOCALAPPDATA\LFNTC\exp021a`。安装目录不同时给 `check`、`smoke`、`run` 一致地传入 `--base`，或显式给定 `--project` 和 `--godot` 绝对路径。

```powershell
nvidia-smi
& $py -c "import torch,pytest,ispc_texcomp,texture2ddecoder; print(torch.__version__,torch.cuda.get_device_name(),torch.cuda.mem_get_info())"
if ($LASTEXITCODE) { throw "check CUDA and Python" }
& $py -u $run status
if ($LASTEXITCODE) { throw "inspect status" }
```

## 3. 前台等待至结束

确认无活动任务。每一步通过后自动执行下一步。不使用脱离终端的后台任务。长命令用支持持续轮询的前台会话托管，保持同一进程，等待完成。

```powershell
& $py -m pytest -q training/train001
if ($LASTEXITCODE) { throw "tests failed" }
& $py -u $run check
if ($LASTEXITCODE) { throw "preflight failed" }
& $py -u $run smoke
if ($LASTEXITCODE) { throw "smoke failed" }
& $py -u $run run
if ($LASTEXITCODE) { throw "pilot interrupted or failed" }
& $py -u $run verify
if ($LASTEXITCODE) { throw "verification failed" }
```

- `check` 检查输入和实际 GPU，在 Godot Vulkan 上读回 B0 913 合成模型。`smoke` 使用独立的小尺寸合成数据，检验训练、恢复、BC7、Vulkan、锁定与留出。都不会发布正式数据。
- `run` 先复核三份 256² B2 模型。随后执行四条 1K 轨迹，合计 12,000 个浮点步、8 个主部署点和 2、4 或 6 个选块对照。实际触发数量由预设条件决定。`VERIFIED TRAIN-001 pilot` 和收据才表示正式预试验收成功。
- 日志在 `training/runs/train001/pilot/job/`，本地会话在 `training/runs/train001/pilot/full/<会话前16位>/`。`WAIT` 只表示上次更新后经过的时间。另一个终端用 `& $py -u $run status` 观察。不根据几分钟没有输出判定卡死。
- 需要暂停时执行 `& $py -u $run pause`，等原进程退出。再次执行相同的 `run` 从已有保存点恢复。浮点每至多 100 步保存，另存 1,500 与 3,000 步，部署以检查点及其配套对照为恢复单位。意外中断先确认没有残留进程，再恢复。出现历史偏差、读回超限、OOM 或归档异常时停止并保留现场，附失败命令、阶段、会话、日志尾部和可用的 `failure.json`，不降档、不跳样、不提交未验收结果。

## 4. 只推送三份验收后的原始数据

确认工作区只有以下新增文件。保持 `training` 分支。不要上传 `runs/`、原图、模型、训练状态、日志、截图、图表或报告。不要运行 `summarize001.py`。若远端已前移，先核对新提交与同名归档，避免混合不同版本或覆盖数据。

```powershell
$files = @("$data/manifest.json", "$data/raw.json", "$data/spatial.json")
git status --short --untracked-files=all
git fetch origin refs/heads/training:refs/remotes/origin/training
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne (git rev-parse origin/training)) { throw "inspect remote" }
if ((git branch --show-current) -ne "training") { throw "wrong branch" }
git add -- $files
if ($LASTEXITCODE) { throw "stage failed" }
$staged = @(git diff --cached --name-only)
if ($staged.Count -ne 3 -or (Compare-Object $files $staged)) { throw "unexpected staged content" }
git diff --cached --stat
git commit -m "training: archive verified TRAIN-001 simple-floor pilot measurements"
if ($LASTEXITCODE) { throw "commit failed" }
git push origin HEAD:refs/heads/training
if ($LASTEXITCODE) { throw "preserve local commit and inspect remote" }
git fetch origin refs/heads/training:refs/remotes/origin/training
if ($LASTEXITCODE -or (git rev-parse HEAD) -ne (git rev-parse origin/training)) { throw "confirm uploaded commit" }
git diff --exit-code origin/training -- $files
if ($LASTEXITCODE) { throw "uploaded files differ" }
& $py -u $run verify
if ($LASTEXITCODE) { throw "final verify failed" }
git rev-parse HEAD
git status --short --branch
```

最终返回分支、远端提交号、GPU 与显存容量、测试和校验状态、主模型与附加对照数量、收据、会话目录、是否续跑和异常情况。保留本机模型与尾图供后续复核。

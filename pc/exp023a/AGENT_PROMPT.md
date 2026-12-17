# 本机 Agent 执行单 · EXP-023A

在原来完成 EXP-021B、EXP-022A 的 Windows RTX 5060 Ti 上，拉取 `L1nkkkk/ntc_learning` 的 `pc` 分支，阅读 [实验说明](README.md)，完成预检、冒烟、正式采集、验收和原始数据上传。持续跟踪至完成。无需总结结果、制作图表或撰写报告。

## 一　检查现场并同步

使用原来的 PowerShell 工作区、`ntc_lab/.venv/Scripts/python.exe`、驱动 616.56、Godot `4.7.2.stable.official.ed1daf0bf` 和 `%LOCALAPPDATA%\LFNTC\exp021a` 下的 TPS Demo。若在其他位置，给 `check`、`smoke` 和 `run` 传入同样的 `--base` 或 `--godot` 和 `--project`。保留原来的 torch、ispc_texcomp、texture2ddecoder 和 cvvdp 0.5.7。至少另留 10 GiB 可用磁盘空间。

**需要原 B2 缓存。** 保留 `pc/runs/exp021b/full/4111bad69d94b9e3/` 的 `b2/<材质>/256/{B0_256,G2_256}`、原尺寸 `b3`、`images/native` 及各自的权重、特征链、校验记录和参考图。若缓存缺失，先找原工作区或已有备份。禁止把 B3 头当成 B2 起点，不重建旧正式模型，不改旧归档、脚本、校验器、材质、引擎或预算。

从仓库根目录先检查 `git remote get-url origin`、`git status --short --branch`、`git diff --cached --name-only` 和已有 `pc/runs/exp023a/job/current.json`。如本轮已运行，用 `status` 跟踪原进程，不重复启动或更新运行中的代码。确认没有其他 GPU 作业，保留用户改动。遇到其他暂存内容、冲突或未识别的本地提交先查明，不强推、不重置。若仅有本轮三个文件的待推提交，核对父提交和文件清单后从第四步继续。

```powershell
$py = "ntc_lab/.venv/Scripts/python.exe"
$run = "pc/exp023a/run_exp023a.py"
if ((git branch --show-current) -ne "pc") { throw "Use original pc checkout" }
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git merge --ff-only origin/pc
if ($LASTEXITCODE) { throw "inspect local changes" }
git log -1 --oneline
& $py -u $run status
if ($LASTEXITCODE) { throw "status failed" }
```

已有 `pc/exp023a/data` 时直接从第四步验收，已推送且完全相同则报告现有提交。没有归档时要求 `HEAD` 与 `origin/pc` 相同，再进入第二步。

## 二　预检与冒烟

```powershell
& $py -m pytest -q pc/exp023a/test_exp023a.py pc/exp022a/test_exp022a.py pc/exp021b/test_exp021b.py pc/exp021b/replay/test_replay.py pc/exp022a/analysis/test_summary22.py
if ($LASTEXITCODE) { throw "tests failed" }
& $py -u $run check
if ($LASTEXITCODE) { throw "check failed" }
& $py -u $run smoke
if ($LASTEXITCODE) { throw "smoke failed" }
```

确认 `B4 CAMERA PASSED 120/120`、`CHECK PASSED` 和 `VERIFIED EXP-023A smoke`，冒烟应为 `models=20 LOD=820 clips=1`。冒烟用合成素材，在隔离目录复用或补建合成缓存。正式输入、依赖和设备由预检核对。失败则保留现场，按第五步回传。

## 三　正式运行与续跑

```powershell
& $py -u $run run
if ($LASTEXITCODE) { throw "keep checkpoints and inspect first EXP-023A error" }
```

保持图形桌面可用。使用**前台长命令**，轮询同一个 PowerShell 会话，直到进程结束。Windows Job Object 会在宿主提前退出时回收进程，避免脱离式启动。无 `launch` 或 `start` 步骤。

- 正式顺序为 72 个 256² 对照、48 个原尺寸模型、AF1 四个镜头。最后一个模型为 `Projection 120/120`，每镜头最后一组为 `G2_FR`。本轮不采 GPU 计时，不运行旧实验的训练入口。
- `WAIT` 是存活提示。4K 编码、Godot 编译、视频评分可能较久。另开终端可执行 `& ntc_lab/.venv/Scripts/python.exe -u pc/exp023a/run_exp023a.py status` 查看阶段和日志，勿因长时间等待而中断。
- 仅用户要求暂停时执行同入口 `pause`，等到安全点。意外掉线先查 `status` 和进程，确认已退出后在相同环境再次运行 `run`。按模型、验证记录和回放分支续跑。明确校验失败时停止，禁止反复重跑直到偶然过线。

## 四　验收并只上传三份原始记录

期望看到 `VERIFIED EXP-023A formal` 及 `models=120 LOD=4920 clips=4`。即使候选画质退步也要完整上传。禁止提交缓存、图片、视频、原始材质、模型、日志、衍生报告或无关改动。新开终端先重新定义 `$py`、`$run`。

```powershell
& $py -u $run verify
if ($LASTEXITCODE) { throw "formal verification failed" }
$files = @(
    "pc/exp023a/data/manifest.json"
    "pc/exp023a/data/models.json"
    "pc/exp023a/data/quality.json"
)
git status --short --branch
git diff --exit-code -- pc/exp021b pc/exp022a pc/exp023a
if ($LASTEXITCODE) { throw "tracked changes need inspection" }
if (@(git diff --cached --name-only).Count) { throw "preserve existing staged changes" }
git add -- $files
if ($LASTEXITCODE) { throw "stage failed" }
git diff --cached --check
if ($LASTEXITCODE) { throw "diff check failed" }
git diff --cached --stat
$staged = @(git diff --cached --name-only)
if ($LASTEXITCODE -or @($staged | Where-Object { $_ -notin $files }).Count) { throw "unexpected staged files" }
if ($staged.Count) {
    if ($staged.Count -ne 3) { throw "inspect partial archive" }
    git commit -m "pc: archive EXP-023A projection and Godot quality data" -- $files
    if ($LASTEXITCODE) { throw "commit failed" }
}
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "remote verification failed" }
if ((git rev-parse HEAD) -ne (git rev-parse origin/pc)) {
    if ((git rev-parse HEAD^) -ne (git rev-parse origin/pc)) { throw "remote advanced or extra local commits" }
    $changed = @(git diff --name-only origin/pc HEAD)
    if ($LASTEXITCODE -or $changed.Count -ne 3 -or @($changed | Where-Object { $_ -notin $files }).Count) { throw "unexpected commit" }
    git push origin HEAD:pc
    if ($LASTEXITCODE) { throw "push failed, no force push" }
}
git fetch origin refs/heads/pc:refs/remotes/origin/pc
if ($LASTEXITCODE) { throw "fetch failed" }
git diff --exit-code origin/pc -- $files
if ($LASTEXITCODE) { throw "remote data mismatch" }
git ls-tree -r --name-only origin/pc -- pc/exp023a/data
git rev-parse origin/pc
git status --short --branch
```

## 五　回传

成功只回复设备、驱动、代码 SHA、测试和预检结果、正式验收整行、远端 SHA、三个文件是否与远端一致、工作区状态、本地会话目录及异常。失败则保留 `pc/runs/exp023a/job/` 和 `pc/runs/exp023a/full/<会话>/` 或 `smoke/<会话>/` 的现场，回传最早错误、失败命令及退出码、材质、尺寸、方案或镜头、最近进度和具体日志路径。未通过验收不得上传部分数据。

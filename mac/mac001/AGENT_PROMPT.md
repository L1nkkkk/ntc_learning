# 本机执行单 · MAC-001

请在 MacBook M4 的本机图形桌面上，用 `L1nkkkk/ntc_learning` 的 `mac` 分支完成 [Metal 预检](README.md)。你负责同步、运行、验收、上传两个 JSON 和确认远端。请等到结束。无需训练、跑场景或写报告。不要修改探针或验收标准，不要切换正在工作的 `pc` 或 `training` 工作区。

## 1. 独立工作区

若已有独立的 `mac` 工作区，先检查 `git status -sb`、`git worktree list`、`git remote -v` 与现有任务。保留本地改动及已有结果，确认同步安全后用 `git fetch origin mac` 和 `git merge --ff-only origin/mac` 更新。新机器可另建精简副本。

```bash
git clone --filter=blob:none --single-branch --branch mac --sparse https://github.com/L1nkkkk/ntc_learning.git ntc-mac
cd ntc-mac
git sparse-checkout set mac
git status -sb
git log -1 --oneline
```

以下命令均从仓库根目录执行。确认当前分支为 `mac`，远端为指定仓库。已有待推提交时先核对它只含下方两个结果文件。若远端已有完整归档，直接复核并返回提交号。已有本轮任务运行时等待它完成。遇到分叉、冲突或不完整归档时保留现场，不做重置、覆盖或强推。

## 2. 预检与运行

使用 [Godot 4.7.2 官方标准版](https://godotengine.org/download/archive/4.7.2-stable/)。脚本会搜索应用程序目录和 PATH，可通过 `export GODOT="/Applications/Godot.app/Contents/MacOS/Godot"` 指向正确的二进制。缺少应用时可按本机权限从官方获取，保留系统安全设置。

```bash
bash mac/mac001/run.sh test
bash mac/mac001/run.sh run
bash mac/mac001/run.sh verify
```

逐条检查返回值。测试应为 `22/22 passed`。如果这台 M4 已用独立预检包跑过，且原目录完整，可用 `bash mac/mac001/run.sh import "$HOME/Downloads/M4-Texture-Probe/result.json"` 替代第二条。已有 `data/` 时只运行测试和复核即可。

GPU 运行使用 Metal，保留实际窗口，不加 `--headless`，不换 Vulkan、模拟器或软件解码。出现 `MAC-001 VERIFIED` 且复核退出码为 0 时允许归档。核对 `gpu`、`driver`、RGBA8 对照和七个格式的状态。**两项布尔值即使为 false 也须如实保留**。不要为得到 true 重跑或更改数据。若校验失败，保留 `mac/runs/mac001/`，回传失败步骤、错误和日志位置，停止上传。

## 3. 只上传两个文件

推送前重新拉取远端引用并核对差异。若远端已收到本轮相同结果，复核后一并跳过提交和推送。若远端有不同结果或待推范围包含其他工作，暂停并说明。对于从远端当前提交新生成的结果，按以下顺序执行。

```bash
git fetch origin mac
git status --short --branch
git log --oneline origin/mac..HEAD
git diff --cached --name-only
git add -- mac/mac001/data/manifest.json mac/mac001/data/result.json
git diff --cached --check
git diff --cached --name-only
git diff --cached -- mac/mac001/data/
```

确认暂存区仅有下列两个文件、当前分支为 `mac`，并确认没有其他待推提交后继续。遇到失败立即停止。仅有已验收的本轮待推提交时跳过重复提交。

```bash
git commit --only -m "mac: archive MAC-001 Metal texture probe on M4" -- mac/mac001/data/manifest.json mac/mac001/data/result.json
git push origin HEAD:refs/heads/mac
git fetch origin mac
git rev-parse origin/mac
git diff --exit-code origin/mac -- mac/mac001/data/manifest.json mac/mac001/data/result.json
git status --short --branch
```

最终只回传远端提交号、上传文件数、Godot 版本、GPU、驱动、复核结果、七个格式各自的状态及两项布尔值。日志、运行副本、独立包和缓存均留在本机。若未完成，明确尚未完成的步骤。

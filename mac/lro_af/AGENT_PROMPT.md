# 本机执行单 · M4，MAC-001 与 LRO-AF

在 MacBook M4 的图形桌面上运行。只做同步、实测、复核和上传数据，等到任务结束。Windows 实验可独立进行。不要修改实验代码、切换已有 PC 工作区、清理现场、提交报告或强推。

1. 找到 `L1nkkkk/ntc_learning` 的独立 `mac` 工作区。先检查 `git status -sb`、`git remote -v`、`git worktree list` 和正在运行的 Godot 任务。已有本轮任务时等待。已有结果时只复核。有未提交工作或分叉时保护现场。没有工作区时按 [MAC-001 安装说明](../mac001/AGENT_PROMPT.md) 第 1 节建一个。下面均从仓库根目录执行，逐条核对退出码。

```bash
git fetch origin mac
git merge --ff-only origin/mac
git log -1 --oneline
python3 --version
```

2. 使用 Godot 4.7.2 官方标准版和 Python 3.9+ 标准库。可设置 `export GODOT="/Applications/Godot.app/Contents/MacOS/Godot"`。先检查已有 MAC-001，原始探针结果可按原执行单导入。测试和复核使用原脚本。保留阴性结果。两阶段在同一工作区完成。

```bash
bash mac/mac001/run.sh test
bash mac/mac001/run.sh run
bash mac/mac001/run.sh verify
python3 mac/lro_af/test_af.py
python3 mac/lro_af/run_af.py run
python3 mac/lro_af/run_af.py verify
```

3. 确认 `MAC-001 VERIFIED`、`LRO-AF-M4 VERIFIED` 和设备为 Apple M4、Metal。图形测量需真实窗口。严禁用 Vulkan、软件模拟或离线测试数据顶替。某个阶段已验收而另一阶段失败时保留日志，独立上传已验收的完整文件对。不要将未通过的阶段放入提交。

4. 重新 `git fetch origin mac`，检查远端是否有新归档。只在本地基于相同远端、暂存区无其他改动且文件确实新增时提交。已在远端的文件对跳过。

```bash
git add -- mac/mac001/data/manifest.json mac/mac001/data/result.json mac/lro_af/data/manifest.json mac/lro_af/data/raw.json
git diff --cached --name-only
git commit -m "mac: archive verified M4 format and AF probe measurements"
git push origin HEAD:mac
git fetch origin mac
git diff --exit-code origin/mac -- mac/mac001/data mac/lro_af/data
git rev-parse origin/mac
```

最后只回复设备、两份收据、提交号、上传文件数及异常日志位置。模型、游戏素材、截图、临时项目、脚本改动和分析均留在本地。

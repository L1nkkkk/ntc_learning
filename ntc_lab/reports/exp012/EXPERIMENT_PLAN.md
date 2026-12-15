# EXP-012 · FNTC 原生 GPU 解码与瓶颈诊断

本轮在同一台桌面机上比较 Affine FNTC 双纹理 B0、G2、G2 + β、C-SCA8 和 C-SCA8 + β。先测明白跨组比例、像素分布和工作集大小对耗时的影响。由本地 Agent 负责运行、核验、上传数据，后续单独分析。

## 本地 Agent 执行单

1. 在原来的 `ntc_learning` 克隆中保留 `ntc_lab/.venv`、`ntc_lab/runs` 和 `datasets`。获取并切换到 `codex/exp012-gpu`，仅快进更新。不要丢弃或提交用户的其他修改。下文所有命令都在 `ntc_lab` 目录执行。
2. 复用上次的 CUDA PyTorch 环境，安装额外依赖。机器接通电源，退出其他占用 GPU 的任务。逐条执行，上一条成功才继续。

```powershell
uv pip install -r requirements-exp012.txt
uv run --no-sync python run_exp012.py check
uv run --no-sync python run_exp012.py start
```

3. `check` 会实际测试 CUDA、OpenGL、计时查询、采样和纹理读回。缺少 ASTC 扩展时会记录原因，继续 RGBA8、BC7。若识别成核显或软件渲染，先检查 Python 的显卡设置。全新环境可按 [README](../../README.md) 建好 Python 3.12、CUDA 版 Torch 和 astcenc。
4. `start` 登记后马上返回。间隔约 30 至 60 秒查询一次，直到 `completed`。状态命令退出码 0 只代表查询成功。进度会列出材质、模型、训练步数、当前阶段 ETA、ASTC mip 或 GPU 测试场景。`WAIT` 只表示一段时间没有进度事件。日志保存在 `runs/exp012_job/`。

```powershell
uv run --no-sync python run_exp012.py status
```

5. 如需暂停，用 `uv run --no-sync python run_exp012.py pause`。状态转为 `paused` 后再次 `start`。补训按阶段与训练步保存模型、优化器和随机状态。已完成的材质与格式组合可复用，未完成的组合重新计时。若宿主清理后台进程而出现 `interrupted`，确认旧进程已退出后可在可持续运行的终端执行 `uv run --no-sync python -u -m ntc_lab.exp012 --prepare-missing`。如遇 `failed` 请保留日志并回传错误，禁止用测试数据顶替。
6. 仅在正式运行完成后执行以下命令。校验失败时停止上传，保留现场。通过后只向同一分支推送这五个文件。

```powershell
uv run --no-sync python run_exp012.py verify
if ($LASTEXITCODE -ne 0) { throw 'EXP-012 validation failed' }
if ((git branch --show-current) -ne 'codex/exp012-gpu') { throw 'Check the branch' }
$files = 'run.json','manifest.json','models.csv','quality.csv','timings.csv' | ForEach-Object { "reports/exp012/data/$_" }
git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'git add failed' }
git commit --only -m "Upload verified EXP-012 GPU measurements" -- $files
if ($LASTEXITCODE -ne 0) { throw 'Check the commit and existing results' }
git push origin HEAD:refs/heads/codex/exp012-gpu
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git rev-parse HEAD
git ls-remote --heads origin codex/exp012-gpu
```

核对本地和远端 SHA 一致后只回复提交哈希。无需出结论、绘图或写报告。请保留原始 CSV，勿用表格软件重存。不要上传模型、图片、运行日志或缓存。

## 实验协议

- 复用 EXP-011B 的 Stone、Ground、Metal，256²、seed 0。检查并按需补齐 EXP-010 的 L3 G2、L3 mean α=0.2 六份检查点。B0 使用 EXP-008 的双纹理结构，新训 256² 和 128² 两条金字塔。三种骨干均按 L3 训练 1500 步、ASTC 6×6、两次各 250 步回拟合、中间一次选块。B0 沿用双纹理的整数 LOD 选块，G2 系沿用含连续 LOD 的选块。训练预算对齐，选块目标有差别。
- β 沿用 EXP-011B 的 8192 个拟合 UV，分模型在 1→2、3→4 各自选择。两组带 β 的对照与各自的线性版本共享完全相同的 GPU 纹理。独立测试取原测试流前 4096 个点，23 个 LOD，真值按原始 LOD 采样。核对从实际上传纹理读回后计算的 PyTorch 结果与 GL 输出，覆盖全部 9 或 10 个通道。允许固定点过滤舍入，逐 LOD 通道绝对误差均值上限 0.005，P99 上限 0.025。
- [GLSL 4.30 计算着色器](../../src/ntc_lab/exp012.comp) 使用显式 LOD，8×8 工作组，FP32 计算。B0 两次三线性采样，第二条链使用 max(LOD−1, 0)。G2 系用单纹理整数层双线性采样，跨组时插值两对特征。全部输出经 clamp 和法线归一化后加权写回一个 float，保证通道参与计算。
- 主测试在 1080p 和 1440p 各测 16 种场景。固定 LOD、0 到 5 的连续斜坡、随机 UV，以及 25%、50%、75% 跨组比例下的整组分布和组内混合。UV 和 LOD 独立构造，适合拆分影响因素。每组先预热 3 次，再做 11 轮随机顺序配对。每次记录同一对 GL 时间戳之间连续 6 次 dispatch 的总纳秒，含相同的 SSBO 屏障，上传、回读与编译在区间外。
- Stone 另测只写回、合成输入的解码计算、只采样、B0 改为最近 mip 等对照。另用 256² 和 4096² 合成 RGBA8 纹理观察局部访问与随机访问的差异。这些对照能提示瓶颈来源，无法直接给出 TMU、ALU、带宽或分支发散的硬件利用率。计算着色器微基准没有覆盖像素着色器的隐式导数、各向异性过滤和完整帧开销。
- RGBA8 来自已训练网格的 U8 部署映射。BC7 和可用时的 ASTC 6×6 都从该映射重新编码，用于格式对照，画质包含二次编码损失。GL 支持某种格式也不能说明驱动内部的存储实现。桌面数据仅适用于实测设备，移动端需另测。

## 原始数据

| 文件 | 内容 |
|---|---|
| `run.json` | 驱动、工具版本、训练预算、B0 阶段记录、输入与权重哈希、β、尺度、中心、采集时间与会话 |
| `models.csv` | 上传的纹理净载荷、部署参数字节、合计 bpp 和纹理指纹，未计驱动分配对齐 |
| `quality.csv` | 每个材质、格式、模型和 LOD 的 GL 画质与参考实现误差 |
| `timings.csv` | 逐轮原始计时。单次毫秒为 `gpu_ns / batch / 1e6`。以 suite 分开主测试、诊断对照、合成工作集 |
| `manifest.json` | 前四个文件的 SHA-256 与表行数，按 LF 统一换行 |

只支持 RGBA8 与 BC7 时应有 30 条模型记录、690 条画质记录、11506 条计时。若支持 ASTC，分别为 45、1035、17171 条。校验逐项核对场景、顺序、轮次、数值、配对与哈希。

需要全部重测而保留训练模型时可用 `uv run --no-sync python run_exp012.py start --prepare-missing --fresh`。开发自检用 `uv run --no-sync python run_exp012.py smoke`，合成材质结果仅保存在 `runs/exp012_gpu/smoke/`，正式校验会拒绝该数据。

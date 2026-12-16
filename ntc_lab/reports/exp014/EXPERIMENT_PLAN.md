# EXP-014 · D1 大纹理 GPU 计时与连续 LOD 画质

本轮检验 [EXP-013](../exp013/REPORT.md) 的一个预测。在 LOD 1.5 和连续斜坡上，D1 避免了 G2 对最高分辨率层的访问，这能否降低 GPU 解码耗时？同时检查 D1 在 LOD 0.5 的代价，以及 D1_Bias 与 G2 + β 的画质、载荷和速度。

本地 Agent 负责执行、校验和上传原始数据。请保留日志和检查点，暂不写报告、不做结论。

## 本地 Agent 执行单

在 Windows 上复用原来的 `ntc_learning` 克隆、`ntc_lab/.venv`、`runs` 和 `datasets`。接通电源，尽量减少其他 GPU 负载。以下 PowerShell 命令分段执行，任何一步报错就停止后续步骤并反馈错误。不要清理用户已有修改、重置分支或强推。

### 1. 获取脚本

在仓库根目录执行。如果已在目标分支，可直接获取并快进。若本地分支有额外提交，先保留现场，避免把无关改动推送到实验分支。

```powershell
$branch = "codex/exp014-d1-gpu"
git fetch origin "refs/heads/${branch}:refs/remotes/origin/$branch"
if ($LASTEXITCODE -ne 0) { throw 'Fetch failed' }
git show-ref --verify --quiet "refs/heads/$branch"
if ($LASTEXITCODE -eq 0) { git switch $branch } else { git switch -c $branch "origin/$branch" }
if ($LASTEXITCODE -ne 0) { throw 'Switch failed' }
git merge --ff-only "origin/$branch"
if ($LASTEXITCODE -ne 0) { throw 'Fast-forward failed' }
if ((git rev-parse HEAD) -ne (git rev-parse "origin/$branch")) { throw 'Check local commits' }
Set-Location ntc_lab
```

### 2. 预检和启动

之后所有命令都从 `ntc_lab` 执行。复用 [EXP-012 的附加依赖](../../requirements-exp012.txt)。新电脑缺少 Python 3.12 CUDA 环境时，先按 [README](../../README.md) 建立环境。仓库已包含 Windows 版 astcenc。EXP-013 的独立 CPU 环境无需改动。

```powershell
if (!(Test-Path ".venv/Scripts/python.exe")) {
    uv sync --frozen --extra validation
    if ($LASTEXITCODE -ne 0) { throw 'Setup failed' }
}
uv pip install --python .venv/Scripts/python.exe -r requirements-exp012.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependencies failed' }
uv run --no-sync python run_exp014.py check
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
uv run --no-sync python run_exp014.py start
```

预检要求 CUDA 与 NVIDIA 桌面 OpenGL 4.3，测试纹理上传、读回、时间戳和 D1 两种着色器。缺少 ASTC 扩展时将记录原因，通过 astcenc 编解码测量画质，保留 RGBA8 与 BC7 的 GPU 计时。

`start` 登记进程后会返回。默认按需恢复缺失的素材，优先读取与本次训练配置和输入哈希一致的 EXP-012 B0 与 EXP-010 G2。没有旧模型时会在本次目录内补训，不依赖 C-SCA8 检查点。首次运行通常需要训练 6 份 D1 系模型，若两个基线全部缺失则共 12 份。

### 3. 监控和恢复

每隔约 30 到 60 秒单独查询一次，直到第一行显示 `EXP-014 completed`。状态查询的退出码只说明查询是否成功。无需在一个终端中持续等待整轮实验。

```powershell
uv run --no-sync python run_exp014.py status
```

- 日志和锁位于 `runs/exp014_job`。训练显示阶段、步数和该阶段 ETA。`WAIT` 表示本阶段仍未产生新进度。4096² BC7 编码可能有较长间隔，它在计时区间之外。
- 如需暂停，执行 `uv run --no-sync python run_exp014.py pause`，看到 `paused` 后再次 `start`。训练保存模型、优化器与随机状态，已完成的材质和格式组合按哈希复用。中断时所在的计时组合会重新测量。
- 若显示 `interrupted`，先确认旧进程已退出。在能保留进程的终端重新启动，或使用 `uv run --no-sync python -u run_exp014.py run --prepare-missing` 前台续跑。若显示 `failed`，保留错误与日志，不要上传未完成数据。
- 仅需要重新采集全部时间时使用 `uv run --no-sync python run_exp014.py start --prepare-missing --fresh`，模型仍会复用。

### 4. 校验并仅上传五个文件

```powershell
uv run --no-sync python run_exp014.py verify
if ($LASTEXITCODE -ne 0) { throw 'Verification failed' }
$branch = "codex/exp014-d1-gpu"
if ((git branch --show-current) -ne $branch) { throw 'Check branch' }
$files = 'run.json','manifest.json','models.csv','quality.csv','timings.csv' | ForEach-Object { "reports/exp014/data/$_" }
git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'Stage failed' }
git commit --only -m "Upload verified EXP-014 GPU timings and LOD quality data" -- $files
if ($LASTEXITCODE -ne 0) { throw 'Commit failed' }
git push origin "HEAD:refs/heads/$branch"
if ($LASTEXITCODE -ne 0) { throw 'Push failed' }
git rev-parse HEAD
git ls-remote origin "refs/heads/$branch"
```

`verify` 应输出 `VERIFIED`。确认远端与本地 SHA 相同后，只回复提交哈希。不要上传模型、日志、缓存、虚拟环境或自检输出。不要合并到 `main`。

## 实验协议

### 训练和画质

- 使用 Stone、Ground、Metal 三个 256² 材质和 seed 0。比较 B0、G2、D1、D1_bias 和 G2_beta。前四者分别训练，最后一项与 G2 共用权重和纹理。训练与 GPU 计时互相隔离。
- 沿用 EXP-012 的 L3 训练预算，1,500 步、每步 8,192 个样本，λ_delta 为 0.5。使用 ASTC 6×6 medium，先回拟合 250 步，联合选块一次，再回拟合 250 步。B0 的选块沿用整数 LOD，单链模型的选块包含连续 LOD。D1 复用 [EXP-008 固定角色模型](../../src/ntc_lab/exp008_infra.py)，尾部使用 clamp_last。未加入 EXP-008 的额外坐标旋转。
- 每个材质用独立的 8,192 个拟合 UV 为 G2 在 1→2、3→4 两段各选一个 β。测试沿用 EXP-012 的 4,096 个独立 UV，固定 UV 从 0 到 5 按 1/8 步长测 41 个 LOD。真值始终使用原始 LOD。每点保存 MSE、PSNR、法线平均与 P95 角误差、Albedo 与 Roughness PSNR。
- `step_gt_mse` 是相邻两点真值变化的均方值。`step_error_mse` 是预测变化与真值变化之差的均方值。LOD 0 两列留空。按同一跨度累加后再相除，可观察连续尺度变化的重建误差。这是固定 UV 序列，尚未覆盖运动时的时域闪烁。
- 部署参数按 FP16 舍入后用 FP32 计算。9 通道下 B0、G2 和 D1 各 162 B，G2_beta 为 166 B，D1_bias 的 9 级偏置合计计入后为 306 B。`bpp` 计算纹理净载荷与参数之和，除以原图像素数再乘 8，排除驱动填充与文件头。
- RGBA8 来自训练后网格的 U8 映射。BC7 和 ASTC 6×6 由相同映射再次编码，因此质量含二次编码损失。支持的 GL 格式都读回各级纹理，对照 PyTorch。D1 系以两个整数端点分别解码再插值的结果作独立参考。逐 LOD 平均绝对误差上限 0.005，P99 上限 0.025。
- 如果 GL 不支持 ASTC，`backend=astcenc_reference` 表示使用 Arm astcenc 真实编码和解码后在参考模型中采样。此时 GL 误差列留空，`timings.csv` 不含任何 ASTC 行。GL 接受格式也不能单独证明物理芯片的内部解压实现。

### GPU 测量

[GLSL 计算着色器](../../src/ntc_lab/exp014.comp) 使用显式 LOD、8×8 工作组、相同法线处理和加权写回。B0 通过两条链做硬件三线性采样。G2 固定成对读层，奇数层向下一组过渡时读四层。D1 在 i + t 处复用 i+1 层，混合 i 和 i+2，再按奇偶确定 A、B 分支。整数端点省略第三次取样。D1_bias 额外插值逐级偏置。D1 的 GLSL 按层号升序加载，EXP-013 的 CPU 补测按 HLSL 分支顺序加载，两者使用同一组层，组内首次触及次序可能不同。

| 测试组 | 输入与分辨率 | 对照与轮数 |
|---|---|---|
| `trained` | 三个真实材质，256² 训练网格，1080p、1440p，各 19 个场景 | 五个变体的完整解码，10 轮 |
| `working_set` | 256²、1024²、4096² 合成特征纹理测 1080p，4096² 另测 1440p，各 7 个场景 | B0、G2、D1 各测完整解码和只采样，12 轮 |

合成对照使用同一组确定性随机纹理。所有架构绑定同一个主纹理对象，只有 B0 另用半分辨率辅助链。三个完整解码器均使用 Stone 的 B0 矩阵和偏置，排除权重变化。只采样路径保留 LOD 逻辑和必要写回。4096² 表示实际上传的合成纹理边长，该组没有 4096² 真实材质画质结论。

主测试沿用 EXP-012 场景，补充整数 LOD 3、4、5。合成测试覆盖 LOD 0.5、1.5、2.5、0→5 斜坡、整组切换 50%、组内混合 50% 和随机 UV。后者固定为 LOD 0.5，仅用于压力测试。

每项预热 4 次，每轮每个方案在一对 GL 时间戳之间执行 16 次 dispatch 和相同的 SSBO 屏障。整轮入队后才读回查询。测量不含纹理编码、上传、编译或 CPU 读回。采用 Williams 平衡顺序及反序，每个方案在每个位置出现两次，每种不同方案的有向相邻组合也出现两次。每次耗时为 `gpu_ns / batch / 1e6` 毫秒。

### 预先确定的分析方式

1. 首先比较 4096²、1080p、BC7 的斜坡和 LOD 1.5，分别计算 D1 对 B0、G2 的完整解码与只采样同轮比值。LOD 0.5 为反向代价对照。若采到 ASTC，单列同样的原生格式对照。
2. 同一条件取配对比值中位数，保留所有轮次。按尺寸、分辨率、格式和访问分布分别报告，检查执行位置与跨会话差异。随机 UV 不与连续 UV 混算。计时无法单独归因于 TMU、缓存或分支，完整渲染帧和移动端结论需要另测。
3. 真实材质按材质等权比较整数端点、各级内点及相邻尺度变化。重点检查 LOD 0、2、4 和 1→2。分别报告 D1 对 G2、D1_bias 对 D1、D1_bias 对 G2_beta，并附相同格式 B0 基线。只在同一输入、同一格式下讨论画质与耗时的取舍。

## 数据完整性与开发自检

| 文件 | 内容 |
|---|---|
| `run.json` | 运行环境、驱动扩展、训练和采样配置、模型来源、素材与模型指纹、会话、合成纹理净字节及指纹 |
| `models.csv` | 后端、模型参数、纹理净字节与指纹、bpp、β |
| `quality.csv` | 每个材质、格式、模型、LOD 的质量和参考误差 |
| `timings.csv` | 逐条件、逐轮、逐位置的原始 GPU 时间戳差 |
| `manifest.json` | 四个数据文件的 SHA-256 和表行数，统一 LF 换行 |

正式数据应有 **45 条模型记录、1,845 条画质记录**。支持 RGBA8 和 BC7 时应有 **15,432 条计时**，若也支持 ASTC 则有 **23,148 条**。校验覆盖哈希、训练阶段、模型载荷、测试点、GL 误差、每轮配对顺序和所有计时条件。

`uv run --no-sync python run_exp014.py smoke` 只在 `runs/exp014_gpu/smoke` 写入开发自检数据。`uv run --no-sync python -m pytest -q tests/test_exp014.py` 运行单元测试，设置 `NTC_EXP014_GL_TEST=1` 可额外测试无 ASTC 扩展时的采集与校验。

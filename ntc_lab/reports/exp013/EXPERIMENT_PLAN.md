# EXP-013 · ASTC 采样与缓存模拟

目标是验证 G2 减少的纹理载荷，在什么 LOD、纹理尺寸和访问分布下会减少实际需要访问的块，以及这些变化能否解释 [EXP-012](../exp012/REPORT.md) 的桌面 GPU 计时。重点分开观察工作组内去重、缓存复用、跨组分支和格式迁移误差。

## 本地 Agent 执行单

本轮只用 CPU，读取仓库里已有的计时和 ASTC 文件。无需重训、下载材质、安装显卡驱动或运行 EXP-012。所有模拟、拟合和校验均由脚本完成。本地 Agent 负责执行和上传五个数据文件。不要写报告、绘图、改参数或提交其他文件。

1. 在原克隆中获取并切换到 `codex/exp013-astc-cache`，只快进更新，保留本地修改、原有训练环境和 `runs`。以下 PowerShell 命令都从 **ntc_lab** 目录执行。遇到报错停止后续步骤并保留日志。
2. 建立独立的 Python 3.12 环境，避免更改 CUDA 环境的 NumPy 版本。首次预检会编译 Numba 内核。依赖已安装时可直接预检并启动。

```powershell
$py = "runs/exp013_env/Scripts/python.exe"
if (!(Test-Path $py)) { uv venv --python 3.12 runs/exp013_env }
uv pip install --python $py -r requirements-exp013.txt
if ($LASTEXITCODE -ne 0) { throw 'Install failed' }
& $py run_exp013.py check
if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
& $py run_exp013.py start
```

3. 启动登记后立即返回。每隔约 30 秒单独执行一次状态查询，直到首行出现 `EXP-013 completed`。状态命令退出码只代表查询是否成功。若在新终端执行，请使用完整的 Python 相对路径。

```powershell
& "runs/exp013_env/Scripts/python.exe" run_exp013.py status
```

   - 日志与进程锁在 `runs/exp013_job/`。进度共 276 个任务，显示尺寸、分辨率、场景、格式和缓存复用数。随机 UV 比连续 UV 慢，预计时间按已完成任务平均耗时计算，可能偏短。`WAIT` 显示仍在执行的任务。
   - 暂停用 `& $py run_exp013.py pause`。等正在计算的任务结束并显示 `paused` 后再 `start`。再次启动会加载已保存且通过哈希校验的任务。默认双线程，内存紧张时可用 `start --jobs 1`。仅需完全重算时加 `--fresh`。
   - 如果宿主回收后台进程并显示 `interrupted`，确认旧进程已退出后可在持久终端用 `& $py -u run_exp013.py run` 前台续跑。`failed` 时回传报错与日志末尾。开发自检命令 `smoke` 使用小屏幕和合成标签，始终写入 `runs/exp013_cache/smoke/`，不可上传。

4. 完成后核对下列五个文件。校验必须输出 `VERIFIED`，再提交并推送到同一分支。推送失败时不要强推。

```powershell
& "runs/exp013_env/Scripts/python.exe" run_exp013.py verify
if ($LASTEXITCODE -ne 0) { throw 'EXP-013 validation failed' }
if ((git branch --show-current) -ne 'codex/exp013-astc-cache') { throw 'Check the branch' }
$files = 'run.json','manifest.json','traffic.csv','validation.csv','astc_proxy.csv' | ForEach-Object { "reports/exp013/data/$_" }
git add -- $files
if ($LASTEXITCODE -ne 0) { throw 'Git add failed' }
git commit --only -m "Upload verified EXP-013 ASTC simulation data" -- $files
if ($LASTEXITCODE -ne 0) { throw 'Check the commit and existing results' }
git push origin HEAD:refs/heads/codex/exp013-astc-cache
if ($LASTEXITCODE -ne 0) { throw 'Git push failed' }
git rev-parse HEAD
git ls-remote --heads origin codex/exp013-astc-cache
```

核对两个 SHA 一致后只回复提交哈希。不要上传模型、模拟中间文件、日志或虚拟环境。后续另做分析。

## 采样协议

- 按 [EXP-012 的 Shader](../../src/ntc_lab/exp012.comp) 重放像素中心、显式 LOD、重复寻址和 32 位哈希 UV。256² 纹理覆盖 1080p、1440p 各 16 个场景。1024² 和 4096² 在 1080p 各测 LOD 0.5、1.5、2.5、连续斜坡、整组与组内混合各 50% 跨组、随机 UV。随机 UV 使用 LOD 0.5。
- B0 分别从主金字塔和半分辨率金字塔采样，第二条链的 LOD 为 `max(0, lod − 1)`。整数时只取命中层。G2 总是读取当前组两层，仅在起点为奇数且小数部分大于零时再取下一组。G2、G2 + β、C-SCA8、C-SCA8 + β 共享地址序列，保留四套独立的耗时标签。模型训练权重和纹理内容不改变本轮采样坐标。
- 每次双线性采样按四个潜在 texel 计算。每个 8×8 工作组按行遍历，在组内依次对纹理块和缓存行去重，按首次触及顺序访问。纹理资源和 mip 分别编址。统计量描述理想的工作组内合并，硬件实际可能按更小的线程组发请求。
- 格式覆盖 RGBA8、BC7、ASTC 4×4、6×6、8×5、8×6、8×8。RGBA8 每 texel 4 B，其余格式每块 16 B。边缘和 mip 尾部按完整块取整。BC7 与 ASTC 4×4 在该地址模型里几何完全相同，复制同一条记录作为对照，不推断它们的硬件解码性能相同。
- 预检固定上轮驱动采集文件及 Shader 的 SHA-256，核对 Stone 现存的 9 个 ASTC 6×6 文件头与净载荷，用独立的轴向集合计数核对 12 个完整 1080p 访问量。算例覆盖 256² 和 4096²、三个半整数 LOD、两种架构。

## 缓存与流量假设

参考配置为 8 份 32 KiB 私有 L1、共享 2 MiB L2、64 B 缓存行、8 路组相联、LRU 替换。工作组按行扫描，轮询分配到 L1。L1 未命中才访问 L2，L2 只负责填充读取，不反向失效。每个任务先空缓存运行一次，再保留状态重放同一屏。冷、热两次独立统计。各缓存配置之间互不保留状态。

| 配置 | 相对参考配置的唯一变化 |
|---|---|
| `ref` | 使用上述参考假设 |
| `l1_8`、`l1_128` | 单份 L1 分别改成 8、128 KiB |
| `l2_256`、`l2_8192` | 共享 L2 分别改成 256、8192 KiB |
| `line128` | 两级缓存行均改成 128 B，总容量保持不变 |
| `morton8` | 每个 8×8 块片内改用 Morton 顺序，边缘块片补齐 |

每个 mip 的起始地址按 256 B 对齐，净载荷排除布局填充。外部读取量估算为 L2 未命中次数乘缓存行字节数。以上均为实验假设。模拟未包含真实驱动布局、预取、扇区缓存、写回、其他材质竞争、跨帧运动、各向异性及并发隐藏延迟。无法从这些参数推出具体芯片的真实缓存命中率。

## 校准与独立验证

1. 使用 EXP-012 主解码数据。逐材质同轮取候选对 B0 的耗时比，对 11 轮取中位数，再对三材质等权取中位数。得到 64 个 256² 配置，每项有四种变体的标签。合成工作集和控制组不进入训练。
2. 拟合耗时比的自然对数。基线使用跨组像素占比、含跨组像素的工作组占比、每像素 B0 超过两次的双线性层数。流量模型另加三个特征，分别来自组内去重后的请求字节、热缓存下的 L1 未命中字节、热缓存下的 L2 未命中字节。每项计算 `log(1 + 每像素字节数 / 4)` 的 G2 减 B0 差值。固定岭回归系数 0.05，截距不惩罚。
3. 每次留出整个场景族、整个纹理格式或整个分辨率重拟合，分别保存预测误差。七个场景族为整数、组内小数、跨组小数、整组分布、组内混合、斜坡和随机 UV。另将 256² 与 4096² 的四个合成工作集条件只用于外部检验，那里仅有 G2 对 B0 的完整路径数据。
4. 最终用全部 64 个配置拟合，输出不同缓存假设下的 ASTC 相对耗时推算。模型没有 ASTC 硬件标签。留格式误差描述 RGBA8 与 BC7 互相迁移时的表现，不能当成 ASTC 的置信区间。后续报告应先检验代理模型是否优于基线，再判断哪些外推值得参考。不要拿实测之外的百分比当作移动 GPU 时间。

## 数据约定

| 文件 | 核心字段 |
|---|---|
| `traffic.csv` | 4508 行。按尺寸、分辨率、场景、格式、架构和缓存配置记录。`group_blocks / groups` 为每个工作组平均触及的块数，`unique_blocks` 为整屏去重块数。`cold_` 与 `warm_` 区分两次运行，若 L1 全部命中则 L2 命中率留空。 |
| `validation.csv` | 5404 行。相对 B0 的实测、基线及流量模型耗时变化，正值更慢。误差为预测减实测，单位为百分点。训练样本数按配置计。 |
| `astc_proxy.csv` | 6440 行。正值表示预测更慢。`extrapolated_size` 标注超出 256² 的外推，`outside_range` 标注超出训练逐列范围的特征。`unmodeled_dram=1` 代表本行有外部读取需求，但训练集缺少对应流量差异，不能据此判断真实耗时收益。另附留格式绝对误差 P90 与最大值。 |
| `run.json` | 代码与数据指纹、软件版本、格式、缓存假设、系数矩阵和训练中无法估计外部读成本的标记。 |
| `manifest.json` | 统一 LF 换行后的文件 SHA-256 与 CSV 行数。 |

`verify` 重查源数据、场景覆盖、采样层数、块与缓存计数、BC7/ASTC 4×4 对照和全部拟合输出。独立单元测试可用 `& $py tests/test_exp013.py -v` 运行。为保持实验代码和原始数据可复核，后续分析应另存，不要改写 data 目录。

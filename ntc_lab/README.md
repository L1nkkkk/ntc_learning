# NTC-Lab

面向神经纹理压缩（NTC）算法研究的可复现实验平台。只做算法与理论验证，不涉及 Unity / UE / 实时 Shader 集成。

## 目录结构

```
ntc_lab/
├── pyproject.toml           依赖声明（torch 走 cu128 索引，适配 RTX 50 系 sm_120）
├── uv.lock                  精确版本锁定（uv sync 复现）
├── requirements.lock.txt    导出给非 uv 用户的锁定清单（含哈希）
├── configs/                 实验配置（YAML）
├── src/ntc_lab/
│   ├── config.py            配置 dataclass + YAML 读写
│   ├── registry.py          通用注册表
│   ├── data/                合成信号生成 + 坐标/取值张量（EXP-002 增加结构信号与真实材质裁切）
│   ├── codecs/              EXP-002 传统编码基线（稀疏 Fourier / DCT / Haar / db2 / 双线性网格 / BC4）
│   ├── models/              神经表达 + 预算求解器（EXP-002 增加 6 种网格容量分配变体）
│   ├── train.py             可复现训练循环
│   ├── storage.py           参数量 / 理论存储 / 实际文件大小
│   ├── metrics.py           MSE / PSNR / SSIM
│   ├── analysis/            2D FFT 频谱、频带误差、全部图表
│   ├── runner.py            单次 trial 执行、归档、聚合
│   ├── exp001.py            EXP-001 流水线（sweep → main → rd → conv）
│   ├── exp002.py            EXP-002 流水线（codecs → ablation → rdsweep → rdmain → long → dynamics）
│   ├── envcheck.py          环境检测 + CUDA 训练验证
│   └── cli.py               命令行入口
├── tests/                   单元测试（预算对齐、指标、确定性）
├── runs/                    每个 trial 的完整归档（git 忽略）
└── reports/                 汇总表格、图表与 REPORT.md（纳入版本管理）
```

## 环境

独立虚拟环境，不修改系统 Python，也不复用仓库里 FNTC 用的 `.venv`：

```bash
uv venv --python 3.12 .venv
uv sync --frozen --extra validation
```

`uv.lock` 是权威锁定文件（`torch` 走 cu128 索引）。`requirements.lock.txt` 是给非 uv 用户参考的
带哈希清单；其中的 `torch==2.9.1+cu128` 需要 PyTorch 的 cu128 wheel 索引，直接 `pip install -r`
会找不到该版本，此时请改用 `uv sync` 或 `--extra-index-url https://download.pytorch.org/whl/cu128`。

## 常用命令

EXP-010 的 C-SCA8 冻结拟合、联合训练和量化对照见 [实验执行说明](reports/exp010/EXPERIMENT_PLAN.md)。

EXP-011 直接复用已有模型检查 LOD 1.5 和 3.5，运行方式见[跨组插值小实验](reports/exp011/EXPERIMENT_PLAN.md)。

EXP-011B 对比四种跨组插值策略，单独统计 Ground 和 Metal 的结果，见[选择性跨组插值](reports/exp011b/EXPERIMENT_PLAN.md)。

```bash
# 环境检测 + CUDA 训练验证
.venv/Scripts/python.exe -m ntc_lab.cli env --out reports/env/env_report.json

# 单元测试
.venv/Scripts/python.exe -m pytest -q

# 单个 trial（调试）
.venv/Scripts/python.exe -m ntc_lab.cli trial \
    --config configs/exp001_representation.yaml \
    --signal smooth_lowfreq --model siren --budget 4096 --seed 0

# EXP-001 全流程（超参扫描 → 主实验 → 率失真扫描 → 训练不足检查 → 图表）
.venv/Scripts/python.exe -m ntc_lab.cli exp001 --config configs/exp001_representation.yaml

# 只重做某个阶段（已归档的 trial 自动跳过）
.venv/Scripts/python.exe -m ntc_lab.cli exp001 \
    --config configs/exp001_representation.yaml --phases main,rd

# 把汇总表格与图表拷进 reports/（纳入版本管理）
.venv/Scripts/python.exe -m ntc_lab.cli publish \
    --config configs/exp001_representation.yaml --dest reports/exp001

# EXP-002：信号结构 / 传统编码基线 / 网格容量分配 / 每预算选参 / 频谱学习过程
.venv/Scripts/python.exe -m ntc_lab.cli exp002 --config configs/exp002_structure.yaml

# 只重跑某几个阶段（已归档的 trial 自动跳过）
.venv/Scripts/python.exe -m ntc_lab.cli exp002 \
    --config configs/exp002_structure.yaml --phases codecs,ablation

# 发布 EXP-002 汇总产物
.venv/Scripts/python.exe -m ntc_lab.cli publish \
    --config configs/exp002_structure.yaml --dest reports/exp002 --exp exp002
```

## 归档约定

每个 trial 落在 `runs/<实验名>/<阶段>/<trial_id>/`：

| 文件 | 内容 |
|---|---|
| `config.yaml` | 该 trial 的完整解析配置（信号、模型、预算、超参、优化器） |
| `metrics.json` | 指标、存储统计、频带误差、训练耗时与收敛诊断 |
| `history.csv` | 训练曲线（step / lr / loss / 全图 MSE / PSNR） |
| `recon.npy` | 重建图像 float32 [H, W] |
| `payload_fp32.npz` | 模型载荷（实际"编码文件"） |

实验根目录另有 `config.yaml`、`env.json`、`hp_selection.json`、`*.csv`、`tables.md`、`figures/`。

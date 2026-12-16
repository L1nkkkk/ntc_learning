# EXP-015 · 执行与复算

[研究设计](README.md) · [实验报告](REPORT.md) · [统一约定](../EVALUATION.md)

这是完成采集后的复现说明。正式运行基于 `pc` 分支的 [5f02a98](https://github.com/L1nkkkk/ntc_learning/commit/5f02a98081dfdaeca42bdcd325949ebe6505fb1a)。当时本地使用附件中的 [run_exp015.py](run_exp015.py)，本次按 `data/run.json` 中的 SHA-256 原样归档，包含末尾空行。原始结果来自 [341ce9f](https://github.com/L1nkkkk/ntc_learning/commit/341ce9f5a7b6480f952fe1a7503623ea6d7e7d45)。

## 复算报告

在仓库根目录使用已有的 NTC-Lab Python 环境，以下示例采用 Windows PowerShell。仅用 `analyze.py` 重建报表时只需要 Python、NumPy、pandas 和仓库内的 EXP-012 绘图模块，不需要 CUDA、训练检查点或本地材质。分析会读取并校验 EXP-014 与 EXP-015 的存档。

```powershell
$py = "ntc_lab/.venv/Scripts/python.exe"
& $py pc/exp015/analyze.py
```

运行后在 `pc/exp015/analysis/` 生成九张 CSV 与三幅 SVG。原始数据保留在 `data/`。生成表时保留 10 位有效数字，文中各差值基于舍入前的数值。

## 校验与梯度检查

完整校验使用原来的 [NTC-Lab 环境](../../ntc_lab/README.md) 和 [BCn、OpenGL 依赖](../../ntc_lab/requirements-exp012.txt)。梯度检查仅使用 CPU 合成数据，直接打印结果，不写入正式归档。

```powershell
& $py pc/exp015/run_exp015.py verify
& $py pc/exp015/check_gradients.py
```

校验程序检查采集脚本指纹、已知的 3 个材质、训练和回拟合阶段、载荷、纹理与解码器指纹、LOD 网格、端点恒等式和 β 的独立拟合。清单内的文本哈希按 LF 换行计算。`data/run.json` 还记录了按层的纹理大小、源文件指纹、UV 指纹、软件和显卡信息。

## 原采集流程

- 素材为 `stone_paving070`、`ground_068` 和 `metal_plates013`。每份独立训练双链 B0 与单链 G2，主训练 seed 0，回拟合 seed 91，L3 的差分系数为 0.5。直接使用浮点训练检查点，关闭 QAT，不读取 ASTC 模型。
- 神经特征采用与着色器相同的 U8 映射，再用 ISPC `alpha_fast` 编码 BC7。底层封装复用的 `bc7_reencoded` 名称只用于选择 BC7 上传路径。逐级核对块指纹和软件解码与 GL 读回结果。回拟合只更新 W 和 b。评测前将解码参数按 FP16 舍入，计算用 FP32。
- 传统 BCn 使用第 0 层至 1×1 的物理 Mip 链。BC7 `basic` 编码基础色和三个标量，BC5 保存法线 XY，过滤后恢复正 Z，Metal 额外以 BC4 保存高度。此路径使用软件解码和参考采样。
- 每材质使用独立的 8,192 个拟合 UV，测试从 131,072 个随机 UV 取前 4,096 个，沿用 EXP-014 的随机流。β 使用回拟合后的 G2，从 −1 至 1 按 1/32 递增。每段按拟合集 7 个内点平均 PSNR 选择，平分时优先绝对值较小者。另测 R 不超过零 β 时 105% 的拟合候选。

以下为首次采集命令记录。`start` 依赖 Windows CUDA 与原生 NVIDIA OpenGL。已有正式数据时，程序优先校验存档并返回。需要重采时，在独立的干净克隆使用同一采集版本并保留原始归档，避免混入旧结果。

```powershell
$runner = "pc/exp015/run_exp015.py"
& $py $runner check --prepare-missing
& $py $runner smoke
& $py $runner start --prepare-missing
& $py $runner status
```

`smoke` 仅写入 `pc/runs/exp015/smoke/`。正式任务可用 `pause` 请求在安全点暂停，再用相同的 `start` 参数继续。`status` 显示完成后用 `verify` 核验。数据目录只包含 `run.json`、`manifest.json`、`models.csv`、`quality.csv`、`decomposition.csv`、`beta.csv`。

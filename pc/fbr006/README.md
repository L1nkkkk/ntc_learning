# FBR-006　单链单次硬件采样：突破 4D 线性天花板

基于 [FBR-005](../fbr005/REPORT.md)（提交 `dbcd62c`）的实验架构与确定性复现规范，保留 **1 条标准 11 级 `BC7_UNORM` 链（1,398,128 B）、1 次硬件 `textureLod` 采样、0 分支、0 尾图**，对比 4 种极简解码头，并补齐 FBR-005 中 Pure 缺失的度量感知 BC7 编码与训练对齐。

## 对比架构（全为 1 次采样、0 分支）

| Arm | 解码公式（在硬件三线性特征 `z ∈ R⁴` 之后执行） | FP16 头字节 | 运行时 UBO | 相对 Pure 额外 ALU |
|---|---|---:|---:|---|
| `pure` | `W z + b` | 90 B | 192 B | 基线（36 FMA） |
| `pure_quad` | `W1 z + W2 (z ⊙ z) + b` | 162 B | 336 B | +4 MUL + 36 FMA（无激活函数） |
| `pure_res4` | `W z + V · ReLU(U z + c) + b`（1 个 `vec4` 隐藏层） | 202 B | 416 B | +52 FMA + 4 max |
| `pure_lod` | `mix(W0 z + b0, W1 z + b1, sat(λ/6))` | 180 B | 384 B | 固定 LOD 下严格线性可交换 |

## 关键工程改动

1. **严格硬件顺序训练与 81 点评测**：先对 4 通道特征做硬件三线性插值 `z(λ)`，再过非线性/LOD 调制头（`common6.py` / `score6.py`），绝不在输出端插值造假。
2. **度量感知 18 候选 BC7 部署（`deploy6.py`）**：默认 `--codec plane` 在 ISPC `fast + 4 旋转`（5 候选）基础上增加 `plane4.same` 端点岭回归 + 12 个按每层精确高斯-牛顿度量 $\mathbb{E}[J(z)^T D J(z)]$ 生成的双平面候选；过滤选块直接维护 4 通道特征张量 `feat[UV, 21, 4]`（仅 ~88 MiB），对非线性头做精确无近似评分。
3. **训练对齐与稳健正则（`learn6.py`）**：
   - `--loss post`（默认）：前 2 阶段 raw MSE 预热，后 2 阶段切入 `post_torch`（clamp + 法线单位化 + 2× 法线权重）；可切 `--loss raw` 严格复现 FBR-005 损失；
   - `--nl-reg 1e-4`：对非线性残差参数加温和 L2 约束，防止 BC7 块误差被放大；
   - `--block-reg`（可选，默认 `0.0`）：光滑的 4×4 块 `3+1` 低秩正则，贴合 BC7 Mode 4/5 几何。
4. **复用全部 FBR-004/005 基础设施**：一致的 9,000 步 UV 流、CUDA Graph 逐比特一致性核验、1,024 步断点续训、SHA-256 封存清单、自动导出 `summary.csv` 与可直接贴入 Godot Vulkan 的 `shaders/*.glsl`。

## 快速运行（RTX 5060 Ti Windows）

```powershell
# 1. 跑单元测试（CPU，含真实 ISPC BC7 与独立解码核验）
.\pc\fbr006\run_windows.ps1 -Task test

# 2. CUDA 短烟测（floor 材质，验证训练 + 18 候选 BC7 + 81 点评测全链路）
.\pc\fbr006\run_windows.ps1 -Task smoke

# 3. 5 套代表材质快速架构决战（slot23, crest, column, floor, slot01）
.\pc\fbr006\run_windows.ps1 -Task run -Materials pilot5

# 4. 胜出架构扩到全 21 套 Sponza 材质
.\pc\fbr006\run_windows.ps1 -Task run -Materials all -Arms pure,pure_quad,pure_res4 -Work .\pc\runs\fbr006_full21

# 5. Godot 4.7.2 Vulkan 实测：AF1 全量计算/视口/6机位渲染（对比 3xBC7 / B0 / F6）
.\pc\fbr006\run_windows.ps1 -Task bench -Work .\pc\runs\fbr006_full21

# 6. Godot 4.7.2 Vulkan 实测：硬件各向异性过滤（AF）Sponza 视口与 6 机位渲染
.\pc\fbr006\run_windows.ps1 -Task aniso -Work .\pc\runs\fbr006_full21
```

也可以直接用 Python 调用 `pc/fbr006/run_fbr006.py`：

```powershell
.\ntc_lab\.venv\Scripts\python.exe -u pc\fbr006\run_fbr006.py run --materials pilot5 --arms pure,pure_quad,pure_res4,pure_lod --loss post --codec plane
```

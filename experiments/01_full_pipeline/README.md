# 01 解锁完整 FNTC pipeline（上游 bug 补丁）+ UE 契约验证

`experiments/00_env_setup` 的冒烟配置为绕开上游 FNTC HEAD 的两个 bug，把
SR / tile CNN / multi-stage / material 对比全关了。本实验补上缺失的部分，用最小
步数验证完整 pipeline 端到端能跑通，并确认导出给 UE 的推理契约一致。
`third_party/` 保持干净（submodule 无改动）。

## 1. 根因

上游 `NeuralTextureTraining` HEAD `4dda4c2`（分支 `FNTC`，"[Fix] Align SR base
compression with baseline material formats"）引入 `export_sr_base` 时有两处遗漏：

| # | 位置 | 问题 |
|---|---|---|
| 1 | `model.py:15` | 导入 `Common.Material.compression.compressed_normal_encoding`，该函数在整个仓库里不存在（`git log -S` 查不到）。`train.py` 在 import 阶段就挂。 |
| 2 | `Common/Material/reconstruction.py:117` | `compression.normal_encoding(dataset)` —— `MaterialCompression` 从未实现该方法（`git log --all -S "def normal_encoding" -- Common/Material/compression.py` 为空）。`export_sr_base` 只在最终 material 报告里调用，所以训练能跑完、DDS/npz 都落盘，崩在之后的报告阶段。 |

第 2 个就是冒烟配置必须关 SR 的原因（`00_env_setup/README.md` 踩坑 7）。

## 2. 补丁语义（为什么不能随便返回一个值）

`export_sr_base` 把结果写进 `Compare_Material/iter_*/SR_Base/metadata.json`：

- `normal_encoding`：压缩 SR base 纹理里**实际存储**的法线编码
- `decoded_normal_encoding`：解码回规范布局后的编码（`dataset.normal_encoding`）

同时 `model.py:78` 把
`sr_base_codec['normal_encoding'] = compressed_normal_encoding(self.normal_encoding, formats['normal'])`
写进 `network_data.npz` 的 `inference_spec.super_resolution.codec` —— 这是 UE 推理侧
读的 inference contract（见 `third_party/NeuralTextureTraining/README_CN.md:413`）。

两者必须一致。规则取自 `Common/Material/compression.py:190-192`（`prepare_textures`）：
**BC5 只存两个通道，所以 `xyz` 规范布局在 BC5 里存成 `xy`（Z 在解码时重建）；
其它格式原样。** 补丁用同一个 `compressed_normal_encoding` 规则实现
`MaterialCompression.normal_encoding(dataset)`，保证 metadata.json 与 npz 对齐。

## 3. 文件

| 文件 | 用途 |
|---|---|
| `run_train_full.py` | 训练启动器；`apply_patches()` 注入两个缺失的 helper，然后原样透传参数给 `train.py` |
| `config_full_pipeline.yaml` | 开启 SR / tile CNN / multi-stage / material 对比的短预算验证配置 |
| `check_contract.py` | 无需 GPU：校验补丁所有分支 + 真实产物的 metadata.json / npz 契约一致性 |

## 4. 复现

环境激活同 `00_env_setup`（每个新终端一次）：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
. .\experiments\00_env_setup\env.ps1
```

完整特性训练（工作目录必须是 `third_party/NeuralTextureTraining`）：

```powershell
cd third_party\NeuralTextureTraining
python ..\..\experiments\01_full_pipeline\run_train_full.py `
    --config ..\..\experiments\01_full_pipeline\config_full_pipeline.yaml `
    --mode train --data_dir .\data\test --save_dir ..\..\results\01_full_pipeline
```

契约检查（仓库根，无需 GPU）：

```powershell
.\.venv\Scripts\python.exe experiments\01_full_pipeline\check_contract.py
```

用 `xyz` 法线编码再跑一遍，覆盖 `BC5 + xyz -> xy` 分支：

```powershell
python ..\..\experiments\01_full_pipeline\run_train_full.py `
    --config ..\..\experiments\01_full_pipeline\config_full_pipeline.yaml `
    --normal_encoding xyz --max_iter 30 --eval_interval 30 --save_interval 30 `
    --early_stop_interval 30 --material_cnn_steps 30 `
    --multi_stage_training_decoder_steps 30 --multi_stage_training_layout_refit_steps 10 `
    --mode train --data_dir .\data\test --save_dir ..\..\results\01_full_pipeline_xyz
```

## 5. 实测结果（2026-12-03，RTX 5060 / cu128）

主验证（xy，200 + 300 + 100 + 300 步，约 1 分钟）：

```
[patch] injected compressed_normal_encoding, MaterialCompression.normal_encoding
[Multi Stage Training] representation -> decoder -> layout_refit -> material_cnn
Material Test Iter 899:
  FNTC_Uncompressed      Weighted PSNR 27.838
  FNTC_Recompressed      Weighted PSNR 27.654
  Baseline BC7/BC5/BC1   Weighted PSNR 38.831
EXITCODE=0
```

存储（`[Storage]` 日志）：FNTC 1,725,176 B（latent 1,048,576 + decoder 8,232 +
CNN 13,008 + SR base 655,360），Baseline 2,621,440 B，GT 8,388,608 B。
四个阶段各导出一次 `SR_Base/metadata.json` 和 `network_data.npz`，均无异常。

契约校验：

| 运行 | metadata.normal_encoding | decoded | npz codec.normal_encoding | MATCH |
|---|---|---|---|---|
| `xy` | xy | xy | xy | ✓ |
| `xyz` | **xy** | xyz | xy | ✓ |

`xyz` 那行是关键：压缩纹理里存的是 `xy`，解码回规范布局是 `xyz`，两处契约都写 `xy`。
`check_contract.py` 另测了 `xyz+BC7→xyz`、`hemi_oct+BC5→hemi_oct`、无 normal 组回退。

日志：`build_deps/full_pipeline_verify.log`、`build_deps/full_pipeline_xyz.log`。

## 6. 产物与 UE 侧

`results/01_full_pipeline/<timestamp>/`：

```
models/train_result_<iter>/feature_grid_*_bc1_0.dds   BC1 latent
models/train_result_<iter>/network_data.npz            decoder 权重 + inference_spec
media/Compare_Material/iter_*/SR_Base/*.dds            单级 SR base 纹理
media/Compare_Material/iter_*/SR_Base/metadata.json    格式 / 尺寸 / 法线编码 / payload
media/Compare_Material/iter_*/DDS_*                   Baseline 与 FNTC 重压缩材质
media/Compare_Material/iter_*/metrics.{json,csv}       PSNR / SSIM / LPIPS
```

UE5 FNTC 集成在 `JackFishxxx/UnrealEngine` 的 `5.5.1-FNTC` 分支（需 Epic 关联的
GitHub 账号，本机仓库里没有）。训练端交付给它的就是上面这组文件：UE 侧按
`network_data.npz` 的 `inference_spec` 解释网格布局、法线编码、SR 组合方式
（`clamp_base_plus_residual_then_bilinear_repeat`）和 tile CNN 配置，加载
`SR_Base/*.dds` 时按 `codec.normal_encoding` 解码法线。本次补丁保证
`metadata.json` 与 `inference_spec` 不会给出互相矛盾的值 —— 否则 UE 侧会用
错误的编码去解 BC5 法线。

## 7. 遗留 / 下一步

- `enable_pbr_compare` 仍关闭：首次运行会用 MSVC + Windows SDK 现场编 DX12 native DLL，
  本验证为减少变量没开。要完整评测 PBR 视图再单独打开。
- `config_full_pipeline.yaml` 是**短预算**验证，步数远小于 `config_pc.yaml`
  （30000 / 50000 / 1000），质量数字（27 dB vs baseline 38 dB）没有参考意义。
  真实质量跑请改用 `config_pc.yaml` 并配 `run_train_full.py`。
- 上游修好这两个 bug 后，`apply_patches()` 会因 `hasattr` 检查自动跳过注入，
  启动器仍可用；届时可删掉本目录的补丁部分。
- 补丁只影响训练/导出端，不改 `third_party/` 任何文件；
  `git -C third_party/NeuralTextureTraining status` 为空。

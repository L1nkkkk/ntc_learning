# 00 环境搭建（RTX 5060 / Windows 11）+ 最小训练验证

FNTC（`third_party/NeuralTextureTraining`，分支 `FNTC`）在本机的可复现环境。
下面每条命令都在本机实际跑过，输出文件见第 8 节。

## 1. 硬件与系统

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060，8151 MiB（8 GB），WDDM |
| 计算能力 | **sm_120 (12.0)**，Blackwell —— 决定 PyTorch 必须 cu128 及以上 |
| 驱动 | 595.71（`nvidia-smi` 右上角 "CUDA Version: 13.2" 是驱动支持上限，不是已装 Toolkit） |
| 系统 | Windows 11 Pro |

## 2. 软件版本（全部为实测值）

| 组件 | 版本 | 来源 |
|---|---|---|
| Python | 3.12.10 | 系统 Python（`...\Programs\Python\Python312`） |
| PyTorch | **2.9.1+cu128** | download.pytorch.org/whl/cu128 |
| torchvision | 0.24.1+cu128 | 同上 |
| CUDA Toolkit | **12.8.1（V12.8.93）** | `cuda_12.8.1_572.61_windows.exe`，**只解压到 `build_deps/`，未安装** |
| MSVC | 14.38.33130（VS 2022 17.14 Community 里的一档） | 系统已装 |
| Windows SDK | 10.0.22621.0 | 系统已装 |
| CMake | 3.29.2 | 系统已装 |
| ninja | 1.13.2 | pip |
| tiny-cuda-nn | 2.0（源码 `3daa6e5`） | 本地编译，sm_120 |
| numpy / Pillow | 2.5.4 / 13.0.0 | pip |
| torchmetrics / torchtyping | 1.9.0 / 0.1.5 | pip |
| tensorboardX / PyYAML | 2.6.5 / 6.0.3 | pip |
| ispc_texcomp / texture2ddecoder | 1.0.1 / 1.0.6 | pip |

## 3. Python 环境

```powershell
cd C:\Users\<user>\Desktop\Projs\ntc_learning
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# cu128：sm_120 必须，cu126 会报 "no kernel image is available"
.\.venv\Scripts\python.exe -m pip install --no-cache-dir `
    torch==2.9.1+cu128 torchvision==0.24.1+cu128 `
    --index-url https://download.pytorch.org/whl/cu128

.\.venv\Scripts\python.exe -m pip install --no-cache-dir `
    numpy Pillow torchmetrics torchtyping tensorboardX PyYAML ninja `
    ispc_texcomp==1.0.1 texture2ddecoder==1.0.6
```

自检：

```powershell
.\.venv\Scripts\python.exe -c "import torch;print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
# 2.9.1+cu128 12.8 (12, 0) ['sm_70', ..., 'sm_100', 'sm_120']
```

## 4. CUDA 12.8：只解压，不安装

本机没有 CUDA Toolkit（无 `nvcc`、无 `CUDA_PATH`）。pip 的 `nvidia-cuda-nvcc-cu12`
在 Windows 上只有 `ptxas.exe`，没有 `nvcc.exe`，也没有 `.lib` 导入库，**拼不出可用的 CUDA_HOME**。

所以走官方安装包的「解压」路线：不运行安装程序，不写注册表 / 系统 PATH。

### 4.1 下载（用国内镜像，快 10 倍以上）

```powershell
cd build_deps
curl.exe -L -o cuda_12.8.1_572.61_windows.exe `
  https://developer.download.nvidia.cn/compute/cuda/12.8.1/local_installers/cuda_12.8.1_572.61_windows.exe
# 3.13 GB，.cn 镜像约 19 MB/s（约 3 分钟）；developer.download.nvidia.com 只有 0.5 MB/s
```

### 4.2 解压

安装程序自带的 `-x` 参数在这台机器上会拉起 GUI 并且经常直接退出（退出码 `-522190823`），
所以改用 7z 直接解包（本机已装 Bandizip，自带命令行 `bz.exe`）：

```powershell
& "C:\Program Files\Bandizip\bz.exe" x -y -aoa -o:build_deps\cuda_raw build_deps\cuda_12.8.1_572.61_windows.exe
# 约 8.8 GB，1 分钟
```

解出来的目录是 NVIDIA 安装器的组件树：`cuda_nvcc/nvcc/`、`cuda_cudart/cudart/`、
`cuda_cccl/`、`libcusparse/cusparse_dev/`……

### 4.3 拼成标准 CUDA_HOME

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File experiments\00_env_setup\prepare_cuda_home.ps1
```

脚本把 `bin / include / lib\x64 / nvvm` 从各组件拼到 `build_deps\cuda-12.8`，
关键是**必须带上 `cusparse`、`cublas`、`curand`、`nvrtc` 等库的头文件**——torch 的
`ATen/cuda/CUDAContextLight.h` 会 include `cusparse.h`，漏一个 `encoding.cu` 就编不过。

验证：

```powershell
build_deps\cuda-12.8\bin\nvcc.exe --version   # Cuda compilation tools, release 12.8, V12.8.93
```

## 5. 环境变量（每个新终端都要做一次）

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force   # 仅当前进程，不改系统
. .\experiments\00_env_setup\env.ps1
```

`env.ps1` 做的事：

1. `cmd /c "vcvars64.bat -vcvars_ver=14.38 && set"` 导入 MSVC 环境（**必须 14.38**，见踩坑 3）；
2. `CUDA_HOME = build_deps\cuda-12.8`，并把它加到 `PATH` 最前面；
3. `TCNN_CUDA_ARCHITECTURES=120`、`TORCH_CUDA_ARCH_LIST=12.0`、`NVCC_APPEND_FLAGS=-Xcompiler /bigobj`；
4. 把 `.venv\Scripts` 加进 PATH（ninja 在里面）。

> `.ps1` 文件必须带 UTF-8 BOM。PowerShell 5.1 会把无 BOM 的中文注释按 GBK 解析，
> 解析错位后后面的赋值语句会被吞掉（表现为环境变量设不上，很难查）。

## 6. tiny-cuda-nn

```powershell
cd build_deps
git clone --depth 1 --recursive https://github.com/NVlabs/tiny-cuda-nn.git tcnn_src
cd ..
# 先激活 env.ps1，然后：
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-cache-dir .\build_deps\tcnn_src\bindings\torch
```

- 源码 commit `3daa6e5`，编译产物 `tinycudann 2.0`，只编 sm_120，`MAX_JOBS=4` 约 9 分钟。
- 不用 `git+https://...` 直接装：那样每次都会重新 clone，且不好增量重编；
  本地 clone 后失败可以直接在 `bindings/torch/build/temp.../Release` 里 `ninja` 重试。
- 仓库 README 的原始命令 `pip install git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch`
  在没装 Toolkit 的机器上直接报 `OSError: CUDA_HOME environment variable is not set`。

## 7. 可微 ASTC CUDA 扩展

```powershell
# 仍然在激活了 env.ps1 的终端里，工作目录必须是 third_party/NeuralTextureTraining
cd third_party\NeuralTextureTraining
python ..\..\experiments\00_env_setup\build_astc_ext.py
# ASTC differentiable extension OK: fntc_astc_proxy_8c3061092b
```

- 缓存在 `%LOCALAPPDATA%\torch_extensions\Cache\py312_cu128\fntc_astc_proxy_<hash>\`。
- astcenc C++ 源码本来由代码自动下载到 `tools/astc_encoder_source/Source`；这里提前放到
  仓库根的 `tools/astc_encoder_source/`（脚本会沿父目录查找，已加进 `.gitignore`），
  这样 `third_party/` 保持干净。
- BC1 融合解码器（`Core/BCn_Aware`）是可选的，本机也编译成功了，产物落在
  `third_party/NeuralTextureTraining/tools/bc1_cuda_cache/`（该子模块自带 `.gitignore`
  里已忽略 `tools/`，不会污染 submodule 状态）。

## 8. 最小训练

配置：`experiments/00_env_setup/config_minimal_gpu.yaml`（派生自 `config_pc.yaml`）

改动：`max_iter 200`、`batch_size 8192`、`eval_interval 100`、`save_interval 200`、
关多阶段训练、关 material CNN、关 material/PBR 对比、**关超分**（原因见踩坑 7）。

```powershell
cd third_party\NeuralTextureTraining
python ..\..\experiments\00_env_setup\run_train.py `
    --config ..\..\experiments\00_env_setup\config_minimal_gpu.yaml `
    --mode train --data_dir .\data\test --save_dir ..\..\results\00_env_setup
```

`run_train.py` 只是 `train.py` 的启动器，用来补上游缺失的一个函数（见踩坑 6），
参数原样透传。

实测：200 iter 训练 **40 秒**，PSNR 从 10.08 → 23.21（压缩后）。
显存：训练期间整卡占用峰值约 4.2 GB（其中桌面合成器等常驻约 2.9 GB），FNTC 自身约 1.3 GB。

### 产物（`results/00_env_setup/<timestamp>/`）

```
models/train_result_199/
├── feature_grid_0_bc1_0.dds   512 KB  BC1 latent（1024×1024，4 通道）
├── feature_grid_1_bc1_0.dds   512 KB  BC1 latent（第二组特征）
├── network_data.npz           decoder 权重 + 全部推理元数据
├── model.pth / training_state.pth
media/Compare_Material/iter_00000199/
├── DDS_Diffuse_Baseline_BC7.dds / DDS_Diffuse_FNTC_Recompressed_BC7.dds
├── DDS_Normal_*.dds / DDS_Romsd_*.dds
├── Diffuse_GT[1024x1024].png 等对比图 + metrics.json/csv
resolved_config.json, texture_packing.json, tensorboard/
```

`network_data.npz` 字段（实测）：`info(13)`、`network(2048,)`、`decoder_output_bias(10,)`、
`pos_encoding_*`、`feature_grid_compression`、`inference_spec`、`compression_schema_version` 等 17 项。

## 踩坑记录

1. **`nvidia-smi` 的 CUDA 13.2 ≠ 装了 Toolkit**：那是驱动支持上限。PyTorch wheel 自带
   runtime，不需要本机 Toolkit；但**编译** CUDA 扩展必须有 nvcc，两者是两件事。
2. **sm_120 必须 cu128+**：cu126 的 torch 在这张卡上跑不起来；`get_arch_list()` 里要有 `sm_120`。
3. **MSVC 14.44 太新**：CUDA 12.8 的 nvcc 只认到 14.38，编译时必须
   `-vcvars_ver=14.38`（本机装了三档：14.29 / 14.38 / 14.44）。另外 `Common/native_build.py`
   在 `cl` 不在 PATH 时会自己 call `vcvars64.bat` 且**不带**版本参数（会选 14.44），
   所以一定要先用 `env.ps1` 把 14.38 放进 PATH，让那段逻辑跳过。
4. **C1128 对象文件节数超限**：tcnn 的 `encoding.cu` 在 sm_120 下必须 `/bigobj`，
   通过 `NVCC_APPEND_FLAGS=-Xcompiler /bigobj` 注入（不能改第三方 setup.py）。
5. **缺 `cusparse.h`**：手拼的 CUDA_HOME 只放 nvcc/cudart 时，torch 头文件会立刻报
   `fatal error C1083: 无法打开包括文件 "cusparse.h"`。要带上各 `*_dev` 组件的 include。
6. **上游 FNTC HEAD 有 bug（一）**：commit `4dda4c2` 让 `model.py` 导入
   `Common.Material.compression.compressed_normal_encoding`，但该函数在仓库里**根本不存在**
   （`git log -S` 只有这一个 commit，`origin/FNTC` 也是同一版本），`train.py` 起不来。
   `run_train.py` 在 import `train.py` 前把函数注入模块；语义取自
   `Common/Material/compression.py:190-192`：BC5 存储时 `xyz` 降为 `xy`，其它格式原样。
   `third_party/` 没有被改动。
7. **上游 FNTC HEAD 有 bug（二）**：`Common/Material/reconstruction.py:117` 调用
   `MaterialCompression.normal_encoding(dataset)`，该方法同样不存在（应该是重构时被删了），
   只要走 SR base 导出路径（`super_resolution_enable: true` + 最终报告）就崩：
   `AttributeError: 'MaterialCompression' object has no attribute 'normal_encoding'`。
   冒烟配置里把 `super_resolution_enable` 关了绕开它；SR 相关功能要等上游修。
   （第一次跑 SR 开着时，训练本身跑完了、DDS + npz 也已经落盘，崩溃发生在之后的报告阶段。）
8. **PBR 对比要现场编 DX12 DLL**：`enable_pbr_compare` 首次运行会用 MSVC + Windows SDK
   编一个 native DLL，冒烟测试里关掉，减少变量。
9. **LPIPS 要联网**：`torchmetrics` 的 LPIPS 首次使用会下载 alexnet 权重到
   `~/.cache/torch/hub/checkpoints`（本机已下载成功）。
10. **PowerShell 脚本要 UTF-8 BOM**，见第 5 节。
11. **`data/test` 就是 1K 样例**：Ground068 1K-JPG（Color / NormalGL / Roughness / AO /
    Displacement），1024×1024、11 mips、10 canonical 通道，正好做冒烟；`data/test_2k` 是 2K 版。
12. **`.gitignore` 追加了 `tools/astc_encoder_source/`**（astcenc 源码缓存，不是手写代码）。

## 文件索引

| 文件 | 用途 |
|---|---|
| `env.ps1` | 激活 CUDA_HOME + MSVC 14.38 + 编译用环境变量 |
| `prepare_cuda_home.ps1` | 从 `build_deps/cuda_raw` 拼出 `build_deps/cuda-12.8` |
| `build_astc_ext.py` | 编译可微 ASTC CUDA 扩展 |
| `run_train.py` | 训练启动器（含上游 bug 补丁） |
| `config_minimal_gpu.yaml` | 最小训练配置 |

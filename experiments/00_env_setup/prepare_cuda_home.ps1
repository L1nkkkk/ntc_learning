# ============================================================
# 从 CUDA 12.8 安装包解压出的组件目录，拼出一个可用的 CUDA_HOME
#   .\experiments\00_env_setup\prepare_cuda_home.ps1
#
# 输入：<repo>\build_deps\cuda_raw   （安装包 7z 解压后的组件树，见 README 5.1）
# 输出：<repo>\build_deps\cuda-12.8  （标准 CUDA 目录布局，仅本仓库内使用）
# 不写注册表、不写系统 PATH、不运行安装程序。
# ============================================================
param(
    [string]$Raw = "",
    [string]$Out = ""
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Raw) { $Raw = Join-Path $RepoRoot "build_deps\cuda_raw" }
if (-not $Out) { $Out = Join-Path $RepoRoot "build_deps\cuda-12.8" }

$Nvcc   = Join-Path $Raw "cuda_nvcc\nvcc"
$Cudart = Join-Path $Raw "cuda_cudart\cudart"
$Cccl   = Join-Path $Raw "cuda_cccl"

foreach ($p in @($Nvcc, $Cudart, $Cccl)) {
    if (-not (Test-Path $p)) { throw "缺少组件目录: $p （先按 README 5.1 解压安装包）" }
}

New-Item -ItemType Directory -Force -Path $Out | Out-Null
foreach ($d in @("bin", "include", "lib\x64", "nvvm")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Out $d) | Out-Null
}

function Copy-Tree([string]$From, [string]$To) {
    # robocopy 比 Copy-Item 稳：不会因为目标目录已存在而漏掉子目录
    $null = robocopy $From $To /E /NFL /NDL /NJH /NJS /NP /R:1 /W:1
    if ($LASTEXITCODE -ge 8) { throw "robocopy 失败 ($LASTEXITCODE): $From -> $To" }
}

# bin：nvcc / ptxas / nvlink / cudafe++ / fatbinary + cudart dll
Copy-Tree (Join-Path $Nvcc "bin")   (Join-Path $Out "bin")
Copy-Tree (Join-Path $Cudart "bin") (Join-Path $Out "bin")

# include：nvcc 的 crt 头 + cudart 头 + CCCL(thrust/cub/libcudacxx)
Copy-Tree (Join-Path $Nvcc "include")   (Join-Path $Out "include")
Copy-Tree (Join-Path $Cudart "include") (Join-Path $Out "include")
Copy-Tree (Join-Path $Cccl "thrust\include") (Join-Path $Out "include")
if (Test-Path (Join-Path $Cccl "include")) {
    Copy-Tree (Join-Path $Cccl "include") (Join-Path $Out "include")
}

# lib：cudart.lib / cuda.lib（driver API）/ cudadevrt.lib
if (Test-Path (Join-Path $Nvcc "lib\x64")) { Copy-Tree (Join-Path $Nvcc "lib\x64") (Join-Path $Out "lib\x64") }
Copy-Tree (Join-Path $Cudart "lib\x64") (Join-Path $Out "lib\x64")

# nvvm：cicc.exe / libdevice（nvcc 按 ../nvvm 相对路径查找）
Copy-Tree (Join-Path $Nvcc "nvvm") (Join-Path $Out "nvvm")

# 其余库的头文件 / 导入库：torch 的 ATen/cuda/CUDAContextLight.h 会 include cusparse.h、
# cublas_v2.h、curand.h、nvrtc.h 等，缺一个就编译不过。
# 解压出的每个组件都长这样：<name>/（运行时 bin+lib）和 <name>_dev/（include+lib）。
foreach ($component in Get-ChildItem -Path $Raw -Directory) {
    foreach ($dev in Get-ChildItem -Path $component.FullName -Directory -Filter "*_dev" -ErrorAction SilentlyContinue) {
        if (Test-Path (Join-Path $dev.FullName "include")) {
            Copy-Tree (Join-Path $dev.FullName "include") (Join-Path $Out "include")
        }
        if (Test-Path (Join-Path $dev.FullName "lib\x64")) {
            Copy-Tree (Join-Path $dev.FullName "lib\x64") (Join-Path $Out "lib\x64")
        }
    }
}

$version = Get-Content (Join-Path $Raw "CUDAToolkit\version.json") -Raw | ConvertFrom-Json
Write-Host "CUDA_HOME 已生成: $Out" -ForegroundColor Green
Write-Host "版本: $($version.cuda.version)  构建: $($version.cuda.buildVersion)"
& (Join-Path $Out "bin\nvcc.exe") --version

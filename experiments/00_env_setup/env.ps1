# ============================================================
# FNTC 环境变量脚本（PowerShell）
#   . .\experiments\00_env_setup\env.ps1          # 点号引入，改动当前会话
#   .\experiments\00_env_setup\env.ps1 -Check     # 只打印版本，不改会话
#
# 前提：CUDA 12.8 已用安装包 -x 解压到 <repo>\build_deps\cuda-12.8（见 README 第 5 节）。
# 本脚本不写系统 PATH / 注册表，只在当前 PowerShell 会话里生效。
# ============================================================
param(
    [switch]$Check,
    [string]$MsvcVersion = "14.38"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$CudaHome = Join-Path $RepoRoot "build_deps\cuda-12.8"
$VcVars   = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"

if (-not (Test-Path (Join-Path $CudaHome "bin\nvcc.exe"))) {
    throw "找不到 $CudaHome\bin\nvcc.exe —— 先按 README 第 5 节用安装包 -x 解压 CUDA 12.8"
}
if (-not (Test-Path $VcVars)) {
    throw "找不到 vcvars64.bat: $VcVars"
}

if ($Check) {
    Write-Host "CUDA_HOME = $CudaHome" -ForegroundColor Cyan
    & (Join-Path $CudaHome "bin\nvcc.exe") --version
    Write-Host "MSVC toolset 目标 = $MsvcVersion" -ForegroundColor Cyan
    return
}

# 1) 先引入 vcvars（它会重置 PATH），用 -vcvars_ver 挑 14.38：nvcc 12.8 不接受 MSVC 14.44
$vcvarsOutput = cmd /c "`"$VcVars`" -vcvars_ver=$MsvcVersion >nul 2>&1 && set"
foreach ($line in $vcvarsOutput) {
    if ($line -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($matches[1], $matches[2])
    }
}

# 2) CUDA：放在 PATH 最前面
$env:CUDA_HOME = $CudaHome
$env:CUDA_PATH = $CudaHome
$env:PATH = "$CudaHome\bin;" + $env:PATH

# 3) 只编 sm_120，省一半以上编译时间
$env:TCNN_CUDA_ARCHITECTURES = "120"
# torch cpp_extension（可微 ASTC / BC1 扩展）用的架构列表
$env:TORCH_CUDA_ARCH_LIST = "12.0"
# tcnn 的 encoding.cu 在 sm_120 下会触发 C1128（对象文件节数超限），必须加 /bigobj
$env:NVCC_APPEND_FLAGS = "-Xcompiler /bigobj"

# 4) 让 ninja 可直接调用
$env:PATH = "$RepoRoot\.venv\Scripts;" + $env:PATH

Write-Host ""
Write-Host "FNTC 环境已就绪:" -ForegroundColor Green
Write-Host "  CUDA_HOME              = $env:CUDA_HOME"
Write-Host "  TCNN_CUDA_ARCHITECTURES= $env:TCNN_CUDA_ARCHITECTURES"
Write-Host "  MSVC toolset           = $MsvcVersion"
Write-Host "  python                 = $RepoRoot\.venv\Scripts\python.exe"
Write-Host ""

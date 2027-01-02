# FBR-006 Windows wrapper: reuses the ntc_lab CUDA Python environment and Sponza assets.
[CmdletBinding()]
param(
    [string]$Repo,
    [string]$Assets,
    [string]$Python,
    [string]$Work,
    [string]$Materials = 'pilot5',
    [string]$Arms = 'pure,pure_quad,pure_res4,pure_lod',
    [ValidateSet('raw','post')][string]$Loss = 'post',
    [ValidateSet('fast5','plane')][string]$Codec = 'plane',
    [double]$NlReg = 0.0001,
    [double]$BlockReg = 0.0,
    [ValidateSet('test','dev','check','smoke','run','status','verify','native-smoke','bench','aniso','summary')]
    [string]$Task = 'run'
)
$ErrorActionPreference = 'Stop'
if (!$Repo) { $Repo = Join-Path $PSScriptRoot '..\..' }
$Repo = [IO.Path]::GetFullPath($Repo)
if (!$Python) { $Python = Join-Path $Repo 'ntc_lab\.venv\Scripts\python.exe' }
if (!$Assets) { $Assets = Join-Path $Repo 'pc\runs\exp025\assets' }
if (!$Work) { $Work = Join-Path $Repo 'pc\runs\fbr006' }
$Work = [IO.Path]::GetFullPath($Work)
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Missing Python venv: $Python" }

$runner = Join-Path $PSScriptRoot 'run_fbr006.py'
$nativeRunner = Join-Path $PSScriptRoot 'native6.py'
$opts = @(
    '--assets', $Assets, '--work', $Work,
    '--materials', $Materials, '--arms', $Arms,
    '--loss', $Loss, '--codec', $Codec,
    '--nl-reg', "$NlReg", '--block-reg', "$BlockReg"
)

$oldPythonPath = $env:PYTHONPATH
$oldEncoding = $env:PYTHONUTF8
$oldNoWrite = $env:PYTHONDONTWRITEBYTECODE
try {
    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTHONPATH = @($PSScriptRoot, $oldPythonPath) -join [IO.Path]::PathSeparator
    if ($Task -eq 'test') {
        & $Python -m pytest -q -p no:cacheprovider (Join-Path $PSScriptRoot 'test_fbr006.py') (Join-Path $PSScriptRoot 'test_native6.py')
        if ($LASTEXITCODE -ne 0) { throw 'FBR-006 unit tests failed' }
        return
    }
    if ($Task -in @('native-smoke','bench','aniso','summary')) {
        $act = if ($Task -eq 'native-smoke') { 'smoke' } else { $Task }
        & $Python -u $nativeRunner $act --assets $Assets --work $Work
        if ($LASTEXITCODE -ne 0) { throw "FBR-006 native failed at task=$Task" }
        return
    }
    & $Python -u $runner $Task @opts
    if ($LASTEXITCODE -ne 0) { throw "FBR-006 failed at task=$Task" }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    $env:PYTHONUTF8 = $oldEncoding
    $env:PYTHONDONTWRITEBYTECODE = $oldNoWrite
}

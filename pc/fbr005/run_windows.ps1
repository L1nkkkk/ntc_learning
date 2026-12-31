# FBR-005. Foreground process; does not modify Git, the original environment or other runs.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Repo,
    [string]$Assets,
    [string]$Models28,
    [string]$Fbr4,
    [string]$Python,
    [string]$Work,
    [string]$Godot,
    [ValidateSet('all','status','verify','verify-all','check','smoke','run','bench','test')]
    [string]$Task='all'
)
$ErrorActionPreference = 'Stop'
$tree = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (!$Python) { $Python = Join-Path $Repo 'ntc_lab\.venv\Scripts\python.exe' }
if (!$Assets) { $Assets = Join-Path $Repo 'pc\runs\exp025\assets' }
if (!$Models28) { $Models28 = Join-Path $Repo 'pc\runs\exp028' }
if (!$Fbr4) { $Fbr4 = Join-Path $Repo 'pc\runs\fbr004-fast' }
if (!$Work) { $Work = Join-Path $tree 'pc\runs\fbr005' }
$Work = [IO.Path]::GetFullPath($Work)
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Missing FBR-004 Python: $Python" }
$runner = Join-Path $PSScriptRoot 'run_fbr005.py'
$opts = @('--assets',$Assets,'--work',$Work,'--models28',$Models28,'--fbr4',$Fbr4)
if ($Godot) { $opts += @('--godot',$Godot) }
$oldPythonPath = $env:PYTHONPATH
$oldPlugins = $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD
$oldEncoding = $env:PYTHONUTF8
$oldNoWrite = $env:PYTHONDONTWRITEBYTECODE

function Invoke-Fbr005Python([string]$Name) {
    & $Python -u $runner $Name @opts
    if ($LASTEXITCODE -ne 0) { throw "FBR-005 stopped at $Name. See $Work\progress.log" }
}
function Test-Fbr005Modules {
    [IO.Directory]::CreateDirectory($Work) | Out-Null
    $junit = Join-Path $Work 'tests.xml'
    & $Python -m pytest -q -rs -p no:cacheprovider "--junitxml=$junit" $PSScriptRoot
    if ($LASTEXITCODE -ne 0) { throw 'FBR-005 unit tests failed' }
    [xml]$report = [IO.File]::ReadAllText($junit)
    if ($report.SelectNodes('//testcase/skipped').Count -gt 0) { throw 'Unexpected skipped tests' }
}
try {
    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
    $extra = Join-Path $Work 'deps'
    $previous = Join-Path $Fbr4 'deps'
    $env:PYTHONPATH = @($PSScriptRoot,$extra,$previous,$oldPythonPath) -join [IO.Path]::PathSeparator
    $hasZstd = & $Python -c "import importlib.util as u; print(int(u.find_spec('zstandard') is not None))"
    if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect Python environment' }
    if ($hasZstd -ne '1') {
        if (!(Get-Command 'uv' -ErrorAction SilentlyContinue)) { throw 'Need zstandard 0.25.0 or uv on PATH' }
        & uv pip install --python $Python --target $extra --no-deps 'zstandard==0.25.0'
        if ($LASTEXITCODE -ne 0) { throw 'Cannot install zstandard in isolated work folder' }
    }
    if ($Task -eq 'test') { Test-Fbr005Modules; return }
    if ($Task -eq 'all') {
        Invoke-Fbr005Python 'status'
        $done = Join-Path $PSScriptRoot 'data\benchmark\manifest.json'
        if (Test-Path -LiteralPath $done -PathType Leaf) {
            Invoke-Fbr005Python 'verify-all'
            return
        }
        if (Test-Path -LiteralPath (Join-Path $Work 'pause')) { throw 'Pause marker present' }
        Test-Fbr005Modules
        Invoke-Fbr005Python 'all'
        Invoke-Fbr005Python 'verify-all'
    } else {
        Invoke-Fbr005Python $Task
    }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = $oldPlugins
    $env:PYTHONUTF8 = $oldEncoding
    $env:PYTHONDONTWRITEBYTECODE = $oldNoWrite
}

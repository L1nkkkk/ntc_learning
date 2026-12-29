# Run from a dedicated branch worktree. Intentionally no process detachment and no git writes.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$Repo,
    [Parameter(Mandatory=$true)][string]$Source,
    [string]$Models28,
    [string]$Assets,
    [string]$Python,
    [string]$Work,
    [string]$Godot,
    [ValidateSet('all','status','verify','verify-all','check','smoke','run','validate','mobility','bench')]
    [string]$Task='all'
)
$ErrorActionPreference = 'Stop'
$tree = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
if (!$Python) { $Python = Join-Path $Repo 'ntc_lab\.venv\Scripts\python.exe' }
if (!$Assets) { $Assets = Join-Path $Repo 'pc\runs\exp025\assets' }
if (!$Models28) { $Models28 = Join-Path $Repo 'pc\runs\exp028' }
if (!$Work) { $Work = Join-Path $tree 'pc\runs\fbr003' }
$Work = [IO.Path]::GetFullPath($Work)
if (!(Test-Path -LiteralPath $Python -PathType Leaf)) { throw "Missing Python $Python" }
$runner = Join-Path $PSScriptRoot 'run_fbr003.py'
$opts = @('--source',$Source,'--assets',$Assets,'--work',$Work,'--models28',$Models28)
if ($Godot) { $opts += @('--godot',$Godot) }
$oldPythonPath=$env:PYTHONPATH
$oldPlugins=$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD
$oldEncoding=$env:PYTHONUTF8
$oldNoWrite=$env:PYTHONDONTWRITEBYTECODE
function Invoke-Fbr003Action([string]$Name) {
    & $Python -u $runner $Name @opts
    if ($LASTEXITCODE -ne 0) { throw "FBR-003 failed at $Name. See $Work\progress.log" }
}
try {
    $env:PYTHONUTF8='1'
    $env:PYTHONDONTWRITEBYTECODE='1'
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD='1'
    $extra=Join-Path $Work 'deps'
    $env:PYTHONPATH="$PSScriptRoot;$extra;$oldPythonPath"
    $hasZstd = & $Python -c "import importlib.util as u; print(int(u.find_spec('zstandard') is not None))"
    if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect Python packages' }
    if ($hasZstd -ne '1') {
        if (!(Get-Command 'uv' -ErrorAction SilentlyContinue)) { throw 'Need zstandard or uv on PATH' }
        & uv pip install --python $Python --target $extra --no-deps 'zstandard==0.25.0'
        if ($LASTEXITCODE -ne 0) { throw 'Cannot install zstandard in the isolated work folder' }
    }
    if ($Task -ne 'all') {
        Invoke-Fbr003Action $Task
        return
    }
    Invoke-Fbr003Action 'status'
    $sealed = @('quality','validation','mobility','benchmark') | Where-Object {
        Test-Path -LiteralPath (Join-Path $PSScriptRoot "data\$_\manifest.json") -PathType Leaf
    }
    if (@($sealed).Count -eq 4) {
        Invoke-Fbr003Action 'verify-all'
        return
    }
    if (Test-Path -LiteralPath (Join-Path $Work 'pause')) { throw 'Pause marker present' }
    [IO.Directory]::CreateDirectory($Work) | Out-Null
    $junit=Join-Path $Work 'tests.xml'
    $tests=@($PSScriptRoot,(Join-Path $tree 'pc\fbr001\test_fbr001.py'),(Join-Path $tree 'pc\fbr002\test_fbr002.py'))
    & $Python -m pytest -q -rs -p no:cacheprovider "--junitxml=$junit" @tests
    if ($LASTEXITCODE -ne 0) { throw 'Unit tests failed' }
    [xml]$report = [IO.File]::ReadAllText($junit)
    if ($report.SelectNodes('//testcase/skipped').Count -gt 0) { throw 'Unexpected skipped tests. Check CUDA.' }
    Invoke-Fbr003Action 'check'
    Invoke-Fbr003Action 'smoke'
    Invoke-Fbr003Action 'all'
    Invoke-Fbr003Action 'verify-all'
} finally {
    $env:PYTHONPATH=$oldPythonPath
    $env:PYTEST_DISABLE_PLUGIN_AUTOLOAD=$oldPlugins
    $env:PYTHONUTF8=$oldEncoding
    $env:PYTHONDONTWRITEBYTECODE=$oldNoWrite
}

param(
    [switch]$SkipTests
)

$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
$PythonBin = if ($env:FINGOT_PYTHON) { $env:FINGOT_PYTHON } else { "python" }
$env:PYTHONPATH = Join-Path $Root "src"
$Arguments = @("scripts/reproduce.py")
if ($SkipTests) {
    $Arguments += "--skip-tests"
}
& $PythonBin @Arguments


# Cross-platform one-command launcher for Windows PowerShell.
# Usage: .\start.ps1 [run_streaming_app.py options]
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$start = Join-Path $root 'start.py'
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pyLauncher) {
    & $pyLauncher.Source -3 $start @args
} else {
    $python = Get-Command python -ErrorAction SilentlyContinue
    if (-not $python) {
        Write-Error "Python 3.11+ was not found. Install Python 3.12 from python.org and reopen PowerShell."
        exit 1
    }
    & $python.Source $start @args
}
exit $LASTEXITCODE

param(
    [string]$Root = 'D:\Develop\SK EEG-EOG',
    [string]$Output,
    [switch]$Preflight,
    [switch]$Gradient,
    [switch]$ExpandIfPasses,
    [switch]$Publish
)
$ErrorActionPreference = 'Stop'

if ($Preflight -and $Publish) {
    throw 'Use -Publish only with a scored run.'
}
if (-not $Output) {
    $suffix = if ($Preflight) { '_preflight' } else { '' }
    $Output = Join-Path $Root "output/sleep_edf_budget_pilot${suffix}_20261129"
}

function ConvertTo-WslPath([string]$WindowsPath) {
    $absolute = [System.IO.Path]::GetFullPath($WindowsPath)
    $value = wsl.exe --exec wslpath -a -u $absolute
    if ($LASTEXITCODE -ne 0) { throw "Could not map $absolute to WSL." }
    return $value.Trim()
}

$commit = git -C $PSScriptRoot log -1 --format=%H -- run.py inputs.py selection.py
if ($LASTEXITCODE -ne 0 -or -not $commit) { throw 'Could not resolve the pre-score code commit.' }

$runArgs = @(
    '--root', (ConvertTo-WslPath $Root),
    '--output', (ConvertTo-WslPath $Output),
    '--code-commit', $commit
)
if ($Preflight) { $runArgs += '--preflight' }
if ($Gradient) { $runArgs += '--gradient' }
if ($ExpandIfPasses) { $runArgs += '--expand-if-passes' }
if ($Publish) { $runArgs += '--publish' }

$runner = ConvertTo-WslPath (Join-Path $PSScriptRoot 'run.py')
wsl.exe --exec env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 `
    /opt/eegdm/venv/bin/python -u $runner @runArgs
exit $LASTEXITCODE

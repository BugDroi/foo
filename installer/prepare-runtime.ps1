$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Output = if ($args.Count -gt 0) { $args[0] } else { Join-Path $Root "build\runtime\win-x64-cpu" }
$Python = if ($env:PYTHON) { $env:PYTHON } else { "py" }

if (-not [Environment]::Is64BitOperatingSystem) {
    throw "This script requires Windows x64."
}
if (Test-Path $Output) {
    throw "Refusing to overwrite existing runtime: $Output"
}

New-Item -ItemType Directory -Force -Path (Split-Path $Output) | Out-Null
& $Python -3 -m venv $Output
& (Join-Path $Output "Scripts\python.exe") -m pip install --upgrade --no-cache-dir -r (Join-Path $Root "installer\requirements.lock")
Write-Host "Runtime prepared: $Output"

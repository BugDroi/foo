$ErrorActionPreference = "Stop"

# Compatibility wrapper: `install.py runtime`.
$Installer = Split-Path -Parent $MyInvocation.MyCommand.Path
$Script = Join-Path $Installer "install.py"
$Python = if ($env:PYTHON) { $env:PYTHON } else { "py" }

if ($Python -eq "py") {
    & py -3 $Script runtime @args
} else {
    & $Python $Script runtime @args
}
exit $LASTEXITCODE

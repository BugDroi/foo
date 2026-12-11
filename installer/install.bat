@echo off
setlocal
cd /d "%~dp0"

REM Compatibility wrapper: all installation logic lives in install.py.
where python >nul 2>&1
if errorlevel 1 (
  where py >nul 2>&1
  if errorlevel 1 (
    echo Python not found. Install Python 3.10+ from https://www.python.org/downloads/
    echo and check "Add python.exe to PATH".
    exit /b 1
  )
  py -3 install.py %*
  exit /b %errorlevel%
)

python install.py %*
exit /b %errorlevel%

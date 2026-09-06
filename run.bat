@echo off
setlocal
cd /d "%~dp0"
set "SNC_CLIP_MODEL=%CD%\models\clip\ViT-B-32.pt"
"runtime\python\python.exe" "app\gradio-ui.py" %*
exit /b %errorlevel%

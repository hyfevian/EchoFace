@echo off
setlocal
title EchoFace
cd /d "%~dp0"

if not defined ECHOFACE_PORT set "ECHOFACE_PORT=7888"
if not defined TORCH_HOME set "TORCH_HOME=%~dp0runtime\torch_cache"

set "PYTHON=%ECHOFACE_PYTHON%"
if not defined PYTHON if exist "%~dp0env\python.exe" set "PYTHON=%~dp0env\python.exe"
if not defined PYTHON set "PYTHON=python"

echo ============================================================
echo   EchoFace starting...
echo   Python : %PYTHON%
echo   Browser: http://127.0.0.1:%ECHOFACE_PORT%/  (auto-opens)
echo   Data   : EchoFace\data  (override: settings.json / ECHOFACE_DATA_ROOT)
echo   Stop   : Ctrl+C in this window
echo ============================================================

del /q "%~dp0runtime\server_url.txt" >nul 2>&1

"%PYTHON%" --version >nul 2>&1
if errorlevel 1 (
  echo [ERROR] Python not found: %PYTHON%
  echo Set ECHOFACE_PYTHON to a working python.exe, or install Python 3.10+.
  pause
  exit /b 1
)

set "ECHOFACE_OPEN_BROWSER=1"
"%PYTHON%" -u "%~dp0app\server.py"
set "RC=%ERRORLEVEL%"
echo.
echo EchoFace exited with code %RC%.
pause
endlocal

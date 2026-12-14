@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Python environment missing. See README.md to set up .venv.
    pause
    popd
    exit /b 1
)
".venv\Scripts\python.exe" -m avatar_live.app
set "result=%errorlevel%"
if not "%result%"=="0" pause
popd
exit /b %result%

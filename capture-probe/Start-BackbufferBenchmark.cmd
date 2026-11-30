@echo off
setlocal
set "CS16_CLIENT=%ProgramFiles(x86)%\Steam\steamapps\common\Half-Life\hl.exe"
if not "%~1"=="" set "CS16_CLIENT=%~1"
if not exist "%CS16_CLIENT%" (
    echo Could not find hl.exe at "%CS16_CLIENT%".
    pause
    exit /b 1
)
set "BENCH_MODE="
if "%~2"=="--gpu" set "BENCH_MODE=--gpu"
if "%~2"=="--cnn" set "BENCH_MODE=--cnn"
"%~dp0backbuffer-bench32.exe" "%CS16_CLIENT%" %BENCH_MODE%
set "BENCH_RESULT=%ERRORLEVEL%"
echo.
pause
exit /b %BENCH_RESULT%

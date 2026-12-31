@echo off
rem Double-click this file to try the page. See README.md, "Try it".
title Helmet and vest check
cd /d "%~dp0"

where uv >nul 2>nul
if errorlevel 1 (
    echo The free program "uv" is missing. It runs this project.
    echo.
    echo   1. Press the Windows key, type PowerShell and press Enter.
    echo   2. Paste this line and press Enter:
    echo.
    echo      winget install --id astral-sh.uv -e
    echo.
    echo   3. When it is done, double-click start.cmd again.
    goto failed
)
if not exist ".venv\Scripts\python.exe" (
    set "what=The Python parts are not installed yet (they need about 3 GB)."
    set "fix=uv sync"
    goto step
)
if not exist "models\onnxruntime-web\ort-wasm-simd-threaded.wasm" (
    set "what=The browser files are not downloaded yet (about 0.8 GB together with the photos)."
    set "fix=uv run python -m safety_detector.download"
    goto step
)
if not exist "build\boxes.wasm" (
    set "what=The C++ part is not built yet (about two minutes)."
    set "fix=uv run python -m safety_detector.build_cpp"
    goto step
)
if not exist "build\licences.txt" (
    set "what=The licence texts are not collected yet (a few minutes)."
    set "fix=uv run python -m safety_detector.build_cpp"
    goto step
)
if not exist "models\detector.onnx" (
    echo The trained model is missing: models\detector.onnx
    echo.
    echo It is not part of the published project, because the rights to some training photos are doubtful.
    echo Copy the file into the "models" folder if you have it. Otherwise train it, about 3.5 hours:
    echo see "Train it yourself" in README.md.
    goto failed
)

echo Starting. This takes a few seconds.
echo To stop, close this window. After Ctrl+C, Windows may ask one more question: type Y and press Enter.
uv run --no-sync python -m safety_detector.serve --open
if errorlevel 1 (
    echo.
    echo The page did not start. The message above says why.
    echo If the port is in use, the page may already be open in another window: close that window first.
    goto failed
)
exit /b 0

:step
echo %what%
echo.
echo   1. Click the address bar of this folder in Explorer, type PowerShell and press Enter.
echo   2. Paste this line and press Enter:
echo.
echo      %fix%
echo.
echo   3. When it is done, double-click start.cmd again.

:failed
echo.
pause
exit /b 1

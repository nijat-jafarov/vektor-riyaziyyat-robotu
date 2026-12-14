@echo off
cd /d "%~dp0ocr"
set PY=%~dp0.venv\Scripts\python.exe
set PYTHONIOENCODING=utf-8
for /f "tokens=2,*" %%a in ('reg query HKCU\Environment /v OLLAMA_MODEL 2^>nul ^| find "OLLAMA_MODEL"') do set OLLAMA_MODEL=%%b
echo Model: %OLLAMA_MODEL% > "%~dp0ai_test_netice.txt"
"%PY%" solve_math.py --image samples\misallar.png --engine local >> "%~dp0ai_test_netice.txt" 2>&1
echo === BITDI === >> "%~dp0ai_test_netice.txt"

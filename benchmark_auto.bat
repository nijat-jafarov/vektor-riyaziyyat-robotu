@echo off
cd /d "%~dp0ocr"
set PYTHONIOENCODING=utf-8
for /f "tokens=2,*" %%a in ('reg query HKCU\Environment /v OLLAMA_MODEL 2^>nul ^| find "OLLAMA_MODEL"') do set OLLAMA_MODEL=%%b
"%~dp0.venv\Scripts\python.exe" benchmark.py --engines local > "%~dp0benchmark_log.txt" 2>&1
echo === BITDI === >> "%~dp0benchmark_log.txt"

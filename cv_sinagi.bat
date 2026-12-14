@echo off
REM Computer vision sinagi: 20 misal x 7 sert (~30 deq). Netice ocr\results\cv_*.csv
cd /d "%~dp0ocr"
set PYTHONIOENCODING=utf-8
for /f "tokens=2,*" %%a in ('reg query HKCU\Environment /v OLLAMA_MODEL 2^>nul ^| find "OLLAMA_MODEL"') do set OLLAMA_MODEL=%%b
"%~dp0.venv\Scripts\python.exe" cv_test.py %* > "%~dp0cv_log.txt" 2>&1
echo === BITDI === >> "%~dp0cv_log.txt"

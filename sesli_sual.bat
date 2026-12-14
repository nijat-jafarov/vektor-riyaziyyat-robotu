@echo off
REM Yalniz ses: Enter bas, suali de, cavabi esit. q + Enter = cix
cd /d "%~dp0ocr"
set PY=%~dp0.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
for /f "tokens=2,*" %%a in ('reg query HKCU\Environment /v OLLAMA_MODEL 2^>nul ^| find "OLLAMA_MODEL"') do set OLLAMA_MODEL=%%b
"%PY%" solve_math.py --listen
pause

@echo off
REM Kamera + ses + VIDEO yazma (sübut ucun). Video ocr\results\video_*.mp4 faylina yazilir. Q = cix
cd /d "%~dp0ocr"
set PY=%~dp0.venv\Scripts\python.exe
for /f "tokens=2,*" %%a in ('reg query HKCU\Environment /v OLLAMA_MODEL 2^>nul ^| find "OLLAMA_MODEL"') do set OLLAMA_MODEL=%%b
"%PY%" solve_math.py --camera --engine local --voice --record
pause

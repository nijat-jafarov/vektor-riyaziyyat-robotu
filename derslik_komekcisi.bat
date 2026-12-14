@echo off
REM Derslik komekcisi: brauzerde http://localhost:8765 acilir. Pencereni baglasaniz dayanir.
cd /d "%~dp0"
set PY=%~dp0.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
set PYTHONIOENCODING=utf-8
for /f "tokens=2,*" %%a in ('reg query HKCU\Environment /v OLLAMA_MODEL 2^>nul ^| find "OLLAMA_MODEL"') do set OLLAMA_MODEL=%%b
"%PY%" -c "import pypdf" 2>nul || "%PY%" -m pip install pypdf
"%PY%" tutor\server.py
pause

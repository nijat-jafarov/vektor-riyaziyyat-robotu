@echo off
cd /d "%~dp0ocr"
set PYTHONIOENCODING=utf-8
"%~dp0.venv\Scripts\python.exe" sesi_yaziya.py > "%~dp0sesler\netice.txt" 2>&1

@echo off
REM Veziyyeti yoxlayir ve netiiceni yoxla_netice.txt faylina yazir
cd /d "%~dp0"
set OUT=%~dp0yoxla_netice.txt
set PY=%~dp0.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
echo === Tarix === > "%OUT%"
date /t >> "%OUT%" & time /t >> "%OUT%"
echo === Disk C bos yer === >> "%OUT%"
powershell -NoProfile -Command "Get-PSDrive C | ForEach-Object { '{0:N1} GB bos, {1:N1} GB istifade' -f ($_.Free/1GB), ($_.Used/1GB) }" >> "%OUT%" 2>&1
echo === Ollama === >> "%OUT%"
set OL=%LOCALAPPDATA%\Programs\Ollama\ollama.exe
if exist "%OL%" ("%OL%" --version >> "%OUT%" 2>&1 & "%OL%" list >> "%OUT%" 2>&1) else (echo Ollama tapilmadi >> "%OUT%")
echo === OLLAMA_MODEL === >> "%OUT%"
powershell -NoProfile -Command "[Environment]::GetEnvironmentVariable('OLLAMA_MODEL','User')" >> "%OUT%" 2>&1
echo === Python === >> "%OUT%"
"%PY%" -c "import sys;print(sys.executable, sys.version)" >> "%OUT%" 2>&1
"%PY%" -c "import cv2,sympy,numpy;print('cv2',cv2.__version__,'sympy',sympy.__version__)" >> "%OUT%" 2>&1
"%PY%" -c "import PIL;print('pillow',PIL.__version__)" >> "%OUT%" 2>&1
"%PY%" -c "import pix2tex;print('pix2tex OK')" >> "%OUT%" 2>&1
echo === Text test === >> "%OUT%"
cd ocr
"%PY%" solve_math.py --text "2x+3=11" >> "%OUT%" 2>&1
echo === BITDI === >> "%OUT%"

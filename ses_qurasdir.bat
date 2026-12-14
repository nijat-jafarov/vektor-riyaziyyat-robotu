@echo off
REM Sesli rejim ucun paketleri qurasdirir ve sesi yoxlayir
cd /d "%~dp0ocr"
set PY=%~dp0.venv\Scripts\python.exe
if not exist "%PY%" set PY=python
set PYTHONIOENCODING=utf-8
set OUT=%~dp0ses_netice.txt
echo === Paketler === > "%OUT%"
"%PY%" -m pip install edge-tts sounddevice SpeechRecognition pyttsx3 >> "%OUT%" 2>&1
echo === Mikrofonlar === >> "%OUT%"
"%PY%" -c "import sounddevice as sd; print(sd.query_devices(kind='input'))" >> "%OUT%" 2>&1
echo === Ses testi === >> "%OUT%"
"%PY%" -c "from math_ocr.voice import speak, math_to_speech; t='Salam! Men riyaziyyat komekcisiyem. Misal: '+math_to_speech('x^2-5x+6=0'); print(t); speak(t); print('SES OK')" >> "%OUT%" 2>&1
echo === BITDI === >> "%OUT%"

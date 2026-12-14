@echo off
REM Thinking olmayan (instruct) Qwen3-VL modelini yukleyir ve standart edir
set OUT=%~dp0model_netice.txt
set OL=%LOCALAPPDATA%\Programs\Ollama\ollama.exe
echo === 4b-instruct yuklenir === > "%OUT%"
"%OL%" pull qwen3-vl:4b-instruct >> "%OUT%" 2>&1
if errorlevel 1 (
  echo INSTRUCT TAPILMADI - qwen3-vl:4b qalir >> "%OUT%"
) else (
  setx OLLAMA_MODEL qwen3-vl:4b-instruct >> "%OUT%" 2>&1
  echo OK: OLLAMA_MODEL=qwen3-vl:4b-instruct >> "%OUT%"
)
"%OL%" list >> "%OUT%" 2>&1
echo === BITDI === >> "%OUT%"

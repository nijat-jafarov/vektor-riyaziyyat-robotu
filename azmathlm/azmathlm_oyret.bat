@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=..\.venv\Scripts\python.exe
echo [1/4] PyTorch (CUDA) yoxlanir...
%PY% -c "import torch; assert torch.cuda.is_available()" 2>nul || %PY% -m pip install torch --index-url https://download.pytorch.org/whl/cu124
echo [2/4] Verilenler yaradilir (200 000 misal)...
if not exist data\train.jsonl %PY% generator.py --n 200000 --out data
echo [3/4] Oyretme (RTX 4050, ~1-2 saat)...
%PY% train.py --data data --out checkpoints --steps 15000 --bs 64 > oyretme_log.txt 2>&1
echo [4/4] Qiymetlendirme...
%PY% evaluate.py --ckpt checkpoints/azmathlm.pt --data data --n 1000 >> oyretme_log.txt 2>&1
echo === BITDI === >> oyretme_log.txt
echo Hazirdir. Netice: oyretme_log.txt
pause

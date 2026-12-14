@echo off
chcp 65001 >nul
cd /d "%~dp0"
where git >nul 2>nul
if errorlevel 1 (
  echo Git tapilmadi. Qurasdirilir...
  winget install --id Git.Git -e --source winget
  echo Git qurasdirildi. Bu pencereni baglayib faylı yeniden iki defe klikleyin.
  pause
  exit /b
)
if not exist .git (
  git init -b main
)
git config user.name >nul 2>nul || git config user.name "Nijat Jafarov"
git config user.email >nul 2>nul || set /p GMAIL=GitHub e-poct: 
if defined GMAIL git config user.email "%GMAIL%"
git add .
echo.
echo === Yuklenecek fayllar ===
git status --short
echo.
git commit -m "Vektor LLM layihesi: kamera OCR, AzMathLM, derslik komekcisi" 
git remote get-url origin >nul 2>nul
if errorlevel 1 git remote add origin https://github.com/nijat-jafarov/vektor-riyaziyyat-robotu.git
git push -u origin main
echo.
echo Hazirdir. Sehv olsa, yuxaridaki mesaji oxuyun.
pause

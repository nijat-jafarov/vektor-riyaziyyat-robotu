# Ollama + Qwen3-VL qurasdirma ve yoxlama skripti
# Isletmek: powershell -ExecutionPolicy Bypass -File setup_ollama.ps1
$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Write-Host "=== 1. Kompyuter yoxlanilir ===" -ForegroundColor Cyan
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
$gpu = (Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join ", "
Write-Host "RAM: $ram GB   GPU: $gpu"
if ($ram -ge 16) { $model = "qwen3-vl:8b" } else { $model = "qwen3-vl:4b" }
Write-Host "Secilen model: $model"

Write-Host "=== 2. Ollama qurasdirilir ===" -ForegroundColor Cyan
$ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
$cmd = Get-Command ollama -ErrorAction SilentlyContinue
if ($cmd) { $ollama = $cmd.Source }
if (-not (Test-Path $ollama)) {
    winget install -e --id Ollama.Ollama --accept-package-agreements --accept-source-agreements
}
if (-not (Test-Path $ollama)) {
    Write-Host "Ollama tapilmadi. https://ollama.com/download saytindan elle yukleyin." -ForegroundColor Red
    return
}
Write-Host "Ollama: $ollama"

Write-Host "=== 3. Ollama serveri ise salinir ===" -ForegroundColor Cyan
$up = $false
try { Invoke-RestMethod http://localhost:11434/api/tags -TimeoutSec 2 | Out-Null; $up = $true } catch {}
if (-not $up) {
    Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 6
}

Write-Host "=== 4. Model yuklenir ($model) - 10-30 deqiqe ceke biler ===" -ForegroundColor Cyan
& $ollama pull $model
[Environment]::SetEnvironmentVariable("OLLAMA_MODEL", $model, "User")
$env:OLLAMA_MODEL = $model

Write-Host "=== 5. Yoxlama: numune sekil helli ===" -ForegroundColor Cyan
Set-Location "$root\ocr"
$py = "$root\.venv\Scripts\python.exe"
if (-not (Test-Path $py)) { $py = "python" }
Write-Host "Python: $py"
& $py solve_math.py --image samples\misallar.png --engine local

Write-Host ""
Write-Host "HAZIRDIR. Kamera ucun:  python solve_math.py --camera --engine local" -ForegroundColor Green

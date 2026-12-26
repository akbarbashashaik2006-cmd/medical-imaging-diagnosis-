# Launch the LUCENT 3D web app:  .\run_web.ps1   (then open http://localhost:8600)
Set-Location $PSScriptRoot
$ollama = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
try { Invoke-WebRequest http://localhost:11434/api/tags -UseBasicParsing -TimeoutSec 2 | Out-Null }
catch { if (Test-Path $ollama) { Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep 3 } }
.\.venv312\Scripts\python.exe -m uvicorn web.server:app --host 127.0.0.1 --port 8600

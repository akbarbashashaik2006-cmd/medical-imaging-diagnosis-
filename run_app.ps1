# Launch the LUCENT dashboard:  .\run_app.ps1   (then open http://localhost:8501)
Set-Location $PSScriptRoot
$ollama ="$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
try { Invoke-WebRequest http://localhost:11434/api/tags -UseBasicParsing -TimeoutSec 2 | Out-Null }
catch { if (Test-Path $ollama) { Start-Process $ollama -ArgumentList "serve" -WindowStyle Hidden; Start-Sleep 3 } }
.\.venv312\Scripts\python.exe -m streamlit run app\main.py --server.headless true

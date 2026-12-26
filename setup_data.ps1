# Unpack the Kaggle RSNA zip into data\raw (replaces the empty 0-byte DICOMs and truncated CSVs).
#   .\setup_data.ps1                      (looks in your Downloads folder)
#   .\setup_data.ps1 D:\path\to\rsna-pneumonia-detection-challenge.zip
param([string]$Zip = "$env:USERPROFILE\Downloads\rsna-pneumonia-detection-challenge.zip")
if (-not (Test-Path $Zip)) { Write-Host "Zip not found: $Zip"; exit 1 }
$raw = Join-Path $PSScriptRoot "data\raw"
New-Item -ItemType Directory -Force $raw | Out-Null
Write-Host "Extracting $Zip -> $raw (a few minutes)..."
tar -xf $Zip -C $raw
$n = (Get-ChildItem "$raw\stage_2_train_images" -Filter *.dcm | Where-Object Length -gt 0 | Measure-Object).Count
Write-Host "Train DICOMs with data: $n (expected 26684)"

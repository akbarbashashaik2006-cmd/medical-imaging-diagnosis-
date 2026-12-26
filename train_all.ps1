# Full training pipeline (Windows PowerShell). Run from the project folder:  .\train_all.ps1
# Expects the Kaggle RSNA data in data\raw (stage_2_train_images\*.dcm + the two CSVs).
# Training steps save a checkpoint every epoch: re-running the script (or  .\train_all.ps1 -From 3)
# resumes where it stopped instead of starting over.
param([int]$From = 1)
$py = ".\.venv312\Scripts\python.exe"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONWARNINGS = "ignore"
$env:PYTHONUNBUFFERED = "1"
$env:HF_HUB_DISABLE_PROGRESS_BARS = "1"
New-Item -ItemType Directory -Force logs | Out-Null
$steps = @(
    @("src.prepare_data", @(), "1_prepare"),
    @("src.train", @("--epochs", "16", "--batch", "16", "--lr", "1.5e-4", "--workers", "4", "--resume"), "2_train_classifier"),
    @("src.train_detector", @("--epochs", "8", "--workers", "4", "--resume"), "3_train_detector"),
    @("src.build_case_index", @(), "4_case_index"),
    @("src.evaluate", @(), "5_evaluate")
)
for ($i = $From - 1; $i -lt $steps.Count; $i++) {
    $s = $steps[$i]
    Write-Host "=== $($i + 1). $($s[0]) ==="
    & $py -m $s[0] @($s[1]) *> "logs\$($s[2]).log"
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: see logs\$($s[2]).log"; exit 1 }
    Get-Content "logs\$($s[2]).log" -Tail 6
}

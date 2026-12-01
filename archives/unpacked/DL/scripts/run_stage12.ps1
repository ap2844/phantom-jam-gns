# Stage 12 driver (E2 synthetic noise -> E3 monotone noise audit -> E1 causal-target check). Resumable; <= 14 workers.
# 1. waits (poll 120 s) for work\Results\stage11\PIPELINE_DONE.txt
# 2. python -m phantomjam.stage12.run --workers 14   (retries each failed step once with half the workers; writes STAGE12_SUMMARY.md + STAGE12_DONE.txt)
# 3. if STAGE12_DONE.txt is still missing (driver crash) run it once more with 7 workers
# Launch detached from DL:  Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-File','scripts\run_stage12.ps1'
param([int]$Workers = 14, [int]$PollSeconds = 120)
$ErrorActionPreference = "Continue"
$DL = Split-Path -Parent $PSScriptRoot
$Work = Join-Path $DL "work"
$Py = Join-Path $DL ".venv\Scripts\python.exe"
$Out = Join-Path $Work "Results\stage12"
New-Item -ItemType Directory -Force -Path (Join-Path $Out "logs") | Out-Null
$Log = Join-Path $Out "logs\stage12_driver.log"
function Log([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -FilePath $Log -Append -Encoding utf8 }
Set-Location $Work
$env:PYTHONPATH = "Src"
$env:PYTHONUNBUFFERED = "1"
$marker = Join-Path $Work "Results\stage11\PIPELINE_DONE.txt"
$done = Join-Path $Out "STAGE12_DONE.txt"
Log "driver start (workers=$Workers, pid=$PID); waiting for $marker"
while (-not (Test-Path $marker)) { Start-Sleep -Seconds $PollSeconds }
Log "stage11 PIPELINE_DONE present; starting stage12"
$so = Join-Path $Out "logs\stage12_stdout.log"
& $Py -u -m phantomjam.stage12.run --workers $Workers *>> $so
Log "stage12.run exit code $LASTEXITCODE"
if (-not (Test-Path $done)) {
    Log "STAGE12_DONE.txt missing; one more pass with fewer workers"
    & $Py -u -m phantomjam.stage12.run --workers ([Math]::Max(1, [int]($Workers / 2))) *>> $so
    Log "second pass exit code $LASTEXITCODE"
}
Log "driver end"

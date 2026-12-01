# Stage 10 overnight driver (hidden-window friendly; everything is logged to work\Results\stage10\logs\overnight_driver.log).
#   powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File DL\scripts\run_overnight.ps1 [-Workers 14] [-PollSeconds 60]
# 1. wait for work\Results\REPAIR_DONE.txt
# 2. wait for work\Results\stage9\STAGE9_DONE.txt, but at most 8 h after REPAIR_DONE appeared (then proceed anyway)
# 3. python -m phantomjam.stage10.queue --workers 14   (resumable; re-running this script continues where it stopped)
# 4. python -m phantomjam.stage10.summarize            -> work\Results\stage10\OVERNIGHT_SUMMARY.md
# 5. write work\Results\stage10\OVERNIGHT_DONE.txt
param(
    [int]$Workers = 14,
    [int]$PollSeconds = 60,
    [double]$Stage9GraceHours = 8.0,
    [string]$Config = ""
)
$ErrorActionPreference = "Continue"
$DL = Split-Path -Parent $PSScriptRoot
$Work = Join-Path $DL "work"
$Py = Join-Path $DL ".venv\Scripts\python.exe"
$Out = Join-Path $Work "Results\stage10"
$LogDir = Join-Path $Out "logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$Log = Join-Path $LogDir "overnight_driver.log"
function Log([string]$m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File -FilePath $Log -Append -Encoding utf8 }

Set-Location $Work
$env:PYTHONPATH = "Src"
$env:PYTHONUNBUFFERED = "1"
$repair = Join-Path $Work "Results\REPAIR_DONE.txt"
$stage9 = Join-Path $Work "Results\stage9\STAGE9_DONE.txt"
$done = Join-Path $Out "OVERNIGHT_DONE.txt"
Log "driver start (workers=$Workers, pid=$PID)"

while (-not (Test-Path $repair)) { Start-Sleep -Seconds $PollSeconds }
$repairSeen = Get-Date
Log "REPAIR_DONE.txt present"
$deadline = $repairSeen.AddHours($Stage9GraceHours)
while (-not (Test-Path $stage9)) {
    if ((Get-Date) -gt $deadline) { Log "STAGE9_DONE.txt did not appear within $Stage9GraceHours h after REPAIR_DONE; proceeding anyway"; break }
    Start-Sleep -Seconds $PollSeconds
}
if (Test-Path $stage9) { Log "STAGE9_DONE.txt present" }

$cfgArgs = @()
if ($Config -ne "") { $cfgArgs = @("--config", $Config) }
$qlog = Join-Path $LogDir "queue_stdout.log"
Log "queue start"
& $Py -u -m phantomjam.stage10.queue --workers $Workers @cfgArgs *>> $qlog
$qrc = $LASTEXITCODE
Log "queue exit code $qrc"

$slog = Join-Path $LogDir "summarize_stdout.log"
Log "summarize start"
& $Py -u -m phantomjam.stage10.summarize @cfgArgs *>> $slog
$src = $LASTEXITCODE
Log "summarize exit code $src"

$failed = ""
$status = Join-Path $Out "queue_status.json"
if (Test-Path $status) { $failed = (Select-String -Path $status -Pattern 'FAILED' -SimpleMatch | Measure-Object).Count }
@("OVERNIGHT_DONE $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')",
  "queue_exit=$qrc summarize_exit=$src failed_status_lines=$failed",
  "summary: $(Join-Path $Out 'OVERNIGHT_SUMMARY.md')") | Out-File -FilePath $done -Encoding utf8
Log "OVERNIGHT_DONE.txt written"

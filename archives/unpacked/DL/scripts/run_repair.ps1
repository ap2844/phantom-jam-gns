Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
while (-not ((Test-Path Results\stage5\PIPELINE_DONE.txt) -and (Test-Path Results\stage7\PIPELINE_DONE.txt))) { Start-Sleep 60 }
# Repair pass: resumable sweeps re-run only fits without a complete manifest (OOM failures on 2026-12-01).
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.cv --config Configs/stage6/candidates.toml --workers 14 *> Results\stage6\cv_stdout3.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.evaluate --config Configs/stage6/candidates.toml --vs-stage1 U-roll *> Results\stage6\evaluate3_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage5.sweep --config Configs/stage5/candidates.toml --workers 14 *> Results\stage5\sweep_stdout2.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage5.evaluate --config Configs/stage5/candidates.toml --vs-stage1 U-roll *> Results\stage5\evaluate2_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage7.sweep --workers 14 *> Results\stage7\sweep_stdout2.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage7.cv --workers 14 *> Results\stage7\cv_stdout2.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage7.evaluate *> Results\stage7\evaluate2_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\REPAIR_DONE.txt

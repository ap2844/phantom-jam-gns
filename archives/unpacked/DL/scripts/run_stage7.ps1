Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
while (-not (Test-Path Results\stage6\PIPELINE_DONE.txt)) { Start-Sleep 60 }
New-Item -ItemType Directory -Force Results\stage7 | Out-Null
& ..\.venv\Scripts\python.exe -m phantomjam.stage7.sweep --workers 12 *> Results\stage7\sweep_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage7.cv --workers 12 *> Results\stage7\cv_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage7.evaluate *> Results\stage7\evaluate_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage7\PIPELINE_DONE.txt

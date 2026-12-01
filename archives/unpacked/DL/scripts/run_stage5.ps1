Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
while (-not (Test-Path Results\stage4\PIPELINE_DONE.txt)) { Start-Sleep 60 }
New-Item -ItemType Directory -Force Results\stage5 | Out-Null
& ..\.venv\Scripts\python.exe -m phantomjam.stage5.sweep --config Configs/stage5/candidates.toml --workers 16 *> Results\stage5\sweep_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage5.evaluate --config Configs/stage5/candidates.toml --vs-stage1 U-roll *> Results\stage5\evaluate_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage5\PIPELINE_DONE.txt

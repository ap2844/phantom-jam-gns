Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
New-Item -ItemType Directory -Force Results\stage4 | Out-Null
& ..\.venv\Scripts\python.exe -m phantomjam.stage4.sweep --config Configs/stage4/candidates.toml --workers 16 *> Results\stage4\sweep_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage4.cv --config Configs/stage4/candidates.toml --workers 16 *> Results\stage4\cv_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage4.evaluate --config Configs/stage4/candidates.toml --vs-stage1 U-roll *> Results\stage4\evaluate_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage4\PIPELINE_DONE.txt

Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
New-Item -ItemType Directory -Force Results\stage6 | Out-Null
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.sweep --config Configs/stage6/candidates.toml --workers 12 *> Results\stage6\sweep_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.evaluate --config Configs/stage6/candidates.toml --vs-stage1 U-roll *> Results\stage6\evaluate_stdout.log
"sweep+eval done $(Get-Date -Format o)" | Out-File Results\stage6\SWEEP_DONE.txt
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.cv --config Configs/stage6/candidates.toml --workers 12 *> Results\stage6\cv_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.evaluate --config Configs/stage6/candidates.toml --vs-stage1 U-roll *> Results\stage6\evaluate2_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage6\PIPELINE_DONE.txt

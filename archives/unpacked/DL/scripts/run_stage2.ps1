Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
New-Item -ItemType Directory -Force Results\stage2 | Out-Null
& ..\.venv\Scripts\python.exe -m phantomjam.stage2.sweep --config Configs/stage2/candidates.toml --workers 16 *> Results\stage2\sweep_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage2.evaluate --config Configs/stage2/candidates.toml --vs-stage1 U-roll --vs-stage1 M-roll *> Results\stage2\evaluate_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage2\PIPELINE_DONE.txt

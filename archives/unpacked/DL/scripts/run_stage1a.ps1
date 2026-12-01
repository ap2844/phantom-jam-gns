Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
& ..\.venv\Scripts\python.exe -m phantomjam.stage1.sweep --config Configs/stage1/ablation.toml --workers 16 *> Results\stage1\sweep_stdout.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage1.evaluate --config Configs/stage1/ablation.toml *> Results\stage1\evaluate_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage1\PIPELINE_DONE.txt

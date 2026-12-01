Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.cv --config Configs/stage6/candidates.toml --workers 12 *> Results\stage6\cv_stdout2.log
& ..\.venv\Scripts\python.exe -m phantomjam.stage6.evaluate --config Configs/stage6/candidates.toml --vs-stage1 U-roll *> Results\stage6\evaluate2_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage6\PIPELINE_DONE.txt

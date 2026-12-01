# Stage 11 pipeline (resumable): full-data fits -> CV fits -> evaluate -> summarize -> PIPELINE_DONE.txt.  14 workers max.
# Launch detached:  Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-File','scripts\run_stage11.ps1'
Set-Location "C:\Users\Anvay 4\Downloads\DL\work"
$env:PYTHONPATH = "Src"
New-Item -ItemType Directory -Force Results\stage11 | Out-Null
$py = "..\.venv\Scripts\python.exe"
& $py -m phantomjam.stage11.sweep --workers 14 *>> Results\stage11\sweep_stdout.log
& $py -m phantomjam.stage11.sweep --cv --workers 14 *>> Results\stage11\cv_stdout.log
& $py -m phantomjam.stage11.evaluate *>> Results\stage11\evaluate_stdout.log
& $py -m phantomjam.stage11.summarize *>> Results\stage11\summarize_stdout.log
"done $(Get-Date -Format o)" | Out-File Results\stage11\PIPELINE_DONE.txt

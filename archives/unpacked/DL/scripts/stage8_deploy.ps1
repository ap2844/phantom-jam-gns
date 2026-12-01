# Stage 8: copy code (and data if hashes differ) to ~/dl_stage8 on the HPC. Key auth only.
$ErrorActionPreference = "Stop"
$key = "$env:USERPROFILE\.ssh\id_ed25519_hpc"
$remote = "siddharth.singh.ug24@10.1.45.201"
$work = Join-Path $PSScriptRoot "..\work" | Resolve-Path
$ssh = @("-i", $key, "-o", "BatchMode=yes")
& ssh @ssh $remote "mkdir -p ~/dl_stage8/code/phantomjam/stage8 ~/dl_stage8/Configs/splits ~/dl_stage8/data/astazero ~/dl_stage8/logs ~/dl_stage8/out && touch ~/dl_stage8/pyproject.toml ~/dl_stage8/code/phantomjam/__init__.py"
& scp @ssh "$work\Src\phantomjam\config.py" "$work\Src\phantomjam\splits.py" "${remote}:dl_stage8/code/phantomjam/"
& scp @ssh "$work\Configs\splits\by_run_time_blocks.toml" "${remote}:dl_stage8/Configs/splits/"
& scp @ssh "$work\Src\phantomjam\stage8\__init__.py" "$work\Src\phantomjam\stage8\torch_train.py" "$work\Src\phantomjam\stage8\torch_smoke.py" "${remote}:dl_stage8/code/phantomjam/stage8/"
& scp @ssh "$work\Src\phantomjam\stage8\job_stage8.sh" "${remote}:dl_stage8/job_stage8.sh"
if ($args -contains "--data") {
  & scp @ssh "$work\Data\processed\astazero\pairs.parquet" "$work\Data\processed\astazero\events_v4.parquet" "${remote}:dl_stage8/data/astazero/"
}
& ssh @ssh $remote "sed -i 's/\r$//' ~/dl_stage8/job_stage8.sh; sha256sum ~/dl_stage8/data/astazero/*.parquet"

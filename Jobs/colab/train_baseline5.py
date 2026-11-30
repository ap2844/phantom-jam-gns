"""Colab runner for the registered Baseline 5 (unconstrained cf-stability MLP, seed 0, one model per type).

Run in a Colab cell (GPU optional; the run is ~70-105 min on CPU, much less on a GPU):

    %run train_baseline5.py /content/drive/MyDrive/phantomjam/pairs.parquet

Arguments:
    pairs_path      path to pairs.parquet on Google Drive (Data/processed/astazero/pairs.parquet from the repo owner)
    --drive-out     Drive folder for outputs (default: /content/drive/MyDrive/phantomjam/baseline5_registered)
    --branch        branch to clone (default person2/baselines; must contain commit with train_baseline5.py)
    --types         controller types to train (default: all three)

Needs a Colab Secret named GITHUB_TOKEN (read access to the repo), with notebook access switched on.
The token is used only for the clone; it is removed from the remote URL afterwards and never printed.
Outputs on Drive: {type}_seed_0.pt, {type}_seed_0.csv, run_record_{type}.json, run_log.txt.
Settings come from Configs/baselines.toml in the clone; nothing is set here.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "github.com/subhisabharwal/phantom-jam-gns.git"


def sh(cmd, **kw):
    print("$", " ".join(cmd) if isinstance(cmd, list) else cmd, flush=True)
    subprocess.run(cmd, check=True, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pairs_path")
    ap.add_argument("--drive-out", default="/content/drive/MyDrive/phantomjam/baseline5_registered")
    ap.add_argument("--branch", default="person2/baselines")
    ap.add_argument("--types", nargs="+", default=["human", "ACC-min", "ACC-max"])
    ap.add_argument("--workdir", default="/content/phantom-jam-gns")
    args, _ = ap.parse_known_args()   # ignore Jupyter's own arguments

    from google.colab import drive, userdata   # only exists on Colab
    drive.mount("/content/drive")
    pairs = Path(args.pairs_path)
    if not pairs.is_file():
        sys.exit(f"pairs.parquet not found at {pairs}")
    out = Path(args.drive_out)
    out.mkdir(parents=True, exist_ok=True)

    token = userdata.get("GITHUB_TOKEN")
    work = Path(args.workdir)
    if work.exists():
        shutil.rmtree(work)
    sh(["git", "clone", "--quiet", "--branch", args.branch, "--depth", "1",
        f"https://x-access-token:{token}@{REPO}", str(work)])
    sh(["git", "-C", str(work), "remote", "set-url", "origin", f"https://{REPO}"])   # drop the token
    del token

    # Colab's own numpy/pandas/torch are used; the repo is only put on the path (no pinned reinstall).
    env = dict(os.environ, PYTHONPATH=str(work / "Src"))
    log = out / "run_log.txt"
    cmd = [sys.executable, "-u", "-m", "phantomjam.train_baseline5", "--pairs", str(pairs),
           "--out", str(out), "--types", *args.types]
    print("$", " ".join(cmd), flush=True)
    with open(log, "w") as fh:
        p = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            fh.write(line)
        code = p.wait()
    if code:
        sys.exit(f"training failed with exit code {code}; see {log}")
    print("done. Outputs:", sorted(x.name for x in out.iterdir()))


if __name__ == "__main__":
    main()

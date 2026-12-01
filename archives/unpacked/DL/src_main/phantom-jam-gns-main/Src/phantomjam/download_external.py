"""Download the external (non-openACC) datasets of Configs/datasets.toml into Data/raw/<name>/.

Sources: GitHub repositories (every file of the default branch), a public Google Drive folder
(through gdown), and a Socrata table (data.transportation.gov; a column subset, one CSV per run, plus
the dataset metadata and its attachments). Each folder gets MANIFEST.json with every file's size and
SHA-256. Nothing here computes an event, dip, D or label.

Usage:  python -m phantomjam.download_external --dataset cats_acc      (or --all; --list: files only)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from phantomjam.config import load_config, resolve

UA = {"User-Agent": "phantomjam-download/1.0"}


def _get(url: str, retries: int = 4, timeout: int = 120) -> bytes:
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except Exception:                      # noqa: BLE001 - retry any network error
            if i == retries - 1:
                raise
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def manifest(root: Path) -> dict:
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "MANIFEST.json":
            files[str(p.relative_to(root))] = {"bytes": p.stat().st_size,
                                               "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    out = {"files": files, "n_files": len(files), "total_bytes": sum(f["bytes"] for f in files.values())}
    (root / "MANIFEST.json").write_text(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------- GitHub
def github_files(repo: str) -> list[dict]:
    meta = json.loads(_get(f"https://api.github.com/repos/{repo}"))
    br = meta["default_branch"]
    tree = json.loads(_get(f"https://api.github.com/repos/{repo}/git/trees/{br}?recursive=1"))
    return [{"path": t["path"], "size": t.get("size"), "branch": br}
            for t in tree["tree"] if t["type"] == "blob"]


def download_github(c: dict, root: Path, list_only: bool) -> None:
    for f in github_files(c["repo"]):
        print(f"{f['size']:>9}  {f['path']}")
        if list_only:
            continue
        dst = root / f["path"]
        if dst.exists() and dst.stat().st_size == f["size"]:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = (f"https://raw.githubusercontent.com/{c['repo']}/{f['branch']}/"
               + urllib.parse.quote(f["path"]))
        dst.write_bytes(_get(url))


# ---------------------------------------------------------------- Google Drive
def download_gdrive(c: dict, root: Path, list_only: bool) -> None:
    import gdown                                # only needed for this source
    fs = gdown.download_folder(c["url"], output=str(root), quiet=True, skip_download=list_only)
    for f in fs:
        print(getattr(f, "path", f))


# ---------------------------------------------------------------- Socrata
def socrata_fields(c: dict, meta: dict) -> list[str]:
    want_v = set(c["columns_per_vehicle"])
    out = []
    for col in meta["columns"]:
        name = col["name"]
        base, _, suf = name.rpartition("-")
        if name in c["columns_common"] or (suf in c["vehicle_suffixes"] and base in want_v):
            out.append(col["fieldName"])
    return out


def download_socrata(c: dict, root: Path, list_only: bool) -> None:
    dom, ds = c["domain"], c["dataset_id"]
    meta_b = _get(f"https://{dom}/api/views/{ds}.json")
    meta = json.loads(meta_b)
    runs = json.loads(_get(f"https://{dom}/resource/{ds}.json?" + urllib.parse.urlencode(
        {"$select": "run,count(*)", "$group": "run", "$order": "run", "$limit": 10000})))
    print(f"{meta['name']}: {len(runs)} runs, "
          f"{sum(int(r['count']) for r in runs)} rows; licence {meta.get('license', {}).get('name')}")
    if list_only:
        return
    (root / "metadata.json").write_bytes(meta_b)
    for a in meta.get("metadata", {}).get("attachments", []):
        dst = root / "docs" / a["filename"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes(_get(f"https://{dom}/api/views/{ds}/files/{a['assetId']}"
                                 f"?download=true&filename={urllib.parse.quote(a['filename'])}"))
    fields = socrata_fields(c, meta)
    (root / "runs").mkdir(exist_ok=True)
    for r in runs:
        run, n = int(float(r["run"])), int(r["count"])
        dst = root / "runs" / f"run{run:02d}.csv"
        if dst.exists():
            continue
        parts = []
        for off in range(0, n, c["page_rows"]):
            q = {"$select": ",".join(fields), "$where": f"run={run}", "$order": ":id",
                 "$limit": c["page_rows"], "$offset": off}
            body = _get(f"https://{dom}/resource/{ds}.csv?" + urllib.parse.urlencode(q), timeout=600)
            lines = body.split(b"\n", 1)
            parts.append(body if not parts else (lines[1] if len(lines) > 1 else b""))
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(b"".join(parts))
        tmp.rename(dst)
        print(f"run {run}: {n} rows")


SOURCES = {"github": download_github, "gdrive_folder": download_gdrive, "socrata": download_socrata}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true", help="list files, download nothing")
    ap.add_argument("--config", default="Configs/datasets.toml")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)["dataset"]
    for name in (list(cfg) if args.all else args.dataset):
        c = cfg[name]
        root = resolve(c["raw_dir"])
        root.mkdir(parents=True, exist_ok=True)
        print(f"== {name} -> {root}")
        SOURCES[c["source"]](c, root, args.list)
        if not args.list:
            m = manifest(root)
            print(f"{name}: {m['n_files']} files, {m['total_bytes'] / 2**20:.1f} MB")


if __name__ == "__main__":
    main()

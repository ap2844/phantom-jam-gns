"""Download openACC campaigns from the JRC open-data FTP (HTTPS index), one file at a time.

Lists a campaign's folder index (recursively) and fetches each file into Configs/campaigns.toml's
raw_dir. Never fetches the root recursively. Files already present with the listed size class are
skipped. Standard library only, so it runs from a plain venv on any OS.

Usage:  python -m phantomjam.download --campaign astazero      (or --all; --list to only list)
"""
from __future__ import annotations

import argparse
import re
import urllib.parse
import urllib.request
from pathlib import Path

from phantomjam.config import load_config, resolve

BASE = "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/TransportExpData/JRCDBT0001/LATEST/"
ROW = re.compile(r'<a href="([^"]+)">[^<]*</a></td><td align="right">([^<]*)</td>'
                 r'<td align="right">([^<]*)</td>')


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "phantomjam-download"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def list_folder(folder: str) -> list[tuple[str, str]]:
    """[(relative path inside the campaign folder, size text)] for every file, recursively."""
    out = []

    def walk(url: str, rel: str) -> None:
        for href, _, size in ROW.findall(_get(url).decode("utf-8", "replace")):
            if href.startswith(("/", "?", "..")):
                continue
            if href.endswith("/"):
                walk(urllib.parse.urljoin(url, href), rel + urllib.parse.unquote(href))
            else:
                out.append((rel + urllib.parse.unquote(href), size.strip()))

    walk(BASE + urllib.parse.quote(folder) + "/", "")
    return out


def download(name: str, camps: dict, only_list: bool = False) -> None:
    c = camps["campaign"][name]
    files = list_folder(c["ftp_folder"])
    print(f"{name}: {len(files)} files in {c['ftp_folder']}/")
    if only_list:
        for rel, size in files:
            print(f"  {size:>6}  {rel}")
        return
    dest = resolve(c["raw_dir"])
    for rel, _ in files:
        out = dest / rel
        if out.exists() and out.stat().st_size > 0:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        url = BASE + urllib.parse.quote(f"{c['ftp_folder']}/{rel}")
        tmp = out.with_suffix(out.suffix + ".part")
        tmp.write_bytes(_get(url))
        tmp.replace(out)
    print(f"  -> {dest} ({len(list(Path(dest).iterdir()))} files)")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list", action="store_true", help="list the files, download nothing")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    args = ap.parse_args(argv)
    camps = load_config(args.campaigns)
    for name in (list(camps["campaign"]) if args.all else args.campaign):
        download(name, camps, args.list)


if __name__ == "__main__":
    main()

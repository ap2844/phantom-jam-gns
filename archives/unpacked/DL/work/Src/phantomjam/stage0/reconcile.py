"""S2: SHA-256 reconciliation of the two pristine extracts (read-only on both)."""
from __future__ import annotations

import pandas as pd

from phantomjam.stage0.common import OUT, SID, SUB, sha256

MUST_MATCH = ["Configs/events_v4.toml", "Src/phantomjam/dip_rules.py", "Src/phantomjam/events_v4.py",
              "Src/phantomjam/evaluate.py", "Src/phantomjam/splits.py", "Src/phantomjam/load_openacc.py"]


def _walk(root):
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            out[p.relative_to(root).as_posix()] = p
    return out


def _norm_hash(p) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def reconcile() -> dict:
    a, b = _walk(SID), _walk(SUB)
    rows = []
    for rel in sorted(set(a) | set(b)):
        ha = sha256(a[rel]) if rel in a else None
        hb = sha256(b[rel]) if rel in b else None
        if ha and hb:
            status = "identical" if ha == hb else "differs"
            nn = (_norm_hash(a[rel]) == _norm_hash(b[rel])) if ha != hb else True
        else:
            status = "only_in_sidold" if ha else "only_in_main"
            nn = None
        rows.append({"path": rel, "status": status, "identical_ignoring_line_endings": nn,
                     "sha256_sidold": ha, "sha256_main": hb,
                     "size_sidold": a[rel].stat().st_size if rel in a else None,
                     "size_main": b[rel].stat().st_size if rel in b else None})
    df = pd.DataFrame(rows)
    must = [r for r in df.path if (r.startswith("Docs/prereg") and r.endswith(".md"))
            or r.startswith("Configs/splits/") or r in MUST_MATCH]
    explicit = df[df.path.isin(must)][["path", "status", "identical_ignoring_line_endings"]]
    handoffs = {}
    for name, root in (("sidold", SID), ("main", SUB)):
        for fn in ("HANDOFF.md", "STATE.md"):
            f = root / fn
            if f.exists():
                txt = f.read_text(encoding="utf-8", errors="replace")
                handoffs[f"{name}/{fn}"] = [ln.strip() for ln in txt.splitlines()
                                            if "not been trained" in ln or "Nothing has been trained" in ln
                                            or "nothing has been trained" in ln][:3]
    counts = df.status.value_counts().to_dict()
    return {"table": df, "explicit": explicit, "counts": counts, "handoff_mentions": handoffs,
            "explicit_all_identical": bool((explicit.status == "identical").all()) if len(explicit) else False}


def write(res: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = res["table"]
    df.to_csv(OUT / "repo_reconciliation.csv", index=False)
    L = ["# Repository reconciliation (S2)", "",
         f"Trees: `src_sidold/phantom-jam-gns-sidold-main` (A, Siddharth) vs `src_main/phantom-jam-gns-main` (B, Subhi). "
         "SHA-256 of every file (excluding `__pycache__`).", "",
         "| status | files |", "| --- | --- |"]
    L += [f"| {k} | {v} |" for k, v in sorted(res["counts"].items())]
    L += ["", "## Files that must be identical (prereg*, events_v4.toml, splits, frozen modules)", "",
          "| path | status | identical ignoring CRLF |", "| --- | --- | --- |"]
    L += [f"| {r.path} | {r.status} | {r.identical_ignoring_line_endings} |" for r in res["explicit"].itertuples()]
    L += ["", f"All explicitly required files identical: **{res['explicit_all_identical']}**.", ""]
    for status in ("differs", "only_in_main"):
        sub = df[df.status == status]
        L += [f"## {status} ({len(sub)})", ""]
        L += ["| path | identical ignoring CRLF |", "| --- | --- |"] if status == "differs" else ["| path |", "| --- |"]
        for r in sub.itertuples():
            L.append(f"| {r.path} | {r.identical_ignoring_line_endings} |" if status == "differs" else f"| {r.path} |")
        L.append("")
    only_a = df[df.status == "only_in_sidold"]
    by_top = only_a.path.str.split("/").str[0].value_counts().to_dict()
    L += [f"## only_in_sidold ({len(only_a)}) - by top-level folder", "", f"{by_top}", "",
          "Full per-file listing: `repo_reconciliation.csv`.", "", "## 'Nothing has been trained' vs existing checkpoints", ""]
    for k, v in res["handoff_mentions"].items():
        L.append(f"- `{k}`: {v if v else 'no such statement'}")
    L += ["", "Subhi's `Results/models/baseline5_cf_stability_mlp/` holds 15 trained `.pt` checkpoints + 15 history "
          "CSVs (3 controller types x 5 seeds), so the HANDOFF statement is stale in `src_main`.", ""]
    (OUT / "repo_reconciliation.md").write_text("\n".join(L), encoding="utf-8")

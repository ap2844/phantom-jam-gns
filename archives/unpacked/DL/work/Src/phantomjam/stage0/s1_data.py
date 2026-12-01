"""S1: rebuild (optional) and verify the frozen data tables without changing any rule.

rebuild(): runs phantomjam.load_openacc.main and phantomjam.events_v4.main(['--campaign','astazero']) under
a guard. Both modules write into committed `Results/...` paths (and, on Windows, with CRLF line endings,
and the all-campaign overview `Results/events_v4/summary.md` is regenerated from only the campaigns whose
parquets exist). The guard hashes every file under `work/Results` (outside `Results/stage0`) before the run,
keeps the regenerated versions of any changed file in `Results/stage0/s1_regenerated/`, restores the
originals from `src_sidold` (byte copy) and reports the differences, including a line-ending-normalised
comparison. Nothing is ever left modified.
"""
from __future__ import annotations

import hashlib
import shutil

import pandas as pd

from phantomjam.learn_data import validate_frozen_counts
from phantomjam.stage0.common import OUT, SID, WORK, sha256

PAIRS = WORK / "Data/processed/astazero/pairs.parquet"
EVENTS = WORK / "Data/processed/astazero/events_v4.parquet"
EXPECTED_ROWS, EXPECTED_CHUNKS = 539_147, 867


def _snapshot() -> dict:
    return {p.relative_to(WORK).as_posix(): sha256(p) for p in (WORK / "Results").rglob("*")
            if p.is_file() and "stage0" not in p.relative_to(WORK / "Results").parts[:1]}


def _lf(path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rebuild() -> dict:
    from phantomjam import events_v4, load_openacc
    before = _snapshot()
    load_openacc.main([])
    events_v4.main(["--campaign", "astazero"])
    after = _snapshot()
    changed = sorted(k for k in before if after.get(k) != before[k])
    new = sorted(k for k in after if k not in before)
    rep = {"changed_by_frozen_modules": [], "new_files": new}
    keep = OUT / "s1_regenerated"
    keep.mkdir(parents=True, exist_ok=True)
    for rel in changed:
        p, orig = WORK / rel, SID / rel
        keep_name = rel.replace("/", "__")
        shutil.copy2(p, keep / keep_name)
        entry = {"path": rel, "identical_after_line_ending_normalisation": _lf(p) == _lf(orig)}
        shutil.copy2(orig, p)                    # restore the committed bytes
        entry["restored_byte_identical_to_sidold"] = sha256(p) == sha256(orig) == before[rel]
        rep["changed_by_frozen_modules"].append(entry)
    for rel in new:                              # nothing new is expected; remove and record if it happens
        (WORK / rel).unlink()
    rep["tree_identical_to_before"] = _snapshot() == before
    return rep


def verify() -> dict:
    pairs = pd.read_parquet(PAIRS)
    events = pd.read_parquet(EVENTS)
    counts = validate_frozen_counts(events)          # asserts the frozen numbers
    return {
        "pair_rows": int(len(pairs)), "pair_rows_expected": EXPECTED_ROWS,
        "chunks": int(pairs["chunk_id"].nunique()), "chunks_expected": EXPECTED_CHUNKS,
        "pair_counts_match": bool(len(pairs) == EXPECTED_ROWS and pairs["chunk_id"].nunique() == EXPECTED_CHUNKS),
        "frozen_counts": counts, "frozen_counts_asserted": True,
        "events_v4_rows": int(len(events)),
        "test_required_rows": int((events[events.split == "test"].scored.astype(bool)
                                   & events[events.split == "test"].D.notna()).sum()),
        "sha256_pairs_parquet": sha256(PAIRS), "sha256_events_v4_parquet": sha256(EVENTS),
    }

"""python -m phantomjam.stage3.evaluate --config Configs/stage3/candidates.toml [--out Results/stage3]
        [--vs-stage1 NAME ...] [--vs-stage2 NAME ...] [--stage1-dir Results/stage1] [--stage2-dir Results/stage2]

Runs stage2.evaluate.main unchanged after install() (gru loading, stage3 config loader). `--vs-stage2 NAME` compares against
<stage2-dir>/predictions/NAME_seed{s}.csv / NAME_ensemble.csv; internally the comparator is passed as "s2:NAME" and the
output labels/notes are rewritten afterwards from "stage1:s2:NAME" to "stage2:NAME".
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from phantomjam.stage3 import registry  # noqa: E402


def _pop_multi(argv, flag):
    vals, rest, i = [], [], 0
    while i < len(argv):
        if argv[i] == flag and i + 1 < len(argv):
            vals.append(argv[i + 1])
            i += 2
        elif argv[i].startswith(flag + "="):
            vals.append(argv[i].split("=", 1)[1])
            i += 1
        else:
            rest.append(argv[i])
            i += 1
    return vals, rest


def _pop_one(argv, flag, default):
    vals, rest = _pop_multi(argv, flag)
    return (vals[-1] if vals else default), rest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    vs2, argv = _pop_multi(argv, "--vs-stage2")
    s2dir, argv = _pop_one(argv, "--stage2-dir", str(registry.S2_OUT))
    registry.install(s2dir)
    from phantomjam.stage2 import evaluate as E2
    if "--config" not in argv and not any(x.startswith("--config=") for x in argv):
        argv += ["--config", "Configs/stage3/candidates.toml"]
    vs1, rest = _pop_multi(argv, "--vs-stage1")
    names = (vs1 or ["U-roll"]) + ["s2:" + n for n in vs2]
    for n in names:
        rest += ["--vs-stage1", n]
    out, _ = _pop_one(rest, "--out", str(registry.OUT))
    rc = E2.main(rest)
    if vs2:
        for f in ("paired_bootstrap.json", "paired_summary.csv", "summary.md"):
            p = Path(out) / f
            if p.exists():
                t = p.read_text(encoding="utf-8")
                for n in vs2:
                    t = t.replace(f"stage1:s2:{n}", f"stage2:{n}").replace(f"Stage-1 comparator 's2:{n}'",
                                                                          f"Stage-2 comparator '{n}'")
                p.write_text(t, encoding="utf-8")
    return rc


if __name__ == "__main__":
    sys.exit(main())

"""python -m phantomjam.stage5.evaluate --config Configs/stage5/candidates.toml [--out Results/stage5]
        [--vs-stage1 NAME ...] [--vs-stage2 NAME ...] [--stage1-dir ...] [--stage2-dir ...] [--rnn-mode persistent|window_reset]

Runs stage2.evaluate.main unchanged after stage5 registry install (gru/lstm loading, penalty configs). Dev/test scores,
seed ensembles, paired event bootstrap vs Stage-1 comparators (`--vs-stage1 U-roll`, default) and optionally Stage-2
comparators. `--rnn-mode window_reset` replays gru/lstm checkpoints with the cf-stability window-reset forward (each step
re-runs the L-window from a zero state) instead of the persistent state used in training (evaluation-only variant).
"""
import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from phantomjam.stage3 import registry as R3  # noqa: E402
from phantomjam.stage3.evaluate import _pop_multi, _pop_one  # noqa: E402
from phantomjam.stage5 import registry  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    vs2, argv = _pop_multi(argv, "--vs-stage2")
    s2dir, argv = _pop_one(argv, "--stage2-dir", str(R3.S2_OUT))
    mode, argv = _pop_one(argv, "--rnn-mode", "persistent")
    R3.install(s2dir)
    registry.install()
    registry.set_rnn_mode(mode)
    from phantomjam.stage2 import evaluate as E2
    if "--config" not in argv and not any(x.startswith("--config=") for x in argv):
        argv += ["--config", "Configs/stage5/candidates.toml"]
    vs1, rest = _pop_multi(argv, "--vs-stage1")
    for n in (vs1 or ["U-roll"]) + ["s2:" + n for n in vs2]:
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

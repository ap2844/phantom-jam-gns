"""Stage 4 (Phase C1 + D1): differentiable disturbance-amplification (event) loss and leave-one-run-out CV.

Builds on the unchanged Stage 0/1 modules (numpy engine, canonical replay, scoring). Never imports torch or
scipy compiled modules. Nothing here edits Stage 0-3 files.
"""
import phantomjam.stage0  # noqa: F401

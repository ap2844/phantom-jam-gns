"""Stage 3 infrastructure: per-controller GRU model, gap barrier on the rollout loss, entry points.

Everything here is NEW code layered on stage2/stage1/stage0 (imported unchanged; no stage2 file is edited).
The stage2 model registry is extended by explicit injection (`phantomjam.stage3.registry.install`, documented there).
Never imports torch or scipy compiled modules.
"""
import phantomjam.stage0  # noqa: F401

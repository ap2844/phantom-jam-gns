"""Stage 2: stateful models (acceleration lag, history-window MLP) on the Stage-1 numpy engine.

Stage 1 modules are imported unchanged; nothing here alters the behaviour of Stage 1 configurations.
Never imports torch or scipy compiled modules.
"""
import phantomjam.stage0  # noqa: F401

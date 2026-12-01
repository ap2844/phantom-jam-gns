"""Stage 1: numpy-only training engine (hand-written backprop incl. BPTT through the rollout).

Never imports torch or scipy compiled modules. `import phantomjam.stage0` installs the numpy shim.
"""
import phantomjam.stage0  # noqa: F401

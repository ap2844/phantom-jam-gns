"""Stage 0 / 0B: torch-free and (where required) scipy-free evaluation of Subhi's checkpoints.

Importing this package installs numpy-only stand-ins for the few scipy functions the frozen
modules need (scipy.signal.savgol_filter, scipy.integrate.cumulative_trapezoid,
scipy.stats.rankdata) because the machine's Application Control policy blocks scipy's
cython_blas extension. The frozen modules themselves are never edited.
"""
from phantomjam.stage0 import scipy_shim as _scipy_shim

_scipy_shim.install()

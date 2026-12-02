"""Stage 10 (overnight): config-driven experiments for the audit hypotheses A2, A3, B1, B2, C1, C2, D1-D3, E1, E3.

New code paths only; stage0-9 modules are imported, never modified. With every new option off, `train.train_g`
dispatches to the unchanged stage-1 loss functions and is bit-identical to `stage6.train.train_mlp`.
"""

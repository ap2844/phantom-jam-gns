# Research implementation
Audit whether target-corrected training noise biases disturbance amplification.
Binding: Docs/prereg.md and amendments 1–3; Configs/baselines.toml. Never edit frozen rules, data splits, labels, or scoring. Preserve existing teammate work.
Units: x=[gap metres, leader-minus-follower m/s, follower m/s], dt=.1 s. Semi-implicit Euler, speed floor zero; count non-positive gaps. Physical derivatives (+,+,-); margin .5*fv²-fdv*fv-fs never enters loss. Verify linear known answers -.110,+.254, normalization chain rule, Kalman and noise corruption before sweeps.
Controller-conditioned model follows original task; record draft conflicts in Docs/model_spec.md.
Training uses train only; validation only for selection; test only final evaluation. No synthetic replacement for missing primary data. Results must distinguish implemented/executed/validated.
Use courses/course/rtx, one GPU, <=2 running jobs and <=10 submitted, <=12h, no H200; only Siddharth's authorized account. Home stores durable data. No push authorized.
Capitalized top folders, lowercase modules, Python>=3.11 plain venv. Data, checkpoints, files>5MB excluded from Git.
One primary agent; at most two scoped helpers, no recursive delegation or overlapping writes. Maintain STATE.md and TASKS.md.

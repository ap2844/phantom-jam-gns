# Extensions: post hoc models

Everything in this folder comes from branch `sota`, commit `18aa560`, of this repository. It is **post hoc**: these models were built and chosen after the registered test set had been seen. None of them changes the registered Pass 1 verdict, which is **NOT PASSED**.

## What is here

| Path | Content | Source in `sota@18aa560` |
| --- | --- | --- |
| `Src/phantomjam/` | the modules behind the models below and everything they import | `archives/unpacked/DL/work/Src/` |
| `Configs/` | their configs (stage 12 left out) | `.../work/Configs/` |
| `Results/stage1/runs/U-roll/` | U-roll weights: one net per controller type, 5 seeds | `.../work/Results/` |
| `Results/stage7/runs/U-ft/` | U-ft weights: U-roll fine-tuned per controller type | `.../work/Results/` |
| `Results/stage6/runs/V-ft/` | V-ft weights: U-roll fine-tuned per controller type × follower vehicle | `.../work/Results/` |
| `Results/stage5/runs/cf-MLP-jac/` | cf-MLP-jac weights, the parent of cf-V-ft | `.../work/Results/` |
| `Results/stage11/runs/cf-V-ft/`, `IDM-type/`, `IDM-veh/` | cf-V-ft weights; IDM parameters per type and per type × vehicle | `.../work/Results/` |
| `Results/stage*/predictions/` | saved per-pair predictions of U-roll, cf-MLP-jac, V-ft and cf-V-ft (each seed and the seed mean) | extracted from the sota archive; all 24 files match the SHA-256 recorded in `audit/final_test_audit.json` |
| `Results/learned/` | Pass 2 (`fixed_budget/`) and its provenance note | `.../work/Results/learned/` |
| `Results/stage*/*.md`, `*.json` | the stored summaries the submission documents quote | `.../work/Results/` |
| `audit/` | test-set and cross-validation audits (run-level swap p values) | `audit/` |
| `pyproject.toml` | **not from sota**; makes this folder the root of its own tree | |

All files copied from `sota` are byte-identical to the originals. The folders keep sota's names (`Src`, `Configs`, `Results`, and the run names such as `V-ft` and `ACC-max_seed0`) because the mirrored code builds its paths from them.

## What is not here

- The run manifests (`manifest.json`) of V-ft, cf-V-ft and U-ft. They record paths on a personal machine. Replaying a model needs only `params.npz`. The completeness check of the mirrored stage 6, 7 and 11 loaders looks for the manifest, so those scripts report these runs as missing.
- Training histories (`history.csv`), which `sota` does not hold.
- The predictions and weights of the single-fit cf MLP (pooled Spearman 0.879). In `sota` they are outside the folders taken here. Its stored scores are in `audit/final_test_audit.json`.
- Inputs that parts of `stage0` expect from other archives, so those comparison scripts do not run from this folder.

## Using the code

The package here is also called `phantomjam`. Never put `Extensions/Src` and the repository's `Src` on the path of the same process. To import the mirrored package, start a separate process:

```bash
cd Extensions && PYTHONPATH=Src python -c "import phantomjam.stage6.models"
```

Importing `phantomjam.stage0` registers numpy stand-ins for a few scipy functions when the real scipy cannot be imported. The repository's own code and tests never import this package: `Src/phantomjam/ext_models.py` loads the two numpy-only files it needs by file path, under other module names.

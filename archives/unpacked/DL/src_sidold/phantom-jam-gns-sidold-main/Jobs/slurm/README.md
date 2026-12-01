# Cluster job files

Nothing has been run on the cluster yet. If jobs are added here, they must use:

- `--account=courses --qos=course --partition=rtx`
- 1 GPU (`--gres=gpu:1g.24gb:1` or `--gres=gpu:2g.48gb:1`), never h200
- `--time=12:00:00` at most
- at most 2 running and 10 submitted jobs

Keep raw data under /home; /scratch is purged. Check the cluster's Python version first (3.11+ is needed).

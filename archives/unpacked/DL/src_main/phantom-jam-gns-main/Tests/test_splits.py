"""Split assignment on a synthetic pair table."""
import numpy as np
import pandas as pd

from phantomjam.splits import assign_split, lovo_folds, split_counts


def fake_pairs():
    rows = []
    runs = [("2019-07-04_platoon3", "2019-07-04", "human"), ("2019-07-04_platoon4", "2019-07-04", "ACC-max"),
            ("2019-07-04_platoon5", "2019-07-04", "ACC-min"), ("2019-07-05_platoon1", "2019-07-05", "ACC-min")]
    veh = ["Tesla(Model3)", "BMW(X5)", "Audi(A6)", "Mercedes(AClass)"]
    for run, date, ct in runs:
        for pos in range(2, 6):
            t = 1.0 + 0.1 * np.arange(6000)  # 600 s, ten 60 s chunks
            c = (np.arange(6000) // 600)
            rows.append(pd.DataFrame({"run_id": run, "date": date, "controller_type": ct, "position": pos,
                                      "follower_vehicle": veh[pos - 2], "t": t,
                                      "chunk_id": [f"{run}_p{pos}_c{k:03d}" for k in c]}))
    return pd.concat(rows, ignore_index=True)


def test_by_run_and_by_day():
    p = fake_pairs()
    lab = assign_split(p, {"kind": "runs", "test": ["2019-07-04_platoon3"], "val": ["2019-07-04_platoon5"]})
    assert (lab[p["run_id"] == "2019-07-04_platoon3"] == "test").all()
    assert (lab[p["run_id"] == "2019-07-04_platoon5"] == "val").all()
    assert (lab[p["run_id"] == "2019-07-04_platoon4"] == "train").all()
    lab = assign_split(p, {"kind": "days", "test": ["2019-07-05"], "val": []})
    assert set(lab[p["date"] == "2019-07-05"]) == {"test"}


def test_lovo():
    p = fake_pairs()
    folds = dict(lovo_folds(p, {"kind": "lovo", "holdout_vehicle": "BMW(X5)"}))
    assert len(folds) == 4
    lab = folds["BMW(X5)"]
    assert set(p.loc[lab == "test", "follower_vehicle"]) == {"BMW(X5)"}


def test_time_blocks_buffer_and_no_straddle():
    p = fake_pairs()
    cfg = {"kind": "runs_time_blocks", "test": ["2019-07-05_platoon1"], "val": [],
           "time_blocks": {"runs": ["2019-07-04_platoon4"], "test_fraction": 0.3, "buffer_s": 60.0}}
    lab = assign_split(p, cfg)
    m = p["run_id"] == "2019-07-04_platoon4"
    sub, sl = p[m], lab[m]
    assert set(sl) == {"train", "test", "excluded"}
    # whole chunks only
    assert (sub.assign(l=sl).groupby("chunk_id")["l"].nunique() == 1).all()
    # at least buffer_s between the last train sample and the first test sample
    assert sub.loc[sl == "test", "t"].min() - sub.loc[sl == "train", "t"].max() >= 60.0
    counts = split_counts(p, lab)
    assert counts.loc["ACC-max", "test"] > 0

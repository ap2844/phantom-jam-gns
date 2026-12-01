"""Speed-noise measurement and leader-only slowdown counts for a campaign (no event, dip, D or label).

Noise, measured on steady-speed stretches of every car's recorded speed, at the file's own sampling
rate (1 Hz files: the original 1 s samples only, not the 0.1 s interpolation):
  steady stretch: at least 20 s where the speed stays within a 1 m/s range and above 5 m/s, no
                  missing sample (stretches are cut into non-overlapping 20 s pieces);
  sigma_diff:     1.4826 x MAD of the second differences / sqrt(6) (white noise; drift and slow
                  oscillation cancel);
  sigma_resid:    SD of the residual from a centred 5 s moving average (catches noise correlated
                  over a few samples, but also includes real speed hunting).
  The dataset's noise is the larger of the two medians over all stretches of all cars (fixed before
  any floor was computed; a floor set too high only removes small dips).
Leader-only: the platoon leader's slowdowns under event rule v2 (amendment 1, A1, via
phantomjam.events_v2.classify) per file, with each one's leader depth (start level minus the leader's
minimum over its A1 window).

Usage:  python -m phantomjam.noise_audit --campaigns Configs/campaigns_external.toml --all
        -> Results/stats/<campaign>/noise.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from phantomjam.config import load_config, resolve
from phantomjam.events import leader_series, n_samples, stretches
from phantomjam.events_v2 import RULE_V1, classify, load_v2_config
from phantomjam.load_campaign import campaign_files, car_columns, read_generic

STEADY_S, RANGE_MPS, VMIN_MPS, MA_S = 20.0, 1.0, 5.0, 5.0


def steady_pieces(v: np.ndarray, dt: float) -> list[np.ndarray]:
    n = int(round(STEADY_S / dt))
    out = []
    ok = np.isfinite(v)
    for s0, s1 in stretches(ok):
        k = s0
        while k + n <= s1:
            seg = v[k:k + n]
            if seg.min() >= VMIN_MPS and seg.max() - seg.min() <= RANGE_MPS:
                out.append(seg)
                k += n
            else:
                k += max(1, n // 4)
    return out


def sigmas(seg: np.ndarray, dt: float) -> tuple[float, float]:
    d2 = np.diff(seg, 2)
    s_diff = 1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6)
    w = max(3, int(round(MA_S / dt)) | 1)
    ma = np.convolve(seg, np.ones(w) / w, mode="valid")
    resid = seg[w // 2: w // 2 + len(ma)] - ma
    return float(s_diff), float(resid.std())


def read_meta_rows(path) -> dict:
    rows = {}
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            if line.startswith("Time,"):
                break
            f = [x.strip() for x in line.rstrip("\r\n").split(",")]
            rows[f[0]] = f[1:]
    return rows


def audit(name: str, camps: dict) -> dict:
    c = camps["campaign"][name]
    cfg, cfg2 = load_v2_config("Configs/events_v2.toml")
    files = campaign_files(c) if c["loader"] == "generic" else None
    if files is None:
        from phantomjam.load_openacc import platoon_files
        files = platoon_files(resolve(c["raw_dir"]))
    per_file, pieces_all = {}, []
    for f in files:
        if c["loader"] == "generic":
            meta, df = read_generic(f)
            rows = read_meta_rows(f)
        else:
            from phantomjam.load_openacc import read_platoon
            meta, df = read_platoon(f)
            rows = {}
        step = 1.0 if rows.get("Raw_rate_hz", ["10"])[0] == "1" else 0.1
        sub = int(round(step / 0.1))
        cars = {}
        for i in car_columns(df)["speed"]:
            v = df[f"Speed{i}"].to_numpy(float)
            pcs = []                          # 1 Hz files: the original samples, per stretch
            for s0, s1 in stretches(np.isfinite(v)):
                pcs += steady_pieces(v[s0:s1:sub], step)
            sg = [sigmas(p, step) for p in pcs]
            pieces_all += [(a, b, step) for a, b in sg]
            cars[i] = {"steady_pieces": len(pcs),
                       "sigma_diff_median": float(np.median([a for a, _ in sg])) if sg else None,
                       "sigma_resid_median": float(np.median([b for _, b in sg])) if sg else None}
        t, lv, lead_pos = leader_series(c, f.name)
        ok = np.isfinite(lv)
        ok[1:] &= np.abs(np.diff(t) - 0.1) < 1e-6
        slows = []
        for s0, s1 in stretches(ok):
            v1 = lv[s0:s1]
            for s in classify(v1, cfg["event"], cfg2["event_v2"]):
                r = {"t_fall": float(t[s0 + s.k_fall]), "status": s.status}
                if s.rule is not None:
                    margin = n_samples(cfg["window"]["margin_s"] if s.rule == RULE_V1
                                       else cfg2["event_v2"]["margin_s"])
                    we = min(s.k_anchor + margin, len(v1) - 1)
                    r["leader_depth"] = float(s.level - v1[s.k_fall:we + 1].min())
                slows.append(r)
        per_file[f.name] = {"raw_step_s": step, "cars": cars, "leader_slowdowns": slows}
    sd = [a for a, _, _ in pieces_all]
    sr = [b for _, b, _ in pieces_all]
    summ = {"steady_pieces": len(pieces_all),
            "sigma_diff_median": float(np.median(sd)) if sd else None,
            "sigma_resid_median": float(np.median(sr)) if sr else None,
            "sigma_diff_p90": float(np.percentile(sd, 90)) if sd else None,
            "sigma_resid_p90": float(np.percentile(sr, 90)) if sr else None}
    summ["noise_mps"] = (max(summ["sigma_diff_median"], summ["sigma_resid_median"])
                         if sd else None)
    steps = sorted({x["raw_step_s"] for x in per_file.values()})
    summ["raw_steps_s"] = steps
    summ["by_step"] = {}
    for stp in steps:
        a = [x for x, _, z in pieces_all if z == stp]
        b = [y for _, y, z in pieces_all if z == stp]
        summ["by_step"][str(stp)] = {
            "files": sum(x["raw_step_s"] == stp for x in per_file.values()), "steady_pieces": len(a),
            "sigma_diff_median": float(np.median(a)) if a else None,
            "sigma_resid_median": float(np.median(b)) if b else None,
            "noise_mps": float(max(np.median(a), np.median(b))) if a else None}
    st = {}
    for x in per_file.values():
        for s in x["leader_slowdowns"]:
            st[s["status"]] = st.get(s["status"], 0) + 1
    summ["leader_slowdowns_by_status"] = st
    summ["leader_depths_v2"] = sorted(s["leader_depth"] for x in per_file.values()
                                      for s in x["leader_slowdowns"] if "leader_depth" in s)
    return {"campaign": name, "method": __doc__.split("Usage:")[0].strip(), "summary": summ,
            "files": per_file}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--campaign", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--campaigns", default="Configs/campaigns.toml")
    args = ap.parse_args(argv)
    camps = load_config(args.campaigns)
    names = [n for n, c in camps["campaign"].items() if c.get("loader") in ("generic", "astazero")] \
        if args.all else args.campaign
    for name in names:
        res = audit(name, camps)
        out = resolve(f"Results/stats/{name}/noise.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
        s = res["summary"]
        print(f"{name:14s} pieces {s['steady_pieces']:5d}  sigma_diff {s['sigma_diff_median']}  "
              f"sigma_resid {s['sigma_resid_median']}  steps {s['raw_steps_s']}  "
              f"leader {s['leader_slowdowns_by_status']}")


if __name__ == "__main__":
    main()

"""Fit the Round 22 offset table from the bias diagnosis jsons (4D-DRESS DEV people only).

    python scripts/r22_cal_fit.py BIAS_DIR [--out repose/data/offset_cal.json]

Per body part, signed distance m (scan minus our surface along the body normal, metres) of the bins with anchoring weight
in [0.05, 0.9) (bins a0, a1 of r19_dev/bias22.py), one value per person and bin (people with >= 50 points), model
m = b0 + b1 * x, x = bin angle / 45 (bin centres 7.5, 30, 45 deg), ridge 0.05 n on b1 only. A part is calibrated when at least two
of its a0/a1 bins are flagged by the diagnosis rule (|mean| >= 1.5 mm, same sign in >= 10 people).
"""
import argparse
import glob
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), ".."))
from repose.calib import PARTS  # noqa: E402

CENTRE = {"g0": 7.5, "g1": 30.0, "g2": 45.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default=osp.join(osp.dirname(osp.abspath(__file__)), "..", "repose", "data", "offset_cal.json"))
    a = ap.parse_args()
    rows = [json.load(open(f)) for f in sorted(glob.glob(osp.join(a.dir, "*.json")))]
    per = {}
    for r in rows:
        for k, (s, c) in r["bins"].items():
            v = per.setdefault(k, {}).setdefault(r["subject"], [0.0, 0])
            v[0] += s
            v[1] += c
    people = sorted({r["subject"] for r in rows})
    cal = {"alpha_lo": 0.05, "alpha_hi": 0.9, "angle_cap": 45.0, "unit": "m", "people": people, "parts": {}}
    for part in PARTS:
        pts, flagged, bins = [], 0, 0
        for ab in ("a0", "a1"):
            for g, x in CENTRE.items():
                k = f"{part}|{ab}|{g}"
                m = [s / c for s, c in per.get(k, {}).values() if c >= 50]
                if len(m) < len(people):
                    continue
                bins += 1
                same = max(sum(t > 0 for t in m), sum(t < 0 for t in m))
                flagged += abs(np.mean(m)) >= 0.0015 and same >= 10
                pts += [(x / 45.0, t) for t in m]
        if flagged < 2:
            print(f"{part:10s} not calibrated ({flagged}/{bins} bins flagged)")
            continue
        x, m = np.array(pts).T
        A = np.stack([np.ones_like(x), x], 1)
        reg = np.diag([0.0, 0.05 * len(x)])
        b0, b1 = np.linalg.solve(A.T @ A + reg, A.T @ m)
        cal["parts"][part] = {"b0": float(b0), "b1": float(b1), "n": len(x)}
        print(f"{part:10s} b0 {1000 * b0:+.2f} mm  b1 {1000 * b1:+.2f} mm  ({flagged}/{bins} bins flagged, {len(x)} points)")
    with open(a.out, "w") as fh:
        json.dump(cal, fh, indent=1)


if __name__ == "__main__":
    main()

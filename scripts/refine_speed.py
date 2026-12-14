"""Stage-1 refinement speed sweep: seconds per image, body error and stage times per setting.

Each folder <p5>/fit_k<k>_s<steps> is one refine_body.py run (--normal_every k --steps steps);
<p5>/body_error.json comes from eval_bodyfit.py with those folders as fits. ``--pick`` prints the
fastest setting with at most --max_s seconds per image and PA-PVE within --tol cm of k1_s150.

    python scripts/refine_speed.py --p5 <dir> [--pick] [--out results/refine_speed.json]
"""
import argparse
import glob
import json
import os.path as osp

import numpy as np


def summary(p5):
    body = json.load(open(osp.join(p5, "body_error.json")))
    out = {}
    for d in sorted(glob.glob(osp.join(p5, "fit_k*_s*"))):
        tag = osp.basename(d)[4:]
        log = {}
        for line in open(osp.join(d, "bodyfit_log.json")):
            log.update(json.loads(line))
        info = [v for v in log.values() if "fit_seconds" in v]
        pve = [r[tag]["pa_pve_cm"] for r in body if tag in r]
        if not info or not pve:
            continue
        stages = {}
        for v in info:
            for k, s in v["stage_seconds"].items():
                stages[k] = stages.get(k, 0.0) + s / len(info)
        out[tag] = {"n": len(info), "seconds": float(np.mean([v["fit_seconds"] for v in info])),
                    "steps_run": float(np.mean([v["steps_run"] for v in info])),
                    "pa_pve_cm": float(np.mean(pve)), "stage_seconds": stages}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p5", required=True)
    ap.add_argument("--pick", action="store_true")
    ap.add_argument("--max_s", type=float, default=60.0)
    ap.add_argument("--tol", type=float, default=0.2)
    ap.add_argument("--out")
    a = ap.parse_args()
    s = summary(a.p5)
    if a.pick:
        ref = s["k1_s150"]["pa_pve_cm"]
        ok = [t for t, v in s.items() if v["seconds"] <= a.max_s and v["pa_pve_cm"] <= ref + a.tol]
        print(min(ok or s, key=lambda t: s[t]["seconds"] if ok else s[t]["pa_pve_cm"]))
        return
    for t, v in s.items():
        print(f"{t:10s} {v['seconds']:6.1f} s  {v['steps_run']:5.1f} steps  PA-PVE {v['pa_pve_cm']:.2f} cm  "
              + " ".join(f"{k} {x:.1f}" for k, x in sorted(v["stage_seconds"].items())))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(s, f, indent=1)


if __name__ == "__main__":
    main()

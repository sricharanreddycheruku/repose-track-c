"""R28D DEV table and rule (R28D_RULES.md) from the per-item jsons of eval_decoupled.py.

    python scripts/r28d_rule.py --cape <dir> --dd <dir> --out results/bodyfit_r28
"""
import argparse
import glob
import json
import os
import os.path as osp

import numpy as np

CANDS = ("K1", "K2", "K3")
ROWS = ("cur", "A0") + CANDS
LABEL = {"cur": "cur (default)", "A0": "A0 init body, every role", "K1": "K1 hmr_cur", "K2": "K2 F_cur", "K3": "K3 hmr_cloth"}
COLS = ("pa_pve_cm", "chamfer_cm", "p2s_cm", "normal", "pen_gt_area", "pen_gt_vtx", "pen_anat_area", "pen_proxy_area", "layer_mean_cm")
PEN_MARGIN = {"cape": 0.1, "4dd": 0.05}


def load(d):
    return {r["name"]: r["rows"] for r in (json.load(open(f)) for f in sorted(glob.glob(osp.join(d, "*.json"))))}


def mean(items, row, k):
    v = [it[row][k] for it in items.values() if row in it and k in it[row]]
    return float(np.mean(v)) if v else float("nan")


def diff(items, row, k, base="cur"):
    v = [it[row][k] - it[base][k] for it in items.values() if row in it and base in it and k in it[row]]
    return float(np.mean(v)) if v else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cape", required=True)
    ap.add_argument("--dd", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sets = {"cape": load(a.cape), "4dd": load(a.dd)}
    md, summ = ["# R28D decoupled body: DEV rows (cape_dev, 4dd_dev; ours_e1k on the cur reconstruction)", ""], {}
    for s, items in sets.items():
        md += [f"## {s}_dev: {len(items)} items (means over items)", "",
               "| row | " + " | ".join(COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
        for r in ROWS:
            md.append(f"| {LABEL[r]} | " + " | ".join(f"{mean(items, r, k):.3f}" for k in COLS) + " |")
        md.append("")
    md += ["## Rule (R28D_RULES.md), paired differences against cur", "",
           "| cand | set | dChamfer | dP2S | dnormal | dpen GT area | PA-PVE - init | (i) | (ii) | (iii) | (iv) |", "|---" * 11 + "|"]
    passing = []
    for c in CANDS:
        ok = True
        for s, items in sets.items():
            d = {k: diff(items, c, k) for k in ("chamfer_cm", "p2s_cm", "normal", "pen_gt_area")}
            dpve = diff(items, c, "pa_pve_cm", base="A0")       # A0 is the init body: its PA-PVE is init's
            t = [d["chamfer_cm"] <= 0.005,
                 d["p2s_cm"] <= 0.005 and (np.isnan(d["normal"]) or d["normal"] <= 0.0003),
                 d["pen_gt_area"] <= PEN_MARGIN[s], dpve <= 1.0]
            ok &= all(t)
            summ.setdefault(c, {})[s] = {**d, "pa_pve_minus_init": dpve, "tests": t}
            md.append(f"| {c} | {s} | {d['chamfer_cm']:+.3f} | {d['p2s_cm']:+.3f} | {d['normal']:+.4f} | {d['pen_gt_area']:+.2f} | "
                      f"{dpve:+.2f} | " + " | ".join(str(x) for x in t) + " |")
        summ[c]["pass"] = bool(ok)
        if ok:
            passing.append(c)
    pick = None
    if passing:
        key = {c: np.mean([mean(sets[s], c, "pa_pve_cm") for s in sets]) for c in passing}
        best = min(key.values())
        near = [c for c in passing if key[c] <= best + 0.1]
        ch = {c: np.mean([mean(sets[s], c, "chamfer_cm") for s in sets]) for c in near}
        pick = min(near, key=lambda c: (round(ch[c], 6), CANDS.index(c)))
    md += ["", f"Passing: {', '.join(passing) or 'none'}. PICK: {pick or 'none'} (no default flipped; main chat decides)."]
    os.makedirs(a.out, exist_ok=True)
    open(osp.join(a.out, "dev.md"), "w").write("\n".join(md) + "\n")
    json.dump({"summary": summ, "passing": passing, "pick": pick, "items": sets}, open(osp.join(a.out, "dev.json"), "w"), indent=1)
    print("\n".join(md[-3:]))


if __name__ == "__main__":
    main()

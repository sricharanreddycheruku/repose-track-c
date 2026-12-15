"""Cloth-vertex penetration of ours against ECON's avatarizer variants (Round 30 rescoring).

Cloth vertices are those skinned (argmax weight) to neither the head, the neck nor the hands; a vertex
counts as penetrating when it is more than 2 mm inside the target body. No sample is excluded.
Reads results/r30/<set>/*.json (eval_wild.py, eval_cape.py, eval_4ddress.py) and writes
results/tables/cloth_vtx.{md,tex} and results/cloth_vtx.json.

    python scripts/cloth_vtx.py
"""
import argparse
import json
import os.path as osp
import sys

import numpy as np

sys.path.insert(0, osp.dirname(__file__))
from ablation import fmt, load, md, paired, table, tex  # noqa: E402

KEY = "penetration_cloth_vtx"
SETS = [("In the wild, 16 frames", ["wild"]), ("CAPE", ["cape"]),
        ("4D-DRESS, 52 takes", ["4dd", "4dd_ext", "4dd_ext2"]), ("4D-DRESS, 28 further people", ["4ddc"])]
BASE = [("econ_avatar", "ECON avatarizer (released)"), ("econ_avatar_bodyJ", "ECON avatarizer, body joints"),
        ("econ_avatar_bodyJ_clear", "body joints + clear step")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/r30")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--json", default="results/cloth_vtx.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows, stats = [], {}
    for name, sub in SETS:
        units = load([osp.join(a.results, s) for s in sub if osp.isdir(osp.join(a.results, s))])
        if not units:
            continue
        fr = [r[KEY] for u in units.values() for r in u["rows"] if r["method"] == "ours" and KEY in r]
        below = 100 * float(np.mean(np.array(fr) < 1))
        people = len({u["person"] for u in units.values()})
        stats[name] = {"units": len(units), "people": people, "frames": len(fr), "ours_frames_below_1": below,
                       "ours_mean": float(np.mean(list(table(units, "ours", KEY).values()))),
                       "ours_penetration_vtx": float(np.mean(list(table(units, "ours", "penetration_vtx").values())))}
        for m, lab in BASE:
            r = paired(units, "ours", m, KEY, rng)
            if r is None:
                continue
            stats[name][m] = r
            rows.append([name, lab, f"{r['b']:.2f}", f"{r['a']:.3f}", fmt(r, 2), f"{r['p']:.1e}", f"{below:.1f}"])
    head = ["Set", "Method", "Baseline cloth-vertex pen. (%)", "Ours (%)", "Diff [95% CI]", "p", "Ours frames < 1% (%)"]
    open(osp.join(a.out, "cloth_vtx.md"), "w", encoding="utf-8", newline="\n").write(
        md(head, rows) + "\n\nCloth-vertex penetration: share of cloth vertices (not skinned to head, neck or hands) more than "
        "2 mm inside the target body, no exclusions; per-source means, diff = ours - baseline, two-level bootstrap, Wilcoxon.\n")
    open(osp.join(a.out, "cloth_vtx.tex"), "w", encoding="utf-8", newline="\n").write(
        tex(["Set", "Method", "Base", "Ours", "$\\Delta$ [95\\% CI]", "$p$", "$<1\\%$"], rows, "llrrrrr"))
    json.dump(stats, open(a.json, "w", encoding="utf-8", newline="\n"), indent=1)
    print(open(osp.join(a.out, "cloth_vtx.md"), encoding="utf-8").read())
    print(json.dumps({k: {kk: v[kk] for kk in ("units", "people", "frames", "ours_mean", "ours_penetration_vtx")} for k, v in stats.items()}, indent=1))


if __name__ == "__main__":
    main()

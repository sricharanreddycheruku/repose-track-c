"""Penetration measured against the ground-truth body of each target frame (eval_cape.py / eval_4ddress.py --gt_pen).

Per set and method: mean area, cloth-only and vertex penetration (%) into the GT body, and the paired difference
ours - method with a 95% two-level bootstrap interval (people resampled, then units within them; unit = CAPE
sequence or 4D-DRESS take) and a two-sided Wilcoxon p over units. gt_clothed is a reference, not a lower bound: the ground-truth clothed
mesh against its own body.

    python scripts/gt_pen_table.py --results results/r29 --out results/tables
"""
import argparse
import os.path as osp

import numpy as np

from ablation import load, md, paired, table, tex

SETS = [("CAPE", ["cape"]), ("CAPE, 6 new people", ["cape_ext"]), ("4D-DRESS", ["4dd", "4dd_ext", "4dd_ext2"]), ("4D-DRESS, 28 further people", ["4ddc"])]
METHODS = [("ours", "Ours"), ("econ_avatar", "ECON avatarizer (released)"), ("econ_avatar_bodyJ", "ECON avatarizer, body joints"),
           ("econ_avatar_bodyJ_clear", "body joints + clear step"), ("gt_clothed", "Ground-truth clothed mesh (reference)")]
KEYS = ["gt_penetration", "gt_penetration_cloth", "gt_penetration_vtx"]


def mean(units, m, k):
    t = table(units, m, k)
    return f"{np.mean(list(t.values())):.2f}" if t else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/r29")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for name, dirs in SETS:
        units = load([osp.join(a.results, d) for d in dirs])
        if not units:
            continue
        for m, lab in METHODS:
            r = [name, lab, str(len(table(units, m, KEYS[0])))] + [mean(units, m, k) for k in KEYS]
            for k in KEYS[:2]:
                d = None if m == "ours" else paired(units, "ours", m, k, rng)
                r += ["-" if d is None else f"{d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]", "-" if d is None else f"{d['p']:.1e}"]
            rows.append(r)
    head = ["Set", "Method", "Units", "GT pen. (%)", "GT cloth pen. (%)", "GT vtx pen. (%)",
            "Ours - method, area [95% CI]", "p", "Ours - method, cloth [95% CI]", "p"]
    note = ("Penetration into the ground-truth body of each target frame: share of surface area (cloth area for the cloth column, "
            "vertices for the vertex column) more than 2 mm inside it. Units: CAPE sequences, 4D-DRESS takes; "
            "the reference row is the ground-truth clothed mesh against its own body (no cloth column: no skin weights). "
            "Diff = ours - method per unit; CI: people resampled, then units within them (10000 draws); p: two-sided Wilcoxon over units.")
    open(osp.join(a.out, "gt_pen.md"), "w", encoding="utf-8", newline="\n").write(md(head, rows) + "\n\n" + note + "\n")
    open(osp.join(a.out, "gt_pen.tex"), "w", encoding="utf-8", newline="\n").write(
        tex(["Set", "Method", "Units", "Area", "Cloth", "Vtx", "$\\Delta$ area [95\\% CI]", "$p$", "$\\Delta$ cloth [95\\% CI]", "$p$"],
            rows, "llrrrrrrrr"))
    print(open(osp.join(a.out, "gt_pen.md"), encoding="utf-8").read())


if __name__ == "__main__":
    main()

"""CAPE with 6 more people: ours against the body-joint avatarizer (with and without our clear step) on the 6 new
people (results/r29/cape_ext, 46 sequences) and on all 10 (plus results/r29/cape, 75 sequences).

Per row: the paired difference ours - baseline per CAPE sequence (targets averaged within a sequence first),
a 95% two-level bootstrap interval (people resampled, then sequences within them; 10000 draws, generator
seeded with 0 for each row) and a two-sided Wilcoxon p over sequences (scripts/ablation.py: paired()).

    python scripts/cape10_table.py --results results/r29 --out results/tables
"""
import argparse
import os.path as osp

import numpy as np

from ablation import load, md, paired

SETS = [("6 new", ["cape_ext"]), ("All 10", ["cape", "cape_ext"])]
ROWS = [("chamfer", "Chamfer (cm)", "econ_avatar_bodyJ", "body joints", 3),
        ("chamfer", "Chamfer (cm)", "econ_avatar_bodyJ_clear", "body joints + clear step", 3),
        ("penetration_cloth", "Cloth pen. (%)", "econ_avatar_bodyJ", "body joints", 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/r29")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    rows = []
    for name, dirs in SETS:
        units = load([osp.join(a.results, d) for d in dirs])
        for key, lab, base, blab, nd in ROWS:
            d = paired(units, "ours", base, key, np.random.default_rng(0))
            rows.append([name, str(d["n"]), lab, f"{d['a']:.{nd}f}", blab, f"{d['b']:.{nd}f}",
                         f"{d['diff']:+.{nd}f} [{d['lo']:+.{nd}f}, {d['hi']:+.{nd}f}]", f"{d['p']:.1e}"])
    head = ["People", "Sequences", "Metric", "Ours", "Baseline", "Baseline value", "Diff [95% CI]", "p"]
    note = ("Diff = ours - baseline per CAPE sequence (targets averaged within a sequence first); CI: people resampled, "
            "then sequences within them (10000 draws, seed 0 for each row); p: two-sided Wilcoxon over sequences.")
    text = md(head, rows) + "\n\n" + note + "\n"
    open(osp.join(a.out, "cape10_chamfer.md"), "w", encoding="utf-8", newline="\n").write(text)
    print(text)


if __name__ == "__main__":
    main()

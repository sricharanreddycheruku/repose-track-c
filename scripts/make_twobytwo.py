"""2x2 table: {ECON's body-joint avatarizer, ours} x {source penetration kept, removed by our step}.

Uses the round 17 runs (avatarizer, ours, ours without the step) and the round 18 runs of the avatarizer followed by
our step. Means over the units that have all four methods (4D-DRESS take, CAPE sequence), each unit averaged over
its targets first, as in ablation.py.

    python scripts/make_twobytwo.py --results results --out results/tables
"""
import argparse
import json
import os.path as osp

import numpy as np

from ablation import add_method, load, table

CELLS = [("econ_avatar_bodyJ", "econ_avatar_bodyJ_clear"), ("loo_clear", "ours")]
ROWS = ["Avatarizer, body joints", "Ours (other components)"]
METRICS = [("chamfer", "Chamfer (cm)", 3), ("penetration_cloth", "Cloth pen. (\\%)", 2), ("stretch", "Stretch (\\%)", 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    R = lambda *d: [osp.join(a.results, x) for x in d]
    sets = [("4D-DRESS", add_method(load(R("r17_4dd")), R("r18_a_4dd", "r18_a_4dd_ext", "r18_a_4dd_ext2"),
                                    "econ_avatar_bodyJ_clear")),
            ("CAPE", add_method(load(R("r17_cape")), R("r18_a_cape"), "econ_avatar_bodyJ_clear"))]
    methods = [m for pair in CELLS for m in pair]
    out, lines = {}, []
    for name, units in sets:
        tabs = {(m, k): table(units, m, k) for m in methods for k, _, _ in METRICS}
        common = sorted(set.intersection(*(set(t) for t in tabs.values())))
        out[name] = {"units": len(common)}
        for k, _, _ in METRICS:
            out[name][k] = {m: float(np.mean([tabs[(m, k)][n] for n in common])) for m in methods}
        for row, pair in zip(ROWS, CELLS):
            cells = [f"{out[name][k][m]:.{nd}f}" for k, _, nd in METRICS for m in pair]
            lines.append(" & ".join([f"{name} ({len(common)})", row] + cells) + " \\\\")
    head = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
            " & & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{lab}}}" for _, lab, _ in METRICS) + " \\\\",
            " & ".join(["Set", "Re-posing"] + ["kept", "step"] * len(METRICS)) + " \\\\", "\\midrule"]
    open(osp.join(a.out, "twobytwo.tex"), "w", encoding="utf-8", newline="\n").write("\n".join(head + lines + ["\\bottomrule", "\\end{tabular}", ""]))
    json.dump(out, open(osp.join(a.out, "twobytwo.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

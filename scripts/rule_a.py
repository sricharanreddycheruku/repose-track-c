"""Round 18 rule A: ours against the body-joint avatarizer followed by the source-penetration step.

Per take (4D-DRESS), sequence (CAPE) or subject (wild) means; ours minus econ_avatar_bodyJ_clear, two-sided
Wilcoxon over units, 95% bootstrap interval (4D-DRESS and CAPE: people, then takes or sequences; wild: subjects), 10000 draws.
Primary family (Holm over 2): 4D-DRESS and CAPE Chamfer. Report only, nothing is adopted.
"""
import argparse
import json
import os.path as osp

import numpy as np

from ablation import holm, load, paired

CLEAR, BODYJ = "econ_avatar_bodyJ_clear", "econ_avatar_bodyJ"
GEOM = ["chamfer", "p2s", "normal"]
PHYS = ["penetration_cloth", "penetration", "penetration_vtx", "stretch", "volume"]
SETS = [  # name, ours folders, ours method, bodyJ_clear folders, metrics
    ("4ddress", ["r17_4dd"], "ours", ["r18_a_4dd", "r18_a_4dd_ext", "r18_a_4dd_ext2"], GEOM + PHYS),
    ("cape", ["r17_cape"], "ours", ["r18_a_cape"], GEOM + PHYS),
    ("wild16", ["r14_wild"], "ours_e1k", ["r18_a_wildb"], PHYS),
    ("wild40", ["r14_wild40"], "ours_e1k", ["r18_a_wild40b"], PHYS),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/r18_rule_a.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    out = {}
    for name, ours_f, ours, clear_f, metrics in SETS:
        clear_f = [osp.join(a.results, f) for f in clear_f if osp.isdir(osp.join(a.results, f))]
        if not clear_f:
            print(f"{name}: no {CLEAR} rows, skipped")
            continue
        units = load([osp.join(a.results, f) for f in ours_f])
        for n, u in load(clear_f).items():
            # only the new rows; bodyJ of the same run is kept separately as a reproduction check
            rows = [dict(r, method=r["method"] + "_r18") if r["method"] == BODYJ else r for r in u["rows"]]
            units.setdefault(n, {"person": u["person"], "rows": []})["rows"] += rows
        for m in metrics:
            out[f"{name}/{m}"] = paired(units, ours, CLEAR, m, rng)
            out[f"{name}/{m}/clear_minus_bodyJ"] = paired(units, CLEAR, BODYJ + "_r18", m, rng)
    prim = [k for k in ("4ddress/chamfer", "cape/chamfer") if out.get(k)]
    for k, p in zip(prim, holm([out[k]["p"] for k in prim])):
        out[k]["p_holm"] = float(p)
    for k, r in out.items():
        if r:
            print(f"{k:42s} n={r['n']:3d} {r['a']:.3f} {r['b']:.3f} d={r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
                  f" p={r['p']:.1e}" + (f" pHolm={r['p_holm']:.1e}" if "p_holm" in r else ""))
    json.dump(out, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()

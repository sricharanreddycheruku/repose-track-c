"""R26D rule A (body proxy variants) from eval_bodyfit.py outputs.

    python scripts/bodyfit_rule_a.py --test 'raw/body_test_ab_s*.json' --dev 'raw/body_dev_a.json' 'raw/body_dev_b.json' --out results/bodyfit_r26

Rows of one item are merged across files (a fit already read is kept). A variant V is compared with cur on the items both have (paired means):
 (i) Chamfer(V) <= Chamfer(cur) + 0.005 cm on test and dev; (ii) PA-PVE(V) < PA-PVE(cur) on both; (iii) common-reference area penetration
 (pen_gt_area) (V) <= cur + 0.1 points on test. Among passing variants: lowest mean test Chamfer. None passes: default stays cur.
"""
import argparse
import glob
import json
import os

import numpy as np

TAGS = ["init", "old", "cur", "F", "P01", "P1", "P10"]
NAME = {"init": "init (no refinement)", "old": "old (pre-R26 default)", "cur": "cur (default)", "F": "F (shape fixed)",
        "P01": "P0.1", "P1": "P1", "P10": "P10"}
COLS = [("pa_pve_cm", "PA-PVE (cm)"), ("pa_mpjpe_cm", "PA-MPJPE (cm)"), ("drift_beta", "beta drift"), ("drift_pve_cm", "PVE drift (cm)"),
        ("pen_gt_area", "area pen. vs GT body (%)"), ("pen_gt_vtx", "vtx pen. vs GT body (%)"), ("pen_own_area", "area pen. own body (%)"),
        ("src_in_gt_area", "source cloth in GT body (%)"), ("chamfer_cm", "Chamfer (cm)"), ("p2s_cm", "P2S (cm)")]


def merge(patterns):
    items = {}
    for p in patterns:
        for f in sorted(glob.glob(p)):
            for r in json.load(open(f)):
                e = items.setdefault(r["name"], {})
                for k, v in r.items():
                    if k in TAGS and k not in e and isinstance(v, dict):
                        e[k] = v
    return items


def mean(items, tag, col, names=None):
    v = [e[tag][col] for n, e in items.items() if tag in e and col in e[tag] and (names is None or n in names)]
    return float(np.mean(v)) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--dev", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sets = {"cape_test": merge(a.test), "cape_dev": merge(a.dev)}
    res, lines = {"sets": {}, "rule_a": {}}, ["# R26D body proxy variants (rule A, results/bodyfit_r26)", ""]
    for s, items in sets.items():
        tags = [t for t in TAGS if any(t in e for e in items.values())]
        res["sets"][s] = {"items": len(items), "tags": {t: {c: mean(items, t, c) for c, _ in COLS} | {"n": sum(t in e for e in items.values())} for t in tags}}
        lines += [f"## {s}: {len(items)} items (means over the items each fit has; n = items scored)", "",
                  "| fit | n | " + " | ".join(h for _, h in COLS) + " |", "|---|---|" + "---|" * len(COLS)]
        for t in tags:
            r = res["sets"][s]["tags"][t]
            lines.append(f"| {NAME[t]} | {r['n']} | " + " | ".join("-" if r[c] is None else f"{r[c]:.3f}" for c, _ in COLS) + " |")
        lines.append("")
    verdict = {}
    lines += ["## Rule A against cur (paired by item)", "",
              "| variant | n test / dev | dChamfer test | dChamfer dev | dPA-PVE test | dPA-PVE dev | dPen_gt_area test | (i) | (ii) | (iii) | pass |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in ["F", "P01", "P1", "P10"]:
        d, n = {}, {}
        for s, items in sets.items():
            both = {k for k, e in items.items() if "cur" in e and v in e}
            n[s] = len(both)
            for c in ("chamfer_cm", "pa_pve_cm", "pen_gt_area"):
                m1, m0 = mean(items, v, c, both), mean(items, "cur", c, both)
                d[(s, c)] = None if m1 is None else m1 - m0
        g = lambda s, c: d.get((s, c))
        ok = [g("cape_test", "chamfer_cm") is not None and g("cape_dev", "chamfer_cm") is not None]
        if ok[0]:
            i = g("cape_test", "chamfer_cm") <= 0.005 and g("cape_dev", "chamfer_cm") <= 0.005
            ii = g("cape_test", "pa_pve_cm") < 0 and g("cape_dev", "pa_pve_cm") < 0
            iii = g("cape_test", "pen_gt_area") <= 0.1
        else:
            i = ii = iii = False
        verdict[v] = dict(i=bool(i), ii=bool(ii), iii=bool(iii), passes=bool(i and ii and iii), n=n,
                          **{f"{s}:{c}": d[(s, c)] for (s, c) in d})
        f3 = lambda x: "-" if x is None else f"{x:+.3f}"
        lines.append(f"| {NAME[v]} | {n['cape_test']} / {n['cape_dev']} | {f3(g('cape_test','chamfer_cm'))} | {f3(g('cape_dev','chamfer_cm'))} | "
                     f"{f3(g('cape_test','pa_pve_cm'))} | {f3(g('cape_dev','pa_pve_cm'))} | {f3(g('cape_test','pen_gt_area'))} | {i} | {ii} | {iii} | {i and ii and iii} |")
    passing = [v for v, x in verdict.items() if x["passes"]]
    best = min(passing, key=lambda v: sets["cape_test"] and mean({k: e for k, e in sets["cape_test"].items()}, v, "chamfer_cm")) if passing else None
    res["rule_a"] = dict(variants=verdict, passing=passing, chosen=best)
    lines += ["", f"Passing variants: {passing or 'none'}. PROPOSED DEFAULT: {NAME[best] if best else 'none; cur stays the default'}.",
              "Costs are the paired differences above; cape_test was used for the original stage-1 design, so this is a design trade-off measurement, not a held-out claim."]
    json.dump(res, open(os.path.join(a.out, "bodyfit.json"), "w"), indent=1)
    open(os.path.join(a.out, "bodyfit.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

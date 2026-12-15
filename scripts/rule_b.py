"""Round 18 rule B: confirmatory 4D-DRESS set (28 subjects never used before), evaluated once.

Take = mean over its targets, subject = mean over its takes. Primary (single test): Chamfer of ours_e1k minus
econ_avatar_bodyJ, two-sided Wilcoxon over subjects, 95% interval by two-level bootstrap (subjects, then takes within
each drawn subject), 10000 draws; confirmed if p < 0.05 and the interval lies below zero. Everything else is reported
with the same test and no claim. Takes where any method has no row are dropped for all methods and listed.
"""
import argparse
import json
import os.path as osp
from glob import glob

import numpy as np
from scipy.stats import wilcoxon

OURS, BODYJ = "ours_e1k", "econ_avatar_bodyJ"
METHODS = [OURS, "econ_avatar", BODYJ, "econ_avatar_bodyJ_clear"]
TESTS = [(BODYJ, "chamfer"), (BODYJ, "p2s"), (BODYJ, "normal"), (BODYJ, "penetration_cloth"), (BODYJ, "penetration_vtx"),
         ("econ_avatar", "chamfer"), ("econ_avatar", "penetration_cloth"),
         ("econ_avatar_bodyJ_clear", "chamfer"), ("econ_avatar_bodyJ_clear", "p2s"), ("econ_avatar_bodyJ_clear", "penetration_cloth")]
DRAWS = 10000


def take_means(folder, pairs):
    """{take: {"subject", method: {metric: mean over targets}}} for takes with every method on every target."""
    out, dropped = {}, []
    for p in pairs:
        f = osp.join(folder, p["name"] + ".json")
        rows = json.load(open(f))["rows"] if osp.exists(f) else []
        by = {m: [r for r in rows if r["method"] == m and r.get("pose_deg", 1) > 1e-6] for m in METHODS}
        if any(len(by[m]) != len(p["targets"]) for m in METHODS):
            dropped.append(p["name"])
            continue
        out[p["name"]] = {"subject": p["subject"],
                          **{m: {k: float(np.mean([r[k] for r in v])) for k in v[0] if isinstance(v[0][k], (int, float))}
                             for m, v in by.items()}}
    return out, dropped


def subject_test(takes, base, key, rng):
    subs = sorted({t["subject"] for t in takes.values()})
    groups = [np.array([t[OURS][key] - t[base][key] for t in takes.values() if t["subject"] == s]) for s in subs]
    d = np.array([g.mean() for g in groups])
    m = np.empty(DRAWS)
    for i in range(DRAWS):
        drawn = [groups[k] for k in rng.integers(0, len(groups), len(groups))]
        m[i] = np.mean([g[rng.integers(0, len(g), len(g))].mean() for g in drawn])
    lo, hi = np.percentile(m, [2.5, 97.5])
    a = np.mean([np.mean([t[OURS][key] for t in takes.values() if t["subject"] == s]) for s in subs])
    b = np.mean([np.mean([t[base][key] for t in takes.values() if t["subject"] == s]) for s in subs])
    return {"subjects": len(subs), "takes": int(sum(len(g) for g in groups)), "ours": float(a), "base": float(b),
            "diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(wilcoxon(d).pvalue) if np.any(d) else 1.0,
            "ours_lower": int((d < 0).sum()), "per_subject": dict(zip(subs, d.round(4).tolist()))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/r18_b_4ddc")
    ap.add_argument("--pairs", default="results/r18_b_4ddc_pairs.json")
    ap.add_argument("--out", default="results/r18_rule_b.json")
    a = ap.parse_args()
    takes, dropped = take_means(a.runs, json.load(open(a.pairs)))
    rng = np.random.default_rng(0)
    res = {"dropped_takes": dropped}
    for base, key in TESTS:
        r = res[f"{key} ours - {base}"] = subject_test(takes, base, key, rng)
        print(f"{key:18s} vs {base:24s} {r['subjects']} subj {r['takes']} takes  {r['ours']:.3f} {r['base']:.3f} "
              f"d={r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] p={r['p']:.1e} ours lower {r['ours_lower']}/{r['subjects']}")
    prim = res[f"chamfer ours - {BODYJ}"]
    res["confirmed"] = bool(prim["p"] < 0.05 and prim["hi"] < 0)
    print("dropped:", dropped, "\nprimary confirmed:", res["confirmed"])
    json.dump(res, open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)


if __name__ == "__main__":
    main()

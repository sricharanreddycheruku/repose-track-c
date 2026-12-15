"""Per-person breakdown of ours vs econ_avatar_bodyJ on the 4D-DRESS takes (--cape: CAPE sequences).

Targets are averaged within each take first, then takes within a person.
Difference = bodyJ - ours, so a positive value means ours is better.
Per person: 95% bootstrap interval of the mean Chamfer gain over that person's takes and a two-sided
Wilcoxon test over the takes. All: two-level bootstrap (people with replacement, then takes within each
drawn person), so the interval accounts for the gain varying between people.
"""
import argparse
import json
import os.path as osp
from collections import Counter
from glob import glob

import numpy as np
from scipy.stats import wilcoxon

A, B = "ours", "econ_avatar_bodyJ"
METRICS = [("chamfer", "Chamfer"), ("chamfer_joint", "Near-joint"), ("penetration_vtx", "Vtx pen")]
TIE = 0.005   # cm; takes with |gain| below this count as ties
DRAWS = 10000


def boot_ci(g, rng):
    m = g[rng.integers(0, len(g), (DRAWS, len(g)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def cluster_ci(groups, rng):
    """groups: per-person arrays of take gains; mean over all drawn takes."""
    out = np.empty(DRAWS)
    for i in range(DRAWS):
        drawn = [groups[j] for j in rng.integers(0, len(groups), len(groups))]
        out[i] = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in drawn]).mean()
    return np.percentile(out, [2.5, 97.5])


def load(folders):
    return [json.load(open(p)) for f in folders for p in sorted(glob(osp.join(f, "*.json")))]


def check(takes, n_takes=52, n_pairs=208):
    names = [t["name"] for t in takes]
    assert len(names) == len(set(names)) == n_takes, f"takes: {len(names)} / {len(set(names))} unique"
    pairs = 0
    for t in takes:
        for m in (A, B):
            fr = [r["frame"] for r in t["rows"] if r["method"] == m]
            assert len(fr) == len(set(fr)) == 4, f"{t['name']} {m}: {fr}"
        fa = sorted(r["frame"] for r in t["rows"] if r["method"] == A)
        fb = sorted(r["frame"] for r in t["rows"] if r["method"] == B)
        assert fa == fb, f"{t['name']}: target frames differ"
        pairs += len(fa)
    assert pairs == n_pairs, pairs
    return len({t["subject"] for t in takes}), pairs


def per_take(t):
    out = {"subject": t["subject"], "name": t["name"]}
    for m, tag in ((A, "a"), (B, "b")):
        rows = [r for r in t["rows"] if r["method"] == m]
        for k, _ in METRICS:
            out[tag + k] = float(np.mean([r[k] for r in rows]))
    return out


def reproduce(takes):
    for m in (B, A):
        rows = [r for t in takes for r in t["rows"] if r["method"] == m]
        print(m, " ".join(f"{k}={np.mean([r[k] for r in rows]):.2f}" for k in ("chamfer", "chamfer_joint", "penetration_vtx")))


def table(takes, unit="Takes"):
    pt = [per_take(t) for t in takes]
    people = sorted({p["subject"] for p in pt})
    head = ["Person", unit]
    for _, lab in METRICS:
        head += [f"{lab} bodyJ", f"{lab} ours", f"{lab} diff"]
    head += ["Chamfer gain [95% CI]", "p", "Improve/tie/worsen"]
    rng = np.random.default_rng(0)
    groups = [np.array([p["bchamfer"] - p["achamfer"] for p in pt if p["subject"] == s]) for s in people]
    rows = []
    for s in people + ["All"]:
        sel = [p for p in pt if s in ("All", p["subject"])]
        r = [s, str(len(sel))]
        for k, _ in METRICS:
            b, a = np.mean([p["b" + k] for p in sel]), np.mean([p["a" + k] for p in sel])
            r += [f"{b:.2f}", f"{a:.2f}", f"{b - a:+.2f}"]
        g = np.array([p["bchamfer"] - p["achamfer"] for p in sel])
        lo, hi = cluster_ci(groups, rng) if s == "All" else boot_ci(g, rng)
        r += [f"{g.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", f"{wilcoxon(g).pvalue:.1e}"]
        r.append(f"{(g > TIE).sum()}/{(abs(g) <= TIE).sum()}/{(g < -TIE).sum()}")
        rows.append(r)
    loo = []
    allg = np.mean([p["bchamfer"] - p["achamfer"] for p in pt])
    for s in people:
        g = np.mean([p["bchamfer"] - p["achamfer"] for p in pt if p["subject"] != s])
        loo.append((s, g))
    return head, rows, allg, loo


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def tex(head, rows):
    out = ["\\begin{tabular}{" + "l" + "r" * (len(head) - 1) + "}", "\\hline", " & ".join(head) + " \\\\", "\\hline"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    return "\n".join(out + ["\\hline", "\\end{tabular}", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--cape", action="store_true", help="CAPE sequences (results/cape) instead of 4D-DRESS takes")
    ap.add_argument("--dirs", nargs="*")
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--prefix")
    ap.add_argument("--n", type=int, help="expected number of sequences or takes (4 targets each)")
    a = ap.parse_args()
    a.dirs = a.dirs or (["cape"] if a.cape else ["4ddress", "4ddress_ext", "4ddress_ext2"])
    a.prefix = a.prefix or ("cape_by_person" if a.cape else "4ddress_by_person")
    takes = load([osp.join(a.results, d) for d in a.dirs])
    people, pairs = check(takes, *((a.n, 4 * a.n) if a.n else (29, 116) if a.cape else (52, 208)))
    print(f"{len(takes)} unique takes, {pairs} pairs, {people} people, no missing or duplicate rows")
    reproduce(takes)
    head, rows, allg, loo = table(takes, "Sequences" if a.cape else "Takes")
    unit = "sequence" if a.cape else "take"
    note = (f"Chamfer and near-joint in cm, vertex penetration in %; targets averaged within each {unit}, then {unit}s within a person. "
            "diff = bodyJ - ours (positive: ours better). Tie: |Chamfer diff| < 0.005 cm. "
            f"CI: bootstrap over the person's {unit}s; All: people resampled, then {unit}s within them (10000 draws). "
            f"p: two-sided Wilcoxon over {unit}s.")
    loo_txt = "; ".join(f"without {s}: {g:+.3f}" for s, g in loo)
    text = md(head, rows) + f"\n\n{note}\n\nMean Chamfer gain over all {unit}s {allg:+.3f} cm; leave-one-person-out gain: {loo_txt} cm.\n"
    open(osp.join(a.out, a.prefix + ".md"), "w", encoding="utf-8", newline="\n").write(text)
    keep = [0, 1, 2, 3, 11, 12, 13]           # compact version for the report
    short = [[r[i].replace("[", "{[}").replace("]", "{]}") for i in keep] for r in rows]
    names = ["Person", head[1], "Chamfer bodyJ", "Chamfer ours", "Gain [95\\% CI]", "$p$", "Better/tie/worse"]
    open(osp.join(a.out, a.prefix + ".tex"), "w", encoding="utf-8", newline="\n").write(tex(names, short))
    print(text)


if __name__ == "__main__":
    main()

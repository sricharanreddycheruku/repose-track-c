"""Leave-one-out ablation, additive chain and cloth penetration against ECON's avatarizer (round 17).

Every metric is averaged over the target frames of a unit first (4D-DRESS take, CAPE sequence, in-the-wild
subject), and differences are paired per unit. Intervals are 95% two-level bootstraps (people with
replacement, then units within each drawn person; 10000 draws); p is a two-sided Wilcoxon test over units.
Holm is applied over the ten leave-one-out rows of the primary metric (4D-DRESS Chamfer) only.

    python scripts/ablation.py --results results --out results/tables
"""
import argparse
import json
import os.path as osp
from glob import glob

import numpy as np
from scipy.stats import wilcoxon

DRAWS = 10000
LOO = [("loo_knn", "kNN weights (no gating, inpainting, contact cut)"),
       ("loo_contact", "no contact handling"),
       ("loo_anchor", "no body-anchored transport"),
       ("loo_refine", "no penetration refinement"),
       ("loo_clear", "source penetration kept"),
       ("loo_cloth", "no cloth stage"),
       ("loo_mid", "cloth stage without midpoint contacts (15 it.)"),
       ("loo_i20", "20 refinement iterations (not 40)"),
       ("loo_hands", "reconstructed hands (no fitted hands)"),
       ("loo_smooth", "no input smoothing")]
CHAIN = [("econ_avatar_bodyJ", "ECON avatarizer, body joints"),
         ("lbs_knn", "kNN weights + LBS"),
         ("lbs_inpaint", "+ gating and inpainting"),
         ("anchor", "+ body-anchored transport"),
         ("anchor_ref", "+ penetration refinement"),
         ("full", "+ contact handling"),
         ("full_clear_head", "+ source penetration removed (head kept)"),
         ("ours_i20", "+ cloth stage (15 it.)"),
         ("ours", "+ midpoint contacts, 30 cloth it., 40 it., hands, smoothing (ours)")]
BASE = [("econ_avatar", "ECON avatarizer (released)"), ("econ_avatar_bodyJ", "ECON avatarizer, body joints"),
        ("econ_avatar_bodyJ_clear", "body joints + clear step")]


def load(folders):
    units = {}
    for f in folders:
        for p in sorted(glob(osp.join(f, "*.json"))):
            j = json.load(open(p))
            if "rows" not in j:
                continue
            name = j.get("name", osp.basename(p)[:-5])
            u = units.setdefault(name, {"person": j.get("subject", name), "rows": []})
            u["rows"] += j["rows"]
    return units


def add_method(units, folders, method):
    """Add only the rows of one method from other runs (Round 18 econ_avatar_bodyJ_clear)."""
    for n, u in load([f for f in folders if osp.isdir(f)]).items():
        units.setdefault(n, {"person": u["person"], "rows": []})["rows"] += [r for r in u["rows"] if r["method"] == method]
    return units


def table(units, method, key):
    """unit -> mean of key over the method's frames (units without the method or key are left out)."""
    out = {}
    for n, u in units.items():
        v = [r[key] for r in u["rows"] if r["method"] == method and key in r]
        if v:
            out[n] = float(np.mean(v))
    return out


def two_level(diff, person, rng):
    people = sorted(set(person))
    groups = [np.array([d for d, p in zip(diff, person) if p == q]) for q in people]
    if len(groups) < 2:
        return np.percentile(diff[rng.integers(0, len(diff), (DRAWS, len(diff)))].mean(1), [2.5, 97.5])
    m = np.empty(DRAWS)
    for i in range(DRAWS):
        drawn = [groups[k] for k in rng.integers(0, len(groups), len(groups))]
        m[i] = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in drawn]).mean()
    return np.percentile(m, [2.5, 97.5])


def paired(units, a, b, key, rng):
    """a - b over units having both; returns dict or None."""
    ta, tb = table(units, a, key), table(units, b, key)
    names = sorted(set(ta) & set(tb))
    if len(names) < 5:
        return None
    d = np.array([ta[n] - tb[n] for n in names])
    lo, hi = two_level(d, [units[n]["person"] for n in names], rng)
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return {"n": len(names), "a": float(np.mean([ta[n] for n in names])), "b": float(np.mean([tb[n] for n in names])),
            "diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(p), "worse": float(np.mean(d > 0))}


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj


def fmt(r, nd=3):
    return "-" if r is None else f"{r['diff']:+.{nd}f} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]"


def md(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])


def tex(head, rows, cols):
    esc = lambda s: s.replace("%", "\\%").replace("_", "\\_").replace("[", "{[}").replace("]", "{]}")
    out = ["\\begin{tabular}{" + cols + "}", "\\hline", " & ".join(head) + " \\\\", "\\hline"]
    return "\n".join(out + [" & ".join(esc(c) for c in r) + " \\\\" for r in rows] + ["\\hline", "\\end{tabular}", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    R = lambda *d: [osp.join(a.results, x) for x in d]
    rng = np.random.default_rng(0)
    dd, cape, wild4 = load(R("r17_4dd")), load(R("r17_cape")), load(R("r17_wild4"))
    stats = {"units": {"4dd": len(dd), "cape": len(cape), "wild4": len(wild4)}}

    # leave-one-out: each row against ours (positive = removing the component hurts)
    gain = paired(dd, "econ_avatar_bodyJ", "ours", "chamfer", rng)
    rows, raw = [], []
    for m, lab in LOO:
        r = {"dd": paired(dd, m, "ours", "chamfer", rng), "ddj": paired(dd, m, "ours", "chamfer_joint", rng),
             "ddc": paired(dd, m, "ours", "penetration_cloth", rng), "cape": paired(cape, m, "ours", "chamfer", rng),
             "wc": paired(wild4, m, "ours", "penetration_cloth", rng)}
        raw.append((m, lab, r))
    adj = holm(np.array([r["dd"]["p"] for _, _, r in raw]))
    for (m, lab, r), pa in zip(raw, adj):
        share = 100 * r["dd"]["diff"] / gain["diff"]
        rows.append([lab, f"{r['dd']['a']:.3f}", fmt(r["dd"]), f"{pa:.1e}", f"{share:+.0f}%", fmt(r["ddj"]),
                     fmt(r["ddc"], 2), fmt(r["cape"]), fmt(r["wc"], 2)])
        stats[m] = {**r, "p_holm": float(pa), "share_of_gain_pct": share}
    stats["gain_vs_bodyJ"] = gain
    head = ["Removed", "4DD Chamfer", "Diff [95% CI]", "p (Holm)", "Share of gain", "Near-joint diff",
            "4DD cloth pen. diff", "CAPE Chamfer diff", "Wild cloth pen. diff"]
    top = [["Ours (nothing removed)", f"{gain['b']:.3f}", "-", "-", "-", "-", "-", "-", "-"]]
    note = (f"Each row removes one component from ours; diff = row - ours over units (cm or points; positive: removing it hurts). "
            f"4D-DRESS {len(dd)} takes x 4 targets, CAPE {len(cape)} sequences x 4, wild {len(wild4)} subjects x 4 frames. "
            f"95% CI: people resampled, then units within them. Share of gain: diff / (body-joint avatarizer - ours) on "
            f"4D-DRESS Chamfer ({gain['diff']:+.3f} cm). Holm over the ten 4D-DRESS Chamfer rows.")
    open(osp.join(a.out, "ablation_loo.md"), "w", encoding="utf-8", newline="\n").write(md(head, top + rows) + "\n\n" + note + "\n")
    # two tables so each fits the page width: 4D-DRESS Chamfer, then penetration and the other sets
    open(osp.join(a.out, "ablation_loo.tex"), "w", encoding="utf-8", newline="\n").write(
        tex(["Removed", "4DD Chamfer", "$\\Delta$ [95\\% CI]", "$p_{\\mathrm{Holm}}$", "Share", "$\\Delta$ near-joint"],
            [r[:6] for r in top + rows], "lrrrrr"))
    open(osp.join(a.out, "ablation_loo_pen.tex"), "w", encoding="utf-8", newline="\n").write(
        tex(["Removed", "$\\Delta$ 4DD cloth pen.", "$\\Delta$ CAPE Chamfer", "$\\Delta$ wild cloth pen."],
            [r[:1] + r[6:] for r in rows], "lrrr"))

    # additive chain on 4D-DRESS
    rows = []
    for m, lab in CHAIN:
        ch, cj, pc = (table(dd, m, k) for k in ("chamfer", "chamfer_joint", "penetration_cloth"))
        prev = rows and CHAIN[len(rows) - 1][0]
        step = paired(dd, m, prev, "chamfer", rng) if prev else None
        rows.append([lab, f"{np.mean(list(ch.values())):.3f}", fmt(step), f"{np.mean(list(cj.values())):.3f}",
                     f"{np.mean(list(pc.values())):.2f}" if pc else "-"])
        stats.setdefault("chain", {})[m] = step
    head = ["Method", "Chamfer", "Step diff [95% CI]", "Near-joint", "Cloth pen. (%)"]
    open(osp.join(a.out, "ablation_chain.md"), "w", encoding="utf-8", newline="\n").write(
        md(head, rows) + f"\n\n4D-DRESS, {len(dd)} takes; step diff = row - previous row (cm).\n")
    open(osp.join(a.out, "ablation_chain.tex"), "w", encoding="utf-8", newline="\n").write(tex(["Method", "Chamfer", "Step $\\Delta$ [95\\% CI]", "Near-joint", "Cloth pen."], rows, "lrrrr"))

    # cloth penetration against ECON's avatarizer
    clear = lambda units, *d: add_method(units, R(*d), "econ_avatar_bodyJ_clear")
    sets = [("In the wild, 16 frames", clear(load(R("r17_wildb", "r14_wild")), "r18_a_wildb"), "ours_e1k"),
            ("In the wild, 40 frames", clear(load(R("r17_wild40b", "r14_wild40")), "r18_a_wild40b"), "ours_e1k"),
            ("CAPE", clear(load(R("r17_cape")), "r18_a_cape"), "ours"),
            ("4D-DRESS", clear(load(R("r17_4dd")), "r18_a_4dd", "r18_a_4dd_ext", "r18_a_4dd_ext2"), "ours")]
    rows = []
    for name, units, ours in sets:
        po = table(units, ours, "penetration_cloth")
        fr = [r["penetration_cloth"] for u in units.values() for r in u["rows"] if r["method"] == ours and "penetration_cloth" in r]
        for m, lab in BASE:
            r = paired(units, ours, m, "penetration_cloth", rng)
            if r is None:
                continue
            rows.append([name, lab, f"{r['b']:.2f}", f"{r['a']:.2f}", fmt(r, 2), f"{r['p']:.1e}", f"{100 * np.mean(np.array(fr) < 1):.1f}"])
            stats.setdefault("cloth_pen", {})[f"{name}|{m}"] = r
        stats.setdefault("cloth_pen_ours_units", {})[name] = len(po)
    head = ["Set", "Method", "Baseline cloth pen. (%)", "Ours (%)", "Diff [95% CI]", "p", "Ours frames < 1% (%)"]
    open(osp.join(a.out, "cloth_pen_vs_econ.md"), "w", encoding="utf-8", newline="\n").write(
        md(head, rows) + "\n\nCloth penetration: share of cloth area more than 2 mm inside the target body; diff = ours - baseline.\n")
    open(osp.join(a.out, "cloth_pen_vs_econ.tex"), "w", encoding="utf-8", newline="\n").write(
        tex(["Set", "Method", "Base", "Ours", "$\\Delta$ [95\\% CI]", "$p$", "$<1\\%$"], rows, "llrrrrr"))
    json.dump(stats, open(osp.join(a.out, "ablation.json"), "w", encoding="utf-8", newline="\n"), indent=1)
    for f in ("ablation_loo.md", "ablation_chain.md", "cloth_pen_vs_econ.md"):
        print(open(osp.join(a.out, f), encoding="utf-8").read())


if __name__ == "__main__":
    main()

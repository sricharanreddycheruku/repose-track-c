"""Summary of contact_bench.py by person, and the 2x2 interaction of contact-aware weights and topology repair.

    python scripts/interaction22.py --bench <dir with dev/ and held/> --split held --out results/contact \
        [--fig results/contact/contact_rates.pdf]

table: per method, pooled rates (false bridges removed, intact connections damaged, wrong-side attachment) and
person means of the per-take frame means of the continuous metrics; differences to ``--ref`` with a two-level
bootstrap (people, then their takes; 95% interval).
interaction: on takes with at least ``--rich`` labelled candidates, E00 = ours_r26a_none, E10 = veto (contact-aware
weights only), E01 = cut (topology repair only), E11 = full; per person I = E11 - E10 - E01 + E00, mean and interval.
"""
import argparse
import glob
import json
import os
import os.path as osp
from collections import defaultdict

import numpy as np

CONT = ["chamfer", "p2s", "penetration", "stretch", "volume", "local_stretch", "local_stretch_x2", "local_p2s",
        "pen_area", "pen_caps", "cap_area", "pen_near"]
RATES = {"false_removed": ("false_removed", "false"), "intact_damaged": ("intact_removed", "intact"),
         "wrong_side": ("wrong_side", "side_verts")}
CELLS = {"E00": "ours_r26a_none", "E10": "ours_r26a_veto", "E01": "ours_r26a_cut", "E11": "ours_r26a_full"}


def load(bench, split):
    takes = [json.load(open(f)) for f in sorted(glob.glob(osp.join(bench, split, "*.json")))]
    people = defaultdict(list)
    for t in takes:
        people[t["subject"]].append(t)
    return people


_CACHE = {}


def take_values(t, method):
    """Counts and frame-mean metrics of one take for one method."""
    key = (t["name"], method)
    if key not in _CACHE:
        _CACHE[key] = _take_values(t, method)
    return _CACHE[key]


def _take_values(t, method):
    m = t["methods"][method]
    out = {"false_removed": m["false_removed"], "false": t["false"], "intact_removed": m["intact_removed"],
           "intact": t["intact"], "wrong_side": m["wrong_side"], "side_verts": m["side_verts"]}
    rows = [r for r in t["rows"] if r["method"] == method]
    for k in CONT:
        v = [r[k] for r in rows if k in r]
        out[k] = float(np.mean(v)) if v else np.nan
    return out


def stat(people, method, key):
    """Pooled rate (counts summed over all takes) or mean over people of per-person take means."""
    if key in RATES:
        num, den = RATES[key]
        n = sum(take_values(t, method)[num] for ts in people for t in ts)
        d = sum(take_values(t, method)[den] for ts in people for t in ts)
        return n / d if d else np.nan
    return float(np.nanmean([np.nanmean([take_values(t, method)[key] for t in ts]) for ts in people]))


def boot(people, f, n=2000, seed=0):
    """Two-level bootstrap of f(list of per-person take lists): people with replacement, then takes within each."""
    rng = np.random.default_rng(seed)
    P = list(people.values())
    out = []
    for _ in range(n):
        sample = []
        for i in rng.integers(len(P), size=len(P)):
            ts = P[i]
            sample.append([ts[j] for j in rng.integers(len(ts), size=len(ts))])
        out.append(f(sample))
    return np.nanpercentile(out, [2.5, 97.5]).tolist()


def table(people, methods, ref):
    P = list(people.values())
    res = {}
    for m in methods:
        res[m] = {}
        for key in list(RATES) + CONT:
            v = stat(P, m, key)
            row = {"value": v}
            if m != ref:
                row["diff"] = v - stat(P, ref, key)
                row["ci"] = boot(people, lambda s: stat(s, m, key) - stat(s, ref, key))
            res[m][key] = row
    return res


def person_rate(ts, method, key):
    num, den = RATES[key]
    d = sum(take_values(t, method)[den] for t in ts)
    return sum(take_values(t, method)[num] for t in ts) / d if d else np.nan


def interaction(people, rich):
    sub = {p: [t for t in ts if t["false"] + t["intact"] >= rich] for p, ts in people.items()}
    sub = {p: ts for p, ts in sub.items() if ts}
    keys = ["local_stretch", "local_stretch_x2", "wrong_side", "pen_area", "pen_near", "p2s", "local_p2s", "chamfer"]

    def cell(ts, method, key):
        if key == "wrong_side":
            return person_rate(ts, method, key)
        return float(np.nanmean([take_values(t, method)[key] for t in ts]))

    def effects(sample, key):
        e = {c: np.array([cell(ts, m, key) for ts in sample]) for c, m in CELLS.items()}
        return {"I": np.nanmean(e["E11"] - e["E10"] - e["E01"] + e["E00"]),
                "veto": np.nanmean(e["E10"] - e["E00"]), "cut": np.nanmean(e["E01"] - e["E00"]),
                **{c: np.nanmean(v) for c, v in e.items()}}

    out = {"people": len(sub), "takes": sum(len(ts) for ts in sub.values()), "min_labelled": rich}
    for key in keys:
        r = effects(list(sub.values()), key)
        r["I_ci"] = boot(sub, lambda s: effects(s, key)["I"])
        r["veto_ci"] = boot(sub, lambda s: effects(s, key)["veto"])
        r["cut_ci"] = boot(sub, lambda s: effects(s, key)["cut"])
        out[key] = {k: float(v) if np.isscalar(v) else v for k, v in r.items()}
    return out


FIG_METHODS = [("ours_r26a_none", "no contact handling"), ("ours_r26a_abd", "Abdrashitov et al. 2023"),
               ("ours_r26a_parts", "part cutting (Mueller et al.)"), ("ours", "ours, r19 rule"),
               ("ours_r26a_full", "ours, r26 rule")]


def figure(people, path):
    """Dot-and-interval plot of the two rates per method (95% two-level bootstrap intervals of the rates)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": "#9c9c9c"})
    P = list(people.values())
    series = [("false_removed", "false bridges removed", "#257de0", "o", +0.14),
              ("intact_damaged", "intact connections damaged", "#f47230", "s", -0.14)]
    rows = [(m, lab) for m, lab in FIG_METHODS if all(m in t["methods"] for ts in P for t in ts)]
    fig, ax = plt.subplots(figsize=(3.6, 0.42 * len(rows) + 0.7))
    for key, lab, col, mk, dy in series:
        for y, (m, _) in enumerate(rows):
            v = stat(P, m, key)
            lo, hi = boot(people, lambda s: stat(s, m, key))
            ax.plot([lo, hi], [y + dy] * 2, color=col, lw=2, solid_capstyle="round")
            ax.plot(v, y + dy, mk, ms=5, color=col, mec="white", mew=1, label=lab if y == 0 else None)
            ax.text(hi + 0.035, y + dy, f"{v:.2f}", va="center", fontsize=7, color="#3c3c3c")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows])
    ax.set_xlim(0, 1.12)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("share of labelled faces removed")
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.legend(loc="upper center", ncol=2, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.28 / fig.get_figheight()))
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", default="ours")
    ap.add_argument("--rich", type=int, default=10)
    ap.add_argument("--fig", help="also write the rate figure (pdf) to this path")
    a = ap.parse_args()
    people = load(a.bench, a.split)
    methods = sorted({m for ts in people.values() for t in ts for m in t["methods"]})
    labels = {"takes": sum(len(ts) for ts in people.values()), "people": len(people),
              "false": sum(t["false"] for ts in people.values() for t in ts),
              "intact": sum(t["intact"] for ts in people.values() for t in ts),
              "candidates": sum(t["candidates"] for ts in people.values() for t in ts)}
    pairs = defaultdict(lambda: [0, 0])
    for ts in people.values():
        for t in ts:
            for k, (f, i) in t["pairs"].items():
                pairs[k][0] += f
                pairs[k][1] += i
    labels["pairs"] = dict(pairs)
    res = {"labels": labels, "table": table(people, methods, a.ref), "interaction": interaction(people, a.rich)}
    tn = {m: res["table"][m]["false_removed"]["value"] - res["table"][m]["intact_damaged"]["value"]
          for m in ("ours_r26a_full_t2", "ours_r26a_full", "ours_r26a_full_t4") if m in res["table"]}
    res["J_tau_near"] = tn
    os.makedirs(a.out, exist_ok=True)
    with open(osp.join(a.out, f"contact_{a.split}.json"), "w") as f:
        json.dump(res, f, indent=1)
    if a.fig:
        figure(people, a.fig)
    print(json.dumps(labels))
    print("J", {k: round(v, 3) for k, v in tn.items()})
    for m, r in res["table"].items():
        print(f"{m:22s}", " ".join(f"{k}={r[k]['value']:.3f}" + (f"[{r[k]['ci'][0]:+.3f},{r[k]['ci'][1]:+.3f}]" if "ci" in r[k] else "")
                                   for k in ("false_removed", "intact_damaged", "wrong_side", "chamfer", "p2s",
                                             "local_stretch", "local_p2s", "pen_area", "pen_caps")))
    it = res["interaction"]
    print("interaction", it["people"], "people", it["takes"], "takes")
    for k in ("local_stretch", "wrong_side", "pen_area", "p2s", "local_p2s"):
        r = it[k]
        print(f"  {k:14s} I={r['I']:+.4f} {np.round(r['I_ci'], 4)} veto={r['veto']:+.4f} cut={r['cut']:+.4f}")


if __name__ == "__main__":
    main()

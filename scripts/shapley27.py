"""Exact Shapley attribution of the pipeline gain to four components: contact, transport, certify, cloth.

    python scripts/shapley27.py --runs <dir with item jsons> [more dirs] --cells cells.json --out results/attribution \
        [--metrics chamfer penetration_cloth p2s] [--draws 2000]

cells.json maps the 16 on/off patterns to preset names. A pattern is a string of four digits in the order
contact, transport, certify, cloth (1 = our component, 0 = the baseline choice for it), e.g. {"0000": "econ_avatar_bodyJ", ..., "1111": "ours_..."}.
Item jsons have "subject" and "rows" (each row: "method", the metrics). Items and frames are matched across the 16 cells: an item is
used only if all 16 cells have rows for it. Values are frame means per item, then item means per person.

For a metric (lower is better) the game is g(S) = v(empty) - v(S). The Shapley value of component i is
phi_i = sum over S without i of |S|! (n - |S| - 1)! / n! * (g(S + i) - g(S)); the shares phi_i / g(all) add to 100% by efficiency.
Intervals: bootstrap over persons (the same persons for all cells). Shares are not defined when g(all) is too small to divide by;
the effects (phi in metric units) are reported either way.
"""
import argparse
import glob
import itertools
import json
import os
from math import factorial

import numpy as np

COMPONENTS = ["contact", "transport", "certify", "cloth"]
N = len(COMPONENTS)
MIN_GAIN = 1e-9


def patterns():
    return ["".join(p) for p in itertools.product("01", repeat=N)]


def shapley(v):
    """v: dict pattern -> value (lower is better). Returns phi (metric units, positive = improvement), shares (%) or None."""
    g = {p: v["0" * N] - x for p, x in v.items()}
    phi = np.zeros(N)
    for i in range(N):
        for p in patterns():
            if p[i] == "1":
                continue
            s = p.count("1")
            w = factorial(s) * factorial(N - s - 1) / factorial(N)
            phi[i] += w * (g[p[:i] + "1" + p[i + 1:]] - g[p])
    total = g["1" * N]
    shares = 100 * phi / total if abs(total) > MIN_GAIN else None
    return phi, shares, total


def load_items(dirs):
    """name -> {"subject", "rows": {method: [row, ...]}} merged over all dirs."""
    items = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "*.json"))):
            t = json.load(open(f))
            if not isinstance(t, dict) or "rows" not in t:
                continue
            e = items.setdefault(t["name"], {"subject": t.get("subject", t["name"]), "rows": {}})
            for r in t["rows"]:
                e["rows"].setdefault(r["method"], []).append(r)
    return items


def person_values(items, cells, metric):
    """People with all 16 cells and the metric on every cell: (names, array [person, pattern index])."""
    pats = patterns()
    per = {}
    for it in items.values():
        vals = []
        for p in pats:
            rs = [r[metric] for r in it["rows"].get(cells[p], []) if metric in r]
            if not rs:
                break
            vals.append(float(np.mean(rs)))
        else:
            per.setdefault(it["subject"], []).append(vals)
    names = sorted(per)
    return names, np.array([np.mean(per[n], axis=0) for n in names]), {n: len(per[n]) for n in names}


def analyse(items, cells, metric, draws, seed=0):
    names, X, counts = person_values(items, cells, metric)
    if len(names) == 0:
        return {"metric": metric, "people": 0, "items": 0}
    pats = patterns()

    def run(M):
        return shapley(dict(zip(pats, M.mean(0))))

    phi, shares, total = run(X)
    rng = np.random.default_rng(seed)
    boots = [run(X[rng.integers(len(X), size=len(X))]) for _ in range(draws)]
    out = {"metric": metric, "people": len(names), "items": int(sum(counts.values())), "total_gain": float(total),
           "empty": float(X[:, 0].mean()), "full": float(X[:, -1].mean()), "effects": {}, "shares": {}}
    for i, c in enumerate(COMPONENTS):
        out["effects"][c] = {"phi": float(phi[i]), "ci": np.percentile([b[0][i] for b in boots], [2.5, 97.5]).tolist()}
        if shares is not None:
            s = [b[1][i] for b in boots if b[1] is not None]
            out["shares"][c] = {"pct": float(shares[i]), "ci": np.percentile(s, [2.5, 97.5]).tolist() if s else None}
    out["share_sum"] = float(shares.sum()) if shares is not None else None
    if shares is not None and abs(out["share_sum"] - 100) > 0.1:
        raise ValueError("shares add to %.3f" % out["share_sum"])
    return out


def md(res):
    lines = []
    for r in res:
        lines.append("## %s (%d people, %d items)" % (r["metric"], r["people"], r["items"]))
        if not r["people"]:
            lines.append("no person has all 16 cells\n")
            continue
        lines.append("v(0000) = %.4f, v(1111) = %.4f, gain = %.4f\n" % (r["empty"], r["full"], r["total_gain"]))
        lines.append("| component | effect phi | 95% CI | share (%) | 95% CI |")
        lines.append("|---|---|---|---|---|")
        for c in COMPONENTS:
            e, s = r["effects"][c], r["shares"].get(c)
            lines.append("| %s | %+.4f | [%+.4f, %+.4f] | %s | %s |" % (
                c, e["phi"], e["ci"][0], e["ci"][1],
                "%.1f" % s["pct"] if s else "n/a", "[%.1f, %.1f]" % tuple(s["ci"]) if s and s["ci"] else "n/a"))
        lines.append("\nshares add to %s\n" % ("%.2f%%" % r["share_sum"] if r["share_sum"] is not None else "n/a (gain ~ 0)"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--cells", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", nargs="+", default=["chamfer", "penetration_cloth", "p2s"])
    ap.add_argument("--draws", type=int, default=2000)
    a = ap.parse_args()
    cells = json.load(open(a.cells))
    missing = [p for p in patterns() if p not in cells]
    if missing:
        raise SystemExit("cells.json lacks patterns: %s" % " ".join(missing))
    items = load_items(a.runs)
    res = [analyse(items, cells, m, a.draws) for m in a.metrics]
    os.makedirs(a.out, exist_ok=True)
    json.dump({"cells": cells, "results": res}, open(os.path.join(a.out, "shapley.json"), "w"), indent=1)
    open(os.path.join(a.out, "shapley.md"), "w").write("# Shapley attribution over contact, transport, certify, cloth\n\n" + md(res) + "\n")
    print(md(res))


if __name__ == "__main__":
    main()

"""Matched contact 2x2 on a contact-rich subset: contact-aware weights (rows) x topology repair (columns).

    python scripts/factorial27.py --bench <dir with dev/ and held/ from contact_bench.py> --split dev --out results/attribution \
        [--rich 10] [--cells E00=ours_r26a_none E10=ours_r26a_veto E01=ours_r26a_cut E11=ours_r26a_full]

E00 = neither, E10 = contact-aware weights only, E01 = topology repair only, E11 = both. All four cells come from one
contact_bench run, so they share the same subdivided, cleared shells. Only takes with at least --rich labelled
candidates (false + intact) are used. Per person the interaction is I = E11 - E10 - E01 + E00 on local stretch,
wrong-side attachment (rate), area penetration and target error (chamfer, p2s); the mean over people comes with a person
bootstrap interval (interaction22.boot). I whose interval holds 0 means the two effects add up; a claim of synergy needs I < 0 (lower is better).
"""
import argparse
import json
import os

import interaction22 as ia

KEYS = ["local_stretch", "wrong_side", "pen_area", "chamfer", "p2s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rich", type=int, default=10)
    ap.add_argument("--cells", nargs="*", default=[])
    a = ap.parse_args()
    for c in a.cells:
        k, v = c.split("=")
        ia.CELLS[k] = v
    people = ia.load(a.bench, a.split)
    it = ia.interaction(people, a.rich)
    it["cells"] = dict(ia.CELLS)
    os.makedirs(a.out, exist_ok=True)
    json.dump(it, open(os.path.join(a.out, "factorial_%s.json" % a.split), "w"), indent=1)
    lines = ["# Contact 2x2 on %s (%d people, %d takes with >= %d labelled candidates)\n" % (a.split, it["people"], it["takes"], a.rich),
             "cells: " + ", ".join("%s = %s" % kv for kv in ia.CELLS.items()) + "\n",
             "| metric | E00 | E10 | E01 | E11 | weights effect | repair effect | interaction I | 95% CI |", "|---|---|---|---|---|---|---|---|---|"]
    for k in KEYS:
        r = it[k]
        lines.append("| %s | %.4f | %.4f | %.4f | %.4f | %+.4f [%+.4f, %+.4f] | %+.4f [%+.4f, %+.4f] | %+.4f | [%+.4f, %+.4f] |" % (
            k, r["E00"], r["E10"], r["E01"], r["E11"], r["veto"], *r["veto_ci"], r["cut"], *r["cut_ci"], r["I"], *r["I_ci"]))
    open(os.path.join(a.out, "factorial_%s.md" % a.split), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

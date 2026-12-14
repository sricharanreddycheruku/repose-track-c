"""Round 13 rule (docs/rounds.md, "Round 13", fixed before any r13 test-set run) applied to stats.json.
Usage, from the repository root: python scripts/r13_rule.py results/r13_stats/stats.json results
(the output equals results/r13_stats/rule_output.txt)
Margins (non-inferiority; set from the measured same-settings Stage-1 rerun noise, see docs/rounds.md): a guard fails only if the
one-sided paired bound (upper end of the 95% bootstrap CI of candidate - ours over sources) exceeds the margin."""
import json, sys
from glob import glob

ex = json.load(open(sys.argv[1]))["extra"]
C = ["ours_c1", "ours_e1", "ours_e2", "ours_tri"]
MARGIN = {"chamfer": 0.015, "p2s": 0.015, "normal": 0.001}   # cm, cm, unitless (candidate - ours, upper bound)
FACE = -0.01                                                  # candidate - ours, lower bound


def get(s, m, met):
    return next((t for t in ex if t["set"] == s and t["method"] == m and t["metric"] == met), None)


def holm_adj(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def sig(t, a):
    return a < 0.05 and (t["ci"][0] > 0 or t["ci"][1] < 0)


C = [m for m in C if any(t["method"] == m for t in ex)]   # candidates actually run
r1 = [(m, s, get(s, m, "penetration")) for m in C for s in ("r13_wild", "r13_wild40")]
FAMILY = 5   # planned Holm family: 5 candidates (c1, e1, e2, tri, depth) x 2 wild sets; candidates not run count as p = 1
a1 = holm_adj([t["p_src"] if t else 1.0 for *_, t in r1] + [1.0] * (2 * (FAMILY - len(C))))
res = {}
for m in C:
    fails = []
    for (mm, s, t), a in zip(r1, a1):
        if mm != m:
            continue
        if t is None:
            fails.append(f"R1 {s} M1 not run")
        elif not (sig(t, a) and t["diff"] < 0):
            fails.append(f"R1 {s} M1 diff {t['diff']:+.3f} adj {a:.1e}")
        m2 = get(s, m, "penetration_cloth")
        if m2 is None or not m2["ours"] < 1.0:
            fails.append(f"R1 {s} M2 {m2['ours'] if m2 else float('nan'):.3f} not < 1.0")
    for s in ("r13_cape", "r13_4dd52"):
        for met, mg in MARGIN.items():
            t = get(s, m, met)
            if t is None:
                fails.append(f"R2 {s}:{met} not run")
            elif t["ci"][1] > mg:
                fails.append(f"R2 {s}:{met} diff {t['diff']:+.4f} upper bound {t['ci'][1]:+.4f} > {mg}")
    f = get("r13_identity", m, "face_sim")
    if f is None:
        fails.append("R2 face_sim not run")
    elif f["ci"][0] < FACE:
        fails.append(f"R2 face_sim diff {f['diff']:+.4f} lower bound {f['ci'][0]:+.4f} < {FACE}")
    res[m] = fails
    print(f"{m}: {'PASS' if not fails else 'FAIL'}" + ("; " + "; ".join(fails) if fails else ""))

print("\nmean (candidate | ours of the same folder; CI of diff):")
for s, mets in (("r13_wild", ["penetration", "penetration_cloth", "penetration_vtx", "penetration_new", "stretch", "volume"]),
                ("r13_wild40", ["penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r13_cape", ["chamfer", "p2s", "normal", "penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r13_4dd52", ["chamfer", "p2s", "normal", "penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r13_identity", ["face_sim"])):
    for m in C:
        cells = []
        for met in mets:
            t = get(s, m, met)
            cells.append(f"{met} {t['ours']:.3f}|{t['base']:.3f} d{t['diff']:+.4f} [{t['ci'][0]:+.4f},{t['ci'][1]:+.4f}]" if t else f"{met} -")
        print(f"{s} {m}: " + ", ".join(cells))

ok = [m for m in C if not res[m]]
if ok:
    pick = min(ok, key=lambda m: (get("r13_wild", m, "penetration")["ours"], C.index(m)))
    print(f"\nPICK: {pick} (lowest wild M1 among {ok}; tie -> earlier in the list ours_c1, e1, e2, tri)")
else:
    print("\nPICK: none; ours stays")

if len(sys.argv) > 2:
    print("\nreported, not gating: share of frames with area pen (M1) / cloth pen (M2) < 1%, seconds per frame (mean)")
    for s_, folders in (("wild", ["r13_wild"]), ("wild40", ["r13_wild40"]), ("cape", ["r13_cape"]),
                        ("4dd52", ["r13_4dd", "r13_4dd_ext", "r13_4dd_ext2"])):
        rows = [r for f in folders for p in glob(f"{sys.argv[2]}/{f}/*.json") for r in json.load(open(p))["rows"]]
        for m in ["ours"] + C:
            rr = [r for r in rows if r["method"] == m]
            if rr:
                print(f"{s_} {m}: frames {len(rr)}, M1<1% {100 * sum(r['penetration'] < 1 for r in rr) / len(rr):.1f}%, "
                      f"M2<1% {100 * sum(r.get('penetration_cloth', 99) < 1 for r in rr) / len(rr):.1f}%, "
                      f"time {sum(r['time'] for r in rr) / len(rr):.1f} s")

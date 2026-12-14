"""Round 14 rule (docs/rounds.md, "Round 14", fixed before any r14 test-set run) applied to stats.json.
Usage, from the repository root: python scripts/r14_rule.py results/r14_stats/stats.json results
(the output equals results/r14_stats/rule_output.txt)
Reference = ours_c1 (rows of the r13_* folders, suffix _r13 in stats.py). Candidates: ours_e1k, ours_e1kh (those run).
Guards are the Round 13 non-inferiority margins: a guard fails only if the upper end of the 95% bootstrap CI of
(candidate - ours_c1) exceeds the margin (lower end for face similarity)."""
import json, sys
from glob import glob

ex = json.load(open(sys.argv[1]))["extra"]
C = ["ours_e1k", "ours_e1kh"]
REF = "ours_c1_r13"
MARGIN = {"chamfer": 0.015, "p2s": 0.015, "normal": 0.001}
FACE = -0.01
FAMILY = 2   # planned Holm family for rule 1: 2 candidates x 2 wild sets (a candidate not run counts as p = 1)


def get(s, m, met):
    return next((t for t in ex if t["set"] == s and t["method"] == m and t["metric"] == met), None)


def holm_adj(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


C = [m for m in C if any(t["method"] == m for t in ex)]
r1 = [(m, s, get(s, m, "penetration")) for m in C for s in ("r14_wild", "r14_wild40")]
a1 = holm_adj([t["p_src"] if t else 1.0 for *_, t in r1] + [1.0] * (2 * (FAMILY - len(C))))
res = {}
for m in C:
    fails = []
    for (mm, s, t), a in zip(r1, a1):
        if mm != m:
            continue
        if t is None:
            fails.append(f"R1 {s} M1 not run")
        elif a < 0.05 and t["ci"][0] > 0 and t["diff"] > 0:
            fails.append(f"R1 {s} M1 significantly higher than ours_c1: diff {t['diff']:+.3f} adj p {a:.1e}")
        m2 = get(s, m, "penetration_cloth")
        if m2 is None or not m2["ours"] < 1.0:
            fails.append(f"R1 {s} M2 {m2['ours'] if m2 else float('nan'):.3f} not < 1.0")
    for s in ("r14_cape", "r14_4dd52"):
        for met, mg in MARGIN.items():
            t = get(s, m, met)
            if t is None:
                fails.append(f"R2 {s}:{met} not run")
            elif t["ci"][1] > mg:
                fails.append(f"R2 {s}:{met} diff {t['diff']:+.4f} upper bound {t['ci'][1]:+.4f} > {mg}")
    f = get("r14_identity", m, "face_sim")
    if f is None:
        fails.append("R2 face_sim not run")
    elif f["ci"][0] < FACE:
        fails.append(f"R2 face_sim diff {f['diff']:+.4f} lower bound {f['ci'][0]:+.4f} < {FACE}")
    res[m] = fails
    print(f"{m}: {'PASS' if not fails else 'FAIL'}" + ("; " + "; ".join(fails) if fails else ""))

print("\nmean (candidate | ours_c1; CI of diff candidate - ours_c1):")
for s, mets in (("r14_wild", ["penetration", "penetration_cloth", "penetration_vtx", "penetration_new", "stretch", "volume"]),
                ("r14_wild40", ["penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r14_cape", ["chamfer", "p2s", "normal", "penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r14_4dd52", ["chamfer", "p2s", "normal", "penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r14_identity", ["face_sim"])):
    for m in C:
        cells = []
        for met in mets:
            t = get(s, m, met)
            cells.append(f"{met} {t['ours']:.3f}|{t['base']:.3f} d{t['diff']:+.4f} [{t['ci'][0]:+.4f},{t['ci'][1]:+.4f}]" if t else f"{met} -")
        print(f"{s} {m}: " + ", ".join(cells))

ok = [m for m in C if not res[m] and get("r14_wild", m, "penetration")["ours"] < get("r14_wild", m, "penetration")["base"]]
if ok:
    pick = min(ok, key=lambda m: (get("r14_wild", m, "penetration")["ours"], C.index(m)))
    print(f"\nPICK: {pick} (lowest wild M1 among {ok}; tie -> earlier in ours_e1k, ours_e1kh)")
else:
    print("\nPICK: none; ours_c1 stays")

if len(sys.argv) > 2:
    print("\nreported, not gating: share of frames with M1 / M2 < 1%, seconds per frame (mean); ours_c1 from r13_*, candidates from r14_*")
    for s_, fs in (("wild", ["wild"]), ("wild40", ["wild40"]), ("cape", ["cape"]), ("4dd52", ["4dd", "4dd_ext", "4dd_ext2"])):
        for m in ["ours_c1"] + C:
            pre = "r13_" if m == "ours_c1" else "r14_"
            rr = [r for f in fs for p in glob(f"{sys.argv[2]}/{pre}{f}/*.json") for r in json.load(open(p))["rows"] if r["method"] == m]
            if rr:
                print(f"{s_} {m}: frames {len(rr)}, M1<1% {100 * sum(r['penetration'] < 1 for r in rr) / len(rr):.1f}%, "
                      f"M2<1% {100 * sum(r.get('penetration_cloth', 99) < 1 for r in rr) / len(rr):.1f}%, "
                      f"time {sum(r['time'] for r in rr) / len(rr):.1f} s")

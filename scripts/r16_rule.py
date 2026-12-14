"""Round 16 rule (docs/rounds.md, "Round 16", fixed before any r16 test-set run) applied to stats.json.
Usage, from the repository root: python scripts/r16_rule.py results/r16_stats/stats.json results
(the output equals results/r16_stats/rule_output.txt)
Reference = ours_e1k (rows of the r14_* folders, suffix _r14 in stats.py) and the body-joint avatarizer econ_avatar_bodyJ.
Candidates: the frozen ones that were run. A candidate passes when both parts of rule 1 hold (Chamfer on CAPE significantly
lower than ours_e1k and than econ_avatar_bodyJ) and no guard of rule 2 fails. Guards are non-inferiority margins: a guard
fails only if the bound of the 95% bootstrap CI of (candidate - ours_e1k) crosses its margin."""
import json, sys
from glob import glob

ex = json.load(open(sys.argv[1]))["extra"]
C = ["ours_e1kp", "ours_e1ks", "ours_e1kps"]
REF = "ours_e1k_r14"
MARGIN = {"chamfer": 0.015, "p2s": 0.015, "normal": 0.001}
SV = 0.5      # stretch and volume (points), wild sets and CAPE / 4D-DRESS
FACE = -0.01
FAMILY = 2    # planned Holm family: 2 frozen candidates; a candidate not run counts as p = 1 in every family


def get(s, m, met):
    return next((t for t in ex if t["set"] == s and t["method"] == m and t["metric"] == met), None)


def holm_adj(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def sig_lower(t, a):
    return t is not None and a < 0.05 and t["ci"][1] < 0


C = [m for m in C if any(t["method"] == m for t in ex)]
pad = lambda k: [1.0] * (k * max(FAMILY - len(C), 0))
# rule 1: CAPE Chamfer lower than ours_e1k (a) and than econ_avatar_bodyJ (b); Holm over candidates x 2
r1 = [(m, s, get(s, m, "chamfer")) for m in C for s in ("r16_cape", "r16_cape_bj")]
a1 = holm_adj([t["p_src"] if t else 1.0 for *_, t in r1] + pad(2))
# rule 2, M1 on the wild sets not significantly higher than ours_e1k; Holm over candidates x 2 sets
r2 = [(m, s, get(s, m, "penetration")) for m in C for s in ("r16_wild", "r16_wild40")]
a2 = holm_adj([t["p_src"] if t else 1.0 for *_, t in r2] + pad(2))
res = {}
for m in C:
    fails = []
    for (mm, s, t), a in zip(r1, a1):
        if mm == m and not sig_lower(t, a):
            ref = "ours_e1k" if s == "r16_cape" else "econ_avatar_bodyJ"
            fails.append(f"R1 {s} Chamfer not significantly lower than {ref}"
                         + (f": diff {t['diff']:+.4f} CI [{t['ci'][0]:+.4f},{t['ci'][1]:+.4f}] adj p {a:.1e}" if t else " (not run)"))
    for (mm, s, t), a in zip(r2, a2):
        if mm != m:
            continue
        if t is None:
            fails.append(f"R2 {s} M1 not run")
        elif a < 0.05 and t["ci"][0] > 0 and t["diff"] > 0:
            fails.append(f"R2 {s} M1 significantly higher than ours_e1k: diff {t['diff']:+.3f} adj p {a:.1e}")
        m2 = get(s, m, "penetration_cloth")
        if m2 is None or not m2["ours"] < 1.0:
            fails.append(f"R2 {s} M2 {m2['ours'] if m2 else float('nan'):.3f} not < 1.0")
    for s in ("r16_cape", "r16_4dd52"):
        for met, mg in MARGIN.items():
            t = get(s, m, met)
            if t is None:
                fails.append(f"R2 {s}:{met} not run")
            elif t["ci"][1] > mg:
                fails.append(f"R2 {s}:{met} diff {t['diff']:+.4f} upper bound {t['ci'][1]:+.4f} > {mg}")
    for s in ("r16_wild", "r16_wild40", "r16_cape", "r16_4dd52"):
        for met in ("stretch", "volume"):
            t = get(s, m, met)
            if t is None:
                fails.append(f"R2 {s}:{met} not run")
            elif t["ci"][1] > SV:
                fails.append(f"R2 {s}:{met} diff {t['diff']:+.3f} upper bound {t['ci'][1]:+.3f} > {SV}")
    f = get("r16_identity", m, "face_sim")
    if f is None:
        fails.append("R2 face_sim not run")
    elif f["ci"][0] < FACE:
        fails.append(f"R2 face_sim diff {f['diff']:+.4f} lower bound {f['ci'][0]:+.4f} < {FACE}")
    res[m] = fails
    print(f"{m}: {'PASS' if not fails else 'FAIL'}" + ("; " + "; ".join(fails) if fails else ""))

print("\nmean (candidate | ours_e1k; CI of diff candidate - ours_e1k):")
for s, mets in (("r16_wild", ["penetration", "penetration_cloth", "penetration_vtx", "penetration_new", "stretch", "volume"]),
                ("r16_wild40", ["penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r16_cape", ["chamfer", "p2s", "normal", "penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r16_4dd52", ["chamfer", "p2s", "normal", "penetration", "penetration_cloth", "penetration_vtx", "stretch", "volume"]),
                ("r16_identity", ["face_sim"])):
    for m in C:
        cells = []
        for met in mets:
            t = get(s, m, met)
            cells.append(f"{met} {t['ours']:.3f}|{t['base']:.3f} d{t['diff']:+.4f} [{t['ci'][0]:+.4f},{t['ci'][1]:+.4f}]" if t else f"{met} -")
        print(f"{s} {m}: " + ", ".join(cells))

print("\nreported, not gating: candidate minus econ_avatar_bodyJ (CI of the difference)")
for s in ("r16_cape_bj", "r16_4dd52_bj"):
    for m in C:
        cells = []
        for met in ("chamfer", "p2s", "normal", "stretch", "volume"):
            t = get(s, m, met)
            cells.append(f"{met} {t['ours']:.3f}|{t['base']:.3f} d{t['diff']:+.4f} [{t['ci'][0]:+.4f},{t['ci'][1]:+.4f}]" if t else f"{met} -")
        print(f"{s} {m}: " + ", ".join(cells))

ok = [m for m in C if not res[m]]
if ok:
    pick = min(ok, key=lambda m: (get("r16_cape", m, "chamfer")["ours"], C.index(m)))
    print(f"\nPICK: {pick} (lowest CAPE Chamfer among {ok}; tie -> earlier in ours_e1kp, ours_e1ks, ours_e1kps)")
else:
    print("\nPICK: none; ours_e1k stays")

if len(sys.argv) > 2:
    print("\nreported, not gating: share of frames with M1 / M2 < 1%, seconds per frame (mean); ours_e1k from r14_*, candidates from r16_*")
    for s_, fs in (("wild", ["wild"]), ("wild40", ["wild40"]), ("cape", ["cape"]), ("4dd52", ["4dd", "4dd_ext", "4dd_ext2"])):
        for m in ["ours_e1k"] + C:
            pre = "r14_" if m == "ours_e1k" else "r16_"
            rr = [r for f in fs for p in glob(f"{sys.argv[2]}/{pre}{f}/*.json") for r in json.load(open(p))["rows"] if r["method"] == m]
            if rr:
                print(f"{s_} {m}: frames {len(rr)}, M1<1% {100 * sum(r['penetration'] < 1 for r in rr) / len(rr):.1f}%, "
                      f"M2<1% {100 * sum(r.get('penetration_cloth', 99) < 1 for r in rr) / len(rr):.1f}%, "
                      f"time {sum(r['time'] for r in rr) / len(rr):.1f} s")

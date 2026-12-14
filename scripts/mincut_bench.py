"""Contact bench of the min-cut rule (repose/contact_cut.py) on the shells and labels of contact_bench.py.

Run mode (from the ECON root, same arguments as contact_bench.py): contact_bench.bench runs with only the methods
ours_r27_cut and ours_r27_cut9. Their source stage is the prepared shell of ours_r26a_none (everything before contact
handling, same topology) passed to contact_cut.skin_cut; the rest of the pipeline is unchanged. Each take's json also
gets the min-cut checks per method (zone size, outcomes, cut vertices, deleted faces without a zone corner, leaks).

    python scripts/mincut_bench.py --data <DD>/data --econ <DD>/ref/econ --pairs <DD>/pairs.json \
        --smplx <models> --out <dir>/dev --split dev --names <take> ...

Summary mode: J = false-bridge removal rate - intact-damage rate (pooled over the DEV takes) for none / abd / parts /
old / r26 from the R26A jsons and cut / cut9 from ours, with two-level person bootstrap intervals, the checks, and
the verdict of R27B_RULES.md.

    python scripts/mincut_bench.py --summary --bench <r26a bench dir> --mine <dir> --out results/contact_mincut/bench_dev.md
"""
import argparse
import glob
import json
import os
import os.path as osp
import sys
from collections import defaultdict
from dataclasses import replace

import numpy as np

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), ".."))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))

METHODS = {"none": "ours_r26a_none", "abd": "ours_r26a_abd", "parts": "ours_r26a_parts", "old": "ours",
           "r26": "ours_r26a_full", "cut": "ours_r27_cut", "cut9": "ours_r27_cut9", "geo": "ours_r28_geo",
           "geob": "ours_r28_geob", "geo20": "ours_r28_geo20", "geo20w": "ours_r28_geo20w"}
# candidate rounds (R27B_RULES.md, R28B_RULES.md); within a round, simpler first (tie-break)
ROUNDS = {"R27": ("cut", "cut9"), "R28": ("geob", "geo20", "geo20w", "geo")}
# excluded before any row (R28B_RULES.md): fails the intact-skirt unit test
UNSAFE = {"geo20w": "removes skirt wall faces in tests/test_mincut.py"}


def run(argv):
    import contact_bench as cb
    from repose import pipeline
    from repose.contact_cut import RULES, skin_cut
    from repose.pipeline import PRESETS_R27B, PRESETS_R28B

    orig = pipeline._source_stage
    cache, checks = {}, {}

    def stage(X, F, body_src, W_body, cfg, avatar=None):
        opt = RULES.get(cfg.contact_rule)
        if opt is None:
            return orig(X, F, body_src, W_body, cfg, avatar)
        base = orig(X, F, body_src, W_body, replace(cfg, contact_rule="r26", contact_veto=False, contact_cut=False),
                    avatar)
        key = (cfg.contact_rule, cfg.cap_edge, cfg.inpaint_order, pipeline._digest(base["X"], base["F"], body_src.verts))
        if key not in cache:
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            X2, F2, W, info = skin_cut(base["X"], base["F"], body_src, W_body, tau_d=cfg.tau_d, tau_n=cfg.tau_n,
                                       delta_c=cfg.delta_c, cap_edge=cfg.cap_edge, order=cfg.inpaint_order,
                                       **{"tau_near": cfg.tau_near, **opt})
            cache[key] = {"X": X2, "F": F2, "W": W, "info": info, "margin": None}
            checks[cfg.contact_rule] = {
                "zone_verts": int(info["zone"].sum()), "cut_verts": int(info["cut_verts"].sum()),
                "deleted_faces": info["n_bridge"], "deleted_outside_zone": info["deleted_outside_zone"],
                "leaks": info["leaks"], **{f"zones_{k}": int(v) for k, v in info["zone_outcomes"].items()}}
        return cache[key]

    ap = argparse.ArgumentParser()
    for k in ("--data", "--econ", "--pairs", "--smplx", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--split", default="")
    ap.add_argument("--set", default="r27b", choices=("r27b", "r28b"))
    a = ap.parse_args(argv)
    presets = PRESETS_R27B if a.set == "r27b" else PRESETS_R28B
    pipeline._source_stage = stage
    cb._source_stage = stage
    cb.METHODS = {"ours_r26a_none": cb.METHODS["ours_r26a_none"], **presets}   # the first gives the shared shell
    a.methods = list(presets)
    os.makedirs(a.out, exist_ok=True)
    jobs = {j["name"]: j for j in json.load(open(a.pairs))}
    rule = {n: c.contact_rule for n, c in presets.items()}
    for name in a.names:
        out = osp.join(a.out, f"{name}.json")
        if osp.exists(out):
            continue
        checks.clear()
        cb.bench(jobs[name], a)
        res = json.load(open(out))
        for m in res["methods"]:
            res["methods"][m]["mincut"] = checks[rule[m]]
        with open(out + ".tmp", "w") as fh:
            json.dump(res, fh)
        os.replace(out + ".tmp", out)
        print("done", name, flush=True)


# ------------------------------------------------------------------------------------------------ diagnosis
def diag(argv):
    """Per labelled candidate face of the shared shell: the zone conditions of its pair, the outcome of the min-cut
    rule, and local cues (one npz per take). Labels as in contact_bench.bench."""
    import contact_bench as cb
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    from eval_4ddress import apply, gt_meshes, gt_pose, icp, similarity, take_dir
    from repose import body as B
    from repose import econ_io as E
    from repose.contact_cut import zone_cut
    from repose.geometry import closest_on_mesh, smooth_normals, unique_rows
    from repose.pipeline import _source_stage
    from repose.skinning import body_face_groups, gated_weights, rest_vertices

    ap = argparse.ArgumentParser()
    for k in ("--data", "--econ", "--pairs", "--smplx", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    jobs = {j["name"]: j for j in json.load(open(a.pairs))}
    cfg = cb.METHODS["ours_r26a_none"]
    for name in a.names:
        out = osp.join(a.out, f"{name}.npz")
        if osp.exists(out):
            continue
        job = jobs[name]
        seq = take_dir(a.data, job["subject"], job["outfit"], job["take"])
        X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), job["name"])
        m = E.model_for(p, a.smplx)
        src = E.source_body(m, p)
        W_body = m.lbs_weights.numpy()
        Fb = np.asarray(src.faces, np.int64)
        grp_f = body_face_groups(W_body, Fb)
        src_pose = B.full_pose_from_params(p).reshape(55, 3)
        Vs, Fs, Bs = gt_meshes(seq, job["source"])
        T = icp(similarity(src.verts.numpy().astype(np.float64), Bs), X, Vs, Fs)
        s0 = _source_stage(X, F, src, W_body, cfg)
        X0, F0, info0 = s0["X"], np.asarray(s0["F"], np.int64), s0["info"]
        g = info0["group"][F0]
        ga, gb = g.min(1), g.max(1)
        cand = (ga != gb) & ((g == ga[:, None]) | (g == gb[:, None])).all(1) & (info0["dist"][F0] < cb.TAU_D).all(1)
        ci = np.where(cand)[0]
        cen = apply(T, X0[F0[ci]].mean(1))
        sep, probe = [], []
        for frame in job["targets"]:
            Vg, Fg, Bg = gt_meshes(seq, frame)
            ya, yb = cb.carry(cen, ga[ci], Bs, Bg, Fb, grp_f), cb.carry(cen, gb[ci], Bs, Bg, Fb, grp_f)
            sep.append(np.linalg.norm(ya - yb, axis=1))
            q = np.concatenate([ya + t * (yb - ya) for t in (0.25, 0.5, 0.75)])
            probe.append(closest_on_mesh(q, Vg, Fg)[0].reshape(3, -1).T)
        sep, probe = np.stack(sep), np.stack(probe)
        best = sep.argmax(0)
        j = np.arange(len(ci))
        pb, sb = probe[best, j], sep[best, j]
        lab = np.zeros(len(ci), np.int64)
        lab[(sb >= cb.SEP_MIN) & (pb.max(1) < cb.TAU_IN)] = 1
        lab[(sb >= cb.SEP_MIN) & (pb[:, 1] > cb.TAU_OUT)] = -1
        keep = lab != 0
        fi, la, a_, b_ = ci[keep], lab[keep], ga[ci][keep], gb[ci][keep]

        # zone conditions and the min-cut outcome on the same shell
        V_rest = rest_vertices(src, W_body)
        _, _, info = gated_weights(X0, F0, src.verts, Fb, W_body, V_rest, cfg.tau_d, cfg.tau_n, contact=True,
                                   delta_c=cfg.delta_c, rest_margin=0.03)
        D, P, R = info["dgrp"], info["P"], info["P_rest"]
        zone, cutv, _, recs = zone_cut(X0, F0, {"group": info["group"], "D": D, "P": P, "R": R}, 0.03, 0.03)
        code = {"kept": 1, "joined": 2, "cut": 3}
        outc = {}
        for r in recs:
            o = outc.setdefault(r["pair"], np.zeros(len(X0), np.int64))
            o[r["K"]] = np.maximum(o[r["K"]], code[r["outcome"]])
        v = F0[fi]                                            # (m, 3) corners
        A_, B_ = a_[:, None], b_[:, None]
        Da, Db = D[v, A_], D[v, B_]
        Pa, Pb, Ra, Rb = P[v, A_], P[v, B_], R[v, A_], R[v, B_]
        sp_, sr = np.linalg.norm(Pa - Pb, axis=-1), np.linalg.norm(Ra - Rb, axis=-1)
        acc = sr > sp_ + 0.03
        near = np.maximum(Da, Db) <= 0.03
        x = X0[v]
        ua = (x - Pa) / np.maximum(Da, 1e-9)[..., None]
        ub = (x - Pb) / np.maximum(Db, 1e-9)[..., None]
        nx = smooth_normals(X0, F0)[v]
        d_ab = Pb - Pa
        t = ((x - Pa) * d_ab).sum(-1) / np.maximum((d_ab ** 2).sum(-1), 1e-12)
        oc = np.array([outc.get((p_, q_), np.zeros(len(X0), np.int64))[vv] for p_, q_, vv in zip(a_, b_, v)],
                      np.int64).reshape(len(fi), 3)
        # rest-pose geodesic between the two closest points (edge graph of the rest body, capped at 0.6 m)
        Eb = unique_rows(np.sort(np.concatenate([Fb[:, [0, 1]], Fb[:, [1, 2]], Fb[:, [2, 0]]]), 1))
        Gb = coo_matrix((np.linalg.norm(V_rest[Eb[:, 0]] - V_rest[Eb[:, 1]], axis=1), (Eb[:, 0], Eb[:, 1])),
                        shape=(len(V_rest),) * 2).tocsr()
        tree = cKDTree(V_rest)
        ia, ib = tree.query(Ra.mean(1))[1], tree.query(Rb.mean(1))[1]
        geo = np.full(len(fi), 0.6)
        srcs, inv = np.unique(ia, return_inverse=True)
        for s in range(0, len(srcs), 500):
            Dg = dijkstra(Gb, directed=False, indices=srcs[s:s + 500], limit=0.6)
            sel = (inv >= s) & (inv < s + 500)
            geo[sel] = np.minimum(Dg[inv[sel] - s, ib[sel]], 0.6)
        np.savez_compressed(
            out, name=name, subject=job["subject"], lab=la, pair=a_ * 10 + b_, area=np.linalg.norm(np.cross(
                x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) / 2,
            dmax=np.maximum(Da, Db).max(1), dmin=np.minimum(Da, Db).mean(1), sep_p=sp_.mean(1), sep_r=sr.mean(1),
            n_near=near.sum(1), n_acc=acc.sum(1), n_zone=(near & acc).sum(1), n_zone_any=zone[v].sum(1),
            outcome=oc.max(1), deleted=cutv[v].any(1), between=t.mean(1),
            sandwich=(ua * ub).sum(-1).mean(1), facing=np.maximum((nx * ua).sum(-1), (nx * ub).sum(-1)).mean(1),
            geo=geo, gate=info["gate"][v].sum(1), sb=sb[keep])
        print("diag", name, len(fi), int((la == -1).sum()), int((la == 1).sum()), flush=True)


# ------------------------------------------------------------------------------------------------ summary
def summary(a):
    import interaction22 as ia
    r26 = {osp.basename(f): json.load(open(f)) for f in sorted(glob.glob(osp.join(a.bench, "dev", "*.json")))}
    mine = {}
    for d in a.mine:
        for f in sorted(glob.glob(osp.join(d, "*.json"))):
            t = json.load(open(f))
            if osp.basename(f) in mine:
                prev = mine[osp.basename(f)]
                prev["methods"].update(t["methods"])
                prev["rows"] += t["rows"]
            else:
                mine[osp.basename(f)] = t
    mismatch, people = [], defaultdict(list)
    for name, t in sorted(mine.items()):
        if name not in r26:
            mismatch.append(f"{name}: no R26A json")
            continue
        ref = r26[name]
        if any(t[k] != ref[k] for k in ("candidates", "false", "intact")):
            mismatch.append(f"{name}: labels differ ({t['false']}/{t['intact']} vs {ref['false']}/{ref['intact']})")
            continue
        both = dict(ref)
        both["methods"] = {**ref["methods"], **t["methods"]}
        both["rows"] = ref["rows"] + t["rows"]
        people[t["subject"]].append(both)
    P = list(people.values())
    have = [k for k, m in METHODS.items() if P and all(m in t["methods"] for ts in P for t in ts)]

    def J(s, m):
        return ia.stat(s, m, "false_removed") - ia.stat(s, m, "intact_damaged")

    def ci(f):
        lo, hi = ia.boot(people, f)
        return f"[{lo:+.3f}, {hi:+.3f}]"

    n_t = sum(len(ts) for ts in P)
    lines = [f"# Contact bench, DEV (min-cut rule vs comparators; same shells and labels)", "",
             f"DEV takes {n_t} of {len(mine)} run, people {len(P)}; labelled false {sum(t['false'] for ts in P for t in ts)},"
             f" intact {sum(t['intact'] for ts in P for t in ts)}. Rates pooled over takes; 95% two-level person bootstrap"
             f" (2000 draws, seed 0).", ""]
    if mismatch:
        lines += ["Excluded (consistency gate): " + "; ".join(mismatch), ""]
    lines += ["| method | false removed | intact damaged | J | J 95% CI | wrong side | local stretch | pen near |",
              "|---|---|---|---|---|---|---|---|"]
    Js = {}
    for k in have:
        m = METHODS[k]
        Js[k] = J(P, m)
        lines.append(f"| {k} | {ia.stat(P, m, 'false_removed'):.3f} | {ia.stat(P, m, 'intact_damaged'):.3f} | "
                     f"{Js[k]:+.3f} | {ci(lambda s: J(s, m))} | {ia.stat(P, m, 'wrong_side'):.3f} | "
                     f"{ia.stat(P, m, 'local_stretch'):.2f} | {ia.stat(P, m, 'pen_near'):.2f} |")
    comps = [k for k in ("old", "r26", "parts") if k in Js]
    best = max(comps, key=Js.get) if comps else None
    lines += ["", f"Best comparator on DEV: {best} (J {Js[best]:+.3f})." if best else "No comparator rows.", ""]
    for rnd, cands in ROUNDS.items():
        if any(k in Js for k in cands):
            verdict_round(rnd, cands, Js, best, people, P, J, ia, lines, mismatch)
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        fh.write("\n".join(lines))
    print("\n".join(lines))


def verdict_round(rnd, cands, Js, best, people, P, J, ia, lines, mismatch):
    if rnd == "R28":
        lines += ["R28: second DEV selection round (rules R28B_RULES.md, written after the R27 rows and a DEV "
                  "diagnosis; the HELD confirm decides later).", ""]
    eligible = []
    for k in cands:
        if k not in Js or best is None:
            continue
        m, mb = METHODS[k], METHODS[best]
        lo, hi = ia.boot(people, lambda s: J(s, m) - J(s, mb))
        ms = [t["methods"][m] for ts in P for t in ts]
        ck = {"deleted_outside_zone": sum(x["mincut"]["deleted_outside_zone"] for x in ms),
              "leaks": sum(x["mincut"]["leaks"] for x in ms),
              "w_min": min(x["w_min"] for x in ms), "rowsum_err": max(x["rowsum_err"] for x in ms),
              "neg_cond_used": sum(x.get("cond_min_used", 0) < 0 for x in ms),
              "unseeded_components": sum(x["unseeded_components"] for x in ms),
              "unseeded_verts": sum(x["unseeded_verts"] for x in ms),
              "zones_cut": sum(x["mincut"]["zones_cut"] for x in ms),
              "zones_joined": sum(x["mincut"]["zones_joined"] for x in ms),
              "zones_kept": sum(x["mincut"]["zones_kept"] for x in ms),
              "deleted_faces": sum(x["mincut"]["deleted_faces"] for x in ms)}
        gain = Js[k] - Js[best]
        c1 = gain >= 0.10 and lo > 0
        c2 = ck["deleted_outside_zone"] == 0
        c3 = (ck["leaks"] == 0 and ck["w_min"] >= -1e-9 and ck["rowsum_err"] <= 1e-6 and ck["neg_cond_used"] == 0)
        lines += [f"**{k}**: J - J_{best} = {gain:+.3f} [{lo:+.3f}, {hi:+.3f}] -> rule 1 {'PASS' if c1 else 'FAIL'};"
                  f" safety (deleted faces without a zone corner {ck['deleted_outside_zone']}) {'PASS' if c2 else 'FAIL'};"
                  f" no leakage (leaks {ck['leaks']}, w_min {ck['w_min']:.2e}, row-sum err {ck['rowsum_err']:.1e},"
                  f" takes with a negative used conductance {ck['neg_cond_used']}) {'PASS' if c3 else 'FAIL'};"
                  f" unseeded components {ck['unseeded_components']} ({ck['unseeded_verts']} vertices, fallback);"
                  f" zone components cut/joined/kept {ck['zones_cut']}/{ck['zones_joined']}/{ck['zones_kept']},"
                  f" deleted faces {ck['deleted_faces']}.", ""]
        if k in UNSAFE:
            lines[-2] += f" Not eligible: {UNSAFE[k]}."
        elif c1 and c2 and c3 and not mismatch:
            eligible.append(k)
    tag = "VERDICT" if rnd == "R27" else f"VERDICT {rnd}"
    if eligible:
        top = max(Js[k] for k in eligible)
        pick = next(k for k in cands if k in eligible and Js[k] >= top - 0.01)     # simpler one on a near tie
        verdict = f"{tag}: {METHODS[pick]} eligible (J {Js[pick]:+.3f} vs {best} {Js[best]:+.3f})"
    else:
        top = max(cands, key=lambda k: Js.get(k, -9))
        verdict = f"{tag}: none eligible" + (f" (best candidate {top} J {Js[top]:+.3f} vs {best} {Js[best]:+.3f})"
                                             if best else "")
    lines += [verdict + ". PROPOSED DEFAULT: no (needs the R19 guards on DEV preset rows; the main chat decides).", ""]
    return verdict


if __name__ == "__main__":
    if "--summary" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--summary", action="store_true")
        ap.add_argument("--bench", required=True)
        ap.add_argument("--mine", required=True, nargs="+")
        ap.add_argument("--out", required=True)
        summary(ap.parse_args())
    elif "--diag" in sys.argv:
        diag([x for x in sys.argv[1:] if x != "--diag"])
    else:
        run(sys.argv[1:])

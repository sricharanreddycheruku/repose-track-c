"""Transport benchmark: skinning vs normal-offset transport vs the corrected-rotation rule, on fixed anchors and weights.

    python transport_bench.py geom --data DD --econ DD/ref/econ --pairs DD/pairs.json --smplx data/smpl_related/models --out DIR
        [--people 00127 ...] [--max_targets 3]
    python transport_bench.py rows RUN_PY [run.py arguments]     # the Round 19 dev runner with PRESETS_R26C merged in

``geom`` needs no new reconstruction rows: for each 4D-DRESS DEV take and target frame it builds the three transports from the same
source stage, anchors (face, barycentrics) and anchoring weights, and writes one json per take. The three:
  lbs      Y = sum_j w_j (G_t G_s^-1)_j x
  normal   y_an = a_t + s h n_t, h = (x - a_s) . n_s
  full     y_an = a_t + s Q (x - a_s)      (corrected blended rotation, the default)
and the blended results alpha y_an + (1 - alpha) lbs. It reports the area share of cloth whose anchor is a face-interior point with the
offset along the normal (where normal and full agree up to the interpolation of normals), and the distances between the transports, by
tangential offset and by distance to the nearest body joint. Run from the ECON root on a box (python from the r13 env).
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

import numpy as np

HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [osp.dirname(HERE), HERE]

TANG_BINS = [0.0, 0.005, 0.010, 0.020, 1.0]           # m
JOINT_BINS = [0.0, 0.05, 0.10, 0.20, 10.0]            # m
PAR_DEG = 1.0


def area_weights(X, F, mask_faces):
    tri = X[F]
    a = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) * mask_faces
    w = np.zeros(len(X))
    for k in range(3):
        np.add.at(w, F[:, k], a / 3.0)
    return w


def wmean(x, w):
    return float((x * w).sum() / max(w.sum(), 1e-12))


def wquant(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])]) if len(x) and c[-1] > 0 else float("nan")


def bins(values, edges, w, diffs):
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (values >= lo) & (values < hi)
        row = {"lo": lo, "hi": hi, "area_share": float(w[m].sum() / max(w.sum(), 1e-12))}
        for k, d in diffs.items():
            row[k + "_mean_mm"] = 1000 * wmean(d[m], w[m]) if m.any() else None
        out.append(row)
    return out


def transports(X, F, W, info, src, tgt, W_body, R, sigma):
    from repose.deform import anchor_blend, anchor_diagnostics, anchor_frame, anchored_normal, lbs
    from repose.geometry import as_np
    Y_lbs = lbs(X, W, R)
    p_s, p_t, Q = anchor_frame(info, src, tgt, W_body, R)
    Ya_full = p_t + np.einsum("nab,nb->na", Q, X - p_s)
    Ya_norm = anchored_normal(X, info, src, tgt, W_body, R)
    a = anchor_blend(X, F, info["dist"], sigma=sigma)
    blend = lambda Ya: a[:, None] * Ya + (1 - a[:, None]) * Y_lbs
    dg = anchor_diagnostics(X, info, src, tgt, W_body, R)
    return dict(lbs=Y_lbs, an_full=Ya_full, an_norm=Ya_norm, full=blend(Ya_full), norm=blend(Ya_norm), alpha=a, diag=dg)


def stats(X, F, W, joints, T):
    from repose.metrics import cloth_faces
    cf = cloth_faces(F, W)
    w = area_weights(X, F, cf)
    dg, a = T["diag"], T["alpha"]
    d = lambda A, B: np.linalg.norm(A - B, axis=1)
    diffs = {"norm_vs_full": d(T["an_norm"], T["an_full"]), "lbs_vs_full": d(T["lbs"], T["an_full"])}
    bl = {"norm_vs_full": d(T["norm"], T["full"]), "lbs_vs_full": d(T["lbs"], T["full"])}
    jd = np.linalg.norm(X[:, None] - joints[None], axis=-1).min(1)
    par = dg["interior"] & (np.degrees(dg["par_face"]) < PAR_DEG)
    par5 = dg["interior"] & (np.degrees(dg["par_face"]) < 5.0)
    out = {"cloth_area": float(w.sum())}
    for name, sel in (("all", np.ones(len(X), bool)), ("alpha_ge_0.5", a >= 0.5), ("alpha_ge_0.05", a >= 0.05)):
        ws = w * sel
        s = {"area_share": float(ws.sum() / max(w.sum(), 1e-12)),
             "interior": wmean(dg["interior"], ws), "interior_and_normal_offset": wmean(par, ws),
             "interior_and_normal_offset_5deg": wmean(par5, ws),
             "edge_or_vertex_anchor": wmean(~dg["interior"], ws), "tangential_gt_5mm": wmean(dg["tang"] > 0.005, ws),
             "offset_h_mean_mm": 1000 * wmean(np.abs(dg["h"]), ws)}
        for k, v in diffs.items():
            s["anchored_" + k + "_mean_mm"] = 1000 * wmean(v, ws)
            s["anchored_" + k + "_p95_mm"] = 1000 * wquant(v, ws, 0.95)
        for k, v in bl.items():
            s["blended_" + k + "_mean_mm"] = 1000 * wmean(v, ws)
            s["blended_" + k + "_p95_mm"] = 1000 * wquant(v, ws, 0.95)
        s["blended_norm_vs_full_max_mm"] = 1000 * float(bl["norm_vs_full"][ws > 0].max()) if (ws > 0).any() else None
        out[name] = s
    sel = a >= 0.5
    ws = w * sel
    out["by_tangential_offset"] = bins(dg["tang"], TANG_BINS, ws, {"anchored_norm_vs_full": diffs["norm_vs_full"],
                                                                  "anchored_lbs_vs_full": diffs["lbs_vs_full"]})
    out["by_joint_distance"] = bins(jd, JOINT_BINS, ws, {"anchored_norm_vs_full": diffs["norm_vs_full"],
                                                         "anchored_lbs_vs_full": diffs["lbs_vs_full"]})
    out["rotation"] = {"psi_deg_p50": np.degrees(wquant(dg["psi"], w, 0.5)), "psi_deg_p95": np.degrees(wquant(dg["psi"], w, 0.95)),
                       "psi_deg_max": float(np.degrees(dg["psi"].max())), "area_psi_gt_60deg": wmean(dg["psi"] > np.radians(60), w),
                       "corr_deg_p95": np.degrees(wquant(dg["corr"], w, 0.95)), "corr_deg_max": float(np.degrees(dg["corr"].max())),
                       "qnorm_min": float(dg["qnorm"].min()), "qnorm_p01": wquant(dg["qnorm"], w, 0.01),
                       "area_qnorm_lt_0.5": wmean(dg["qnorm"] < 0.5, w), "n_opposite_anchor_faces": int(dg["opposite"].sum()),
                       "alpha_min": float(a.min()), "alpha_max": float(a.max())}
    return out


def geom(a):
    import torch
    import eval_4ddress as ev
    from repose import body as B
    from repose import econ_io as E
    from repose.body import relative_transforms
    from repose.geometry import as_np, closest_on_mesh
    from repose.pipeline import PRESETS, _source_stage
    cfg = PRESETS["ours_e1k"]
    os.makedirs(a.out, exist_ok=True)
    jobs = json.load(open(a.pairs))
    dev = {"00127", "00135", "00137", "00147", "00149", "00152", "00156", "00163", "00168", "00170", "00175", "00179", "00185", "00188"}
    keep = set(a.people) if a.people else dev
    assert keep <= dev, "only DEV people"
    for job in jobs:
        if job["subject"] not in keep or not osp.exists(osp.join(a.econ, "obj", job["name"] + "_0_full.obj")):
            continue
        dst = osp.join(a.out, job["name"] + ".json")
        if osp.exists(dst):
            continue
        t0 = time.time()
        torch.set_num_threads(2)
        seq = ev.take_dir(a.data, job["subject"], job["outfit"], job["take"])
        X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), job["name"])
        m = E.model_for(p, a.smplx)
        src = E.source_body(m, p)
        W_body = m.lbs_weights.numpy()
        src_pose = B.full_pose_from_params(p).reshape(55, 3)
        jid = list(B.JOINT_IDS.values())
        S = _source_stage(X, F, src, W_body, cfg, None)
        Xs, Fs, W, info = S["X"], S["F"], S["W"], dict(S["info"])
        if "fid" not in info:
            d, fid, bary, _ = closest_on_mesh(Xs, src.verts, src.faces)
            info.update(dist=d, fid=fid, bary=bary)
        rows = []
        for frame in job["targets"][:a.max_targets]:
            pose, hands = ev.gt_pose(seq, frame)
            pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
            if not hands:
                pose[25:] = src_pose[25:]
            tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
            R = as_np(relative_transforms(src, tgt))
            T = transports(Xs, Fs, W, info, src, tgt, W_body, R, cfg.sigma)
            rows.append({"frame": frame, **stats(Xs, Fs, W, as_np(src.joints)[jid], T)})
        json.dump({"name": job["name"], "subject": job["subject"], "rows": rows, "sec": time.time() - t0}, open(dst + ".tmp", "w"))
        os.replace(dst + ".tmp", dst)
        print("done", job["name"], flush=True)


def rows(argv):
    """Run r19_dev/run.py with PRESETS_R26C available as R22-style candidates."""
    import repose.pipeline as P
    P.PRESETS_R22.update(P.PRESETS_R26C)
    run_py = argv[0]
    sys.path.insert(0, osp.dirname(osp.abspath(run_py)))
    import run
    sys.argv = [run_py] + argv[1:]
    run.main()


KEYS = ["chamfer", "p2s", "normal", "penetration_cloth", "penetration_new", "stretch", "volume"]
REF, CANDS = "ours_e1k", ["ours_r26c_normal", "ours_r26c_lbs"]


def unit_values(items, method, key, by_person):
    """{unit: value}: mean over targets of one take; with by_person a list of take means per person."""
    out = {}
    for it in items:
        v = [r[key] for r in it["rows"] if r["method"] == method and r.get(key) is not None]
        if v:
            out[(it.get("subject") or it["name"], it["name"])] = float(np.mean(v))
    if not by_person:
        return out
    per = {}
    for (sub, name), x in out.items():
        per.setdefault(sub, []).append(x)
    return per


def boot_means(groups, draws=10000, seed=0):
    """Two-level bootstrap (units, then takes within a unit) of the mean of group means; groups = list of lists."""
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for d in range(draws):
        pick = rng.integers(0, len(groups), len(groups))
        out[d] = np.mean([np.mean(rng.choice(groups[g], len(groups[g]))) for g in pick])
    return out


def report(args):
    """Paired differences (candidate - ours_e1k) and the share of the lbs -> full gain the normal rule recovers."""
    import glob
    L = []
    for sname in args.sets:
        d = osp.join(args.runs, sname)
        items = [json.load(open(p)) for p in sorted(glob.glob(osp.join(d, "*.json")))]
        if not items:
            continue
        by = sname == "4dd_dev"
        for it in items:
            it.setdefault("subject", it["name"].split("_")[0] if by else it["name"])
        L += [f"## {sname}: {len(items)} items", "", "| metric | ours_e1k | normal - e1k [95% CI] | lbs - e1k [95% CI] | share of lbs->full gain recovered by normal [95% CI] |", "|---|---|---|---|---|"]
        for key in KEYS:
            vals = {m: unit_values(items, m, key, by) for m in [REF] + CANDS}
            if not vals[REF]:
                continue
            common = set(vals[REF]) & set(vals[CANDS[0]]) & set(vals[CANDS[1]])
            if not common:
                continue
            if by:
                g = {m: [vals[m][k] for k in sorted(common)] for m in vals}
                pairs = lambda m: [[vals[m][k][i] - vals[REF][k][i] for i in range(min(len(vals[m][k]), len(vals[REF][k])))] for k in sorted(common)]
                # takes are paired by order of the sorted take names within a person
            samples = {}
            for m in [REF] + CANDS:
                if by:
                    samples[m] = [vals[m][k] for k in sorted(common)]
                else:
                    samples[m] = [[vals[m][k]] for k in sorted(common)]
            n = min(len(x) for x in samples[REF])
            rng_draws = 10000
            rng = np.random.default_rng(0)
            diffs = {m: np.empty(rng_draws) for m in CANDS}
            mref = np.empty(rng_draws)
            share = np.empty(rng_draws)
            keys = sorted(common)
            for dd in range(rng_draws):
                pick = rng.integers(0, len(keys), len(keys))
                acc = {m: [] for m in [REF] + CANDS}
                for gi in pick:
                    ln = len(samples[REF][gi])
                    idx = rng.integers(0, ln, ln)
                    for m in acc:
                        acc[m].append(np.mean([samples[m][gi][i] for i in idx if i < len(samples[m][gi])]))
                mm = {m: float(np.mean(v)) for m, v in acc.items()}
                mref[dd] = mm[REF]
                for m in CANDS:
                    diffs[m][dd] = mm[m] - mm[REF]
                den = mm[CANDS[1]] - mm[REF]
                share[dd] = (mm[CANDS[1]] - mm[CANDS[0]]) / den if abs(den) > 1e-9 else np.nan
            point = {m: float(np.mean([np.mean(v) for v in samples[m]])) for m in [REF] + CANDS}
            ci = lambda x: np.nanpercentile(x, [2.5, 97.5])
            sh = (point[CANDS[1]] - point[CANDS[0]]) / (point[CANDS[1]] - point[REF]) if abs(point[CANDS[1]] - point[REF]) > 1e-9 else float("nan")
            L.append(f"| {key} | {point[REF]:.4f} | {point[CANDS[0]] - point[REF]:+.4f} [{ci(diffs[CANDS[0]])[0]:+.4f}, {ci(diffs[CANDS[0]])[1]:+.4f}] | "
                     f"{point[CANDS[1]] - point[REF]:+.4f} [{ci(diffs[CANDS[1]])[0]:+.4f}, {ci(diffs[CANDS[1]])[1]:+.4f}] | {sh:.2f} [{ci(share)[0]:.2f}, {ci(share)[1]:.2f}] |")
        L.append("")
    txt = "\n".join(L)
    open(args.out, "w").write(txt + "\n")
    print(txt)


def geom_summary(args):
    """Person-averaged table of the geometric bench (areas, distances between the transports, strata)."""
    import glob
    items = [json.load(open(p)) for p in sorted(glob.glob(osp.join(args.dir, "*.json")))]
    per = {}
    for it in items:
        per.setdefault(it["subject"], []).append(it["rows"])
    people = sorted(per)
    mean_of = lambda f: float(np.mean([np.mean([f(r) for rows in per[p] for r in rows]) for p in people]))
    L = [f"# Transport geometry: {len(items)} takes, {sum(len(i['rows']) for i in items)} target frames, {len(people)} DEV people (person-averaged, area-weighted over cloth)", ""]
    L += ["| cloth subset | area share | anchor interior | interior and offset within 1 deg of face normal | within 5 deg | edge/vertex anchor | tangential > 5 mm | mean |offset| mm | anchored normal-vs-full mean / p95 (mm) | anchored lbs-vs-full mean / p95 (mm) | blended normal-vs-full mean / p95 / max (mm) | blended lbs-vs-full mean / p95 (mm) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sub in ("all", "alpha_ge_0.5", "alpha_ge_0.05"):
        f = lambda k: mean_of(lambda r: r[sub][k])
        L.append(f"| {sub} | {100*f('area_share'):.1f}% | {100*f('interior'):.1f}% | {100*f('interior_and_normal_offset'):.1f}% | {100*f('interior_and_normal_offset_5deg'):.1f}% | "
                 f"{100*f('edge_or_vertex_anchor'):.1f}% | {100*f('tangential_gt_5mm'):.1f}% | {f('offset_h_mean_mm'):.1f} | "
                 f"{f('anchored_norm_vs_full_mean_mm'):.2f} / {f('anchored_norm_vs_full_p95_mm'):.2f} | {f('anchored_lbs_vs_full_mean_mm'):.2f} / {f('anchored_lbs_vs_full_p95_mm'):.2f} | "
                 f"{f('blended_norm_vs_full_mean_mm'):.2f} / {f('blended_norm_vs_full_p95_mm'):.2f} / {max(r[sub]['blended_norm_vs_full_max_mm'] or 0 for it in items for r in it['rows']):.1f} | "
                 f"{f('blended_lbs_vs_full_mean_mm'):.2f} / {f('blended_lbs_vs_full_p95_mm'):.2f} |")
    for title, key in (("Strata by tangential offset |o - (o.n)n| (cloth with anchoring weight >= 0.5)", "by_tangential_offset"),
                       ("Strata by distance to the nearest body joint (cloth with anchoring weight >= 0.5)", "by_joint_distance")):
        L += ["", f"## {title}", "", "| bin (mm / cm) | area share | anchored normal-vs-full mean (mm) | anchored lbs-vs-full mean (mm) |", "|---|---|---|---|"]
        nb = len(items[0]["rows"][0][key])
        for b in range(nb):
            g = lambda k: mean_of(lambda r: r[key][b][k] if r[key][b][k] is not None else np.nan)
            lo, hi = items[0]["rows"][0][key][b]["lo"], items[0]["rows"][0][key][b]["hi"]
            lab = f"{lo*1000:.0f}-{hi*1000:.0f} mm" if key == "by_tangential_offset" else f"{lo*100:.0f}-{hi*100:.0f} cm"
            L.append(f"| {lab} | {100*g('area_share'):.2f}% | {g('anchored_norm_vs_full_mean_mm'):.2f} | {g('anchored_lbs_vs_full_mean_mm'):.2f} |")
    R = [r["rotation"] for it in items for r in it["rows"]]
    L += ["", "## Rotation rule", "",
          f"- angle psi between Q n_s and n_t at the anchor (deg): median {np.mean([x['psi_deg_p50'] for x in R]):.2f}, p95 {np.mean([x['psi_deg_p95'] for x in R]):.2f}, max {max(x['psi_deg_max'] for x in R):.1f}; area with psi > 60 deg: {100*np.mean([x['area_psi_gt_60deg'] for x in R]):.3f}%",
          f"- normal correction at body vertices (deg): p95 {np.mean([x['corr_deg_p95'] for x in R]):.1f}, max {max(x['corr_deg_max'] for x in R):.1f}",
          f"- norm of the blended quaternion before normalisation: min {min(x['qnorm_min'] for x in R):.3f}, 1st percentile {np.mean([x['qnorm_p01'] for x in R]):.3f}; area below 0.5: {100*np.mean([x['area_qnorm_lt_0.5'] for x in R]):.3f}%",
          f"- anchor faces with a nearly opposite normal pair (R n_s . n_t < -0.999): {sum(x['n_opposite_anchor_faces'] for x in R)} over {len(R)} frames",
          f"- anchoring weight range: [{min(x['alpha_min'] for x in R):.2e}, {max(x['alpha_max'] for x in R):.3f}]"]
    open(args.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "rows":
        rows(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] in ("report", "geom-summary"):
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--runs")
        ap.add_argument("--sets", nargs="*", default=["4dd_dev", "cape_dev"])
        ap.add_argument("--dir")
        ap.add_argument("--out", required=True)
        ar = ap.parse_args()
        (report if ar.cmd == "report" else geom_summary)(ar)
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd", choices=["geom"])
        ap.add_argument("--data", required=True)
        ap.add_argument("--econ", required=True)
        ap.add_argument("--pairs", required=True)
        ap.add_argument("--smplx", required=True)
        ap.add_argument("--out", required=True)
        ap.add_argument("--people", nargs="*")
        ap.add_argument("--max_targets", type=int, default=3)
        geom(ap.parse_args())

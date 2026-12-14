"""Matched contact experiment on 4D-DRESS: every contact rule on the same cleared shell of each take.

Candidates are the faces of the prepared source shell (body hands, smoothing, subdivision of the default, before
any contact handling) whose corners carry exactly two kinematic groups and lie within the 5 cm gate of the body:
every rule compared here can only cut among them. Each candidate is labelled from the 4D-DRESS capture itself,
by whether real surface persists between the two body parts once they move apart:

  * its centroid c is taken to the scan frame (the source alignment of eval_4ddress) and carried to each target
    frame twice, rigidly with the closest face of group a and of group b of the registered SMPL-X (y_a, y_b);
  * in the target frame where |y_a - y_b| is largest (at least SEP_MIN), the scan is probed at 1/4, 1/2 and 3/4
    of the segment y_a y_b: INTACT when all three lie within TAU_IN of the scan (cloth or skin still spans the
    gap: skirts, dresses, natural joints), FALSE bridge when the midpoint is more than TAU_OUT from it (the parts
    separated in reality, so the shell bridged them only in the reconstruction), otherwise unlabelled.

Per method: false bridges removed and intact connections damaged (a candidate counts as removed when the face is
missing from the method's mesh), wrong-side attachment of the source vertices within NEAR of a labelled
candidate (dominant group of the weights against the group whose carried position lies on the target scan,
when the two differ by more than 1 cm and are 4 cm apart), and at every target frame local stretch, local P2S
and area penetration (with the share on caps) near the candidates, plus the whole-mesh scores of eval_4ddress.

    python scripts/contact_bench.py --data <DD>/data --econ <DD>/ref/econ --pairs <DD>/pairs.json \
        --smplx <models> --out <dir> --names <take> ...

Run from the ECON root, like eval_4ddress. One json per take; finished takes are skipped.
"""
import argparse
import json
import os
import os.path as osp
import sys
import time
from dataclasses import replace

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), ".."))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_4ddress import apply, gt_meshes, gt_pose, icp, similarity, take_dir  # noqa: E402
from eval_wild import scores  # noqa: E402
from weight_checks import check  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import closest_on_mesh, face_frames, signed_distance  # noqa: E402
from repose.metrics import chamfer_p2s, points_at, surface_samples  # noqa: E402
from repose.pipeline import PRESETS, PRESETS_R26A, _source_stage, repose  # noqa: E402
from repose.skinning import body_face_groups, joint_to_group  # noqa: E402

TAU_D = 0.05                        # candidates lie within the gate of the body (m)
TAU_IN, TAU_OUT, SEP_MIN = 0.02, 0.03, 0.08   # label thresholds (m), fixed before any run
NEAR = 0.05                         # neighbourhood of the labelled candidates for the local metrics (m)
METHODS = {"ours": PRESETS["ours"], **PRESETS_R26A,
           "ours_r26a_full_t2": replace(PRESETS_R26A["ours_r26a_full"], tau_near=0.02),
           "ours_r26a_full_t4": replace(PRESETS_R26A["ours_r26a_full"], tau_near=0.04)}


def carry(P, groups, Vs, Vt, Fb, grp_f):
    """Points P near the source body Vs carried to the target body Vt rigidly with the closest face of the given group
    (closest point plus offset in that face's frame)."""
    out = np.zeros_like(P)
    Rs, Rt = face_frames(Vs, Fb), face_frames(Vt, Fb)
    for gi in np.unique(groups):
        idx, faces = groups == gi, np.where(grp_f == gi)[0]
        _, f, bary, C = closest_on_mesh(P[idx], Vs, Fb[faces])
        f = faces[f]
        o = np.einsum("nab,nb->na", Rs[f], P[idx] - C)
        out[idx] = np.einsum("nk,nka->na", bary, Vt[Fb[f]]) + np.einsum("nba,nb->na", Rt[f], o)
    return out


def face_keys(F, n):
    F = np.sort(np.asarray(F, np.int64), 1)
    return (F[:, 0] * n + F[:, 1]) * n + F[:, 2]


def bench(job, a):
    out = osp.join(a.out, f"{job['name']}.json")
    if osp.exists(out):
        return
    torch.set_num_threads(2)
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

    # the shared shell and its candidates
    s0 = _source_stage(X, F, src, W_body, METHODS["ours_r26a_none"])
    X0, F0, info0 = s0["X"], s0["F"], s0["info"]
    n0 = len(X0)
    g = info0["group"][F0]
    ga, gb = g.min(1), g.max(1)
    cand = (ga != gb) & ((g == ga[:, None]) | (g == gb[:, None])).all(1) & (info0["dist"][F0] < TAU_D).all(1)
    ci = np.where(cand)[0]
    cen = apply(T, X0[F0[ci]].mean(1))

    # labels from the capture
    frames = []
    for frame in job["targets"]:
        Vg, Fg, Bg = gt_meshes(seq, frame)
        pose, hands = gt_pose(seq, frame)
        pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
        if not hands:
            pose[25:] = src_pose[25:]
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        frames.append((frame, Vg, Fg, Bg, tgt, similarity(tgt.verts.numpy().astype(np.float64), Bg)))
    sep = np.zeros((len(frames), len(ci)))
    probe = np.zeros((len(frames), len(ci), 3))
    for k, (_, Vg, Fg, Bg, _, _) in enumerate(frames):
        ya, yb = carry(cen, ga[ci], Bs, Bg, Fb, grp_f), carry(cen, gb[ci], Bs, Bg, Fb, grp_f)
        sep[k] = np.linalg.norm(ya - yb, axis=1)
        q = np.concatenate([ya + t * (yb - ya) for t in (0.25, 0.5, 0.75)])
        probe[k] = closest_on_mesh(q, Vg, Fg)[0].reshape(3, -1).T
    best = sep.argmax(0)
    j = np.arange(len(ci))
    pb, sb = probe[best, j], sep[best, j]
    lab = np.zeros(len(ci), np.int64)
    lab[(sb >= SEP_MIN) & (pb.max(1) < TAU_IN)] = 1
    lab[(sb >= SEP_MIN) & (pb[:, 1] > TAU_OUT)] = -1
    pair = ga[ci] * 10 + gb[ci]
    res = {**{k: job[k] for k in ("name", "subject", "outfit", "take", "source")}, "split": a.split,
           "candidates": len(ci), "false": int((lab == -1).sum()), "intact": int((lab == 1).sum()),
           "pairs": {str(k): [int(((pair == k) & (lab == -1)).sum()), int(((pair == k) & (lab == 1)).sum())]
                     for k in np.unique(pair)}}

    # source vertices near labelled candidates, with their side from the capture
    L = lab != 0
    near_v = np.zeros(n0, bool)
    side = np.full(n0, -1)
    if L.any():
        d, nn = cKDTree(X0[F0[ci[L]]].mean(1)).query(X0)
        used = np.zeros(n0, bool)
        used[F0.ravel()] = True
        near_v = used & (d < NEAR)
        v = np.where(near_v)[0]
        cl = np.where(L)[0][nn[v]]
        Pv = apply(T, X0[v])
        for k, (_, Vg, Fg, Bg, _, _) in enumerate(frames):
            sel = best[cl] == k
            if not sel.any():
                continue
            xa = carry(Pv[sel], ga[ci[cl[sel]]], Bs, Bg, Fb, grp_f)
            xb = carry(Pv[sel], gb[ci[cl[sel]]], Bs, Bg, Fb, grp_f)
            da, db = closest_on_mesh(xa, Vg, Fg)[0], closest_on_mesh(xb, Vg, Fg)[0]
            ok = np.linalg.norm(xa - xb, axis=1) > 0.04
            s = np.where(ok & (da + 0.01 < db), ga[ci[cl[sel]]], np.where(ok & (db + 0.01 < da), gb[ci[cl[sel]]], -1))
            side[v[sel]] = s
    res["side_verts"] = int((side >= 0).sum())

    rows, methods = [], {}
    for name, cfg in METHODS.items():
        if a.methods and name not in a.methods:
            continue
        t0 = time.time()
        st = _source_stage(X, F, src, W_body, cfg)
        X2, F2, W2, info = st["X"], st["F"], st["W"], st["info"]
        assert np.allclose(X2[:n0], X0)
        nk = len(X2)
        gone = ~np.isin(face_keys(F0[ci], nk), face_keys(F2, nk))
        grp = joint_to_group()[np.asarray(W2).argmax(1)]
        sv = side[:n0] >= 0
        mres = {"false_removed": int((gone & (lab == -1)).sum()), "intact_removed": int((gone & (lab == 1)).sum()),
                "unlabelled_removed": int((gone & (lab == 0)).sum()), "removed_all": int(gone.sum()),
                "wrong_side": int((grp[:n0][sv] != side[sv]).sum()), "side_verts": int(sv.sum()),
                **check(X2, F2, W2, info.get("confident", np.ones(nk, bool)),
                        nonneg=cfg.contact and cfg.contact_rule != "r19"),
                "ambiguous": int(np.asarray(info.get("ambiguous", np.zeros(1))).sum()),
                "cap_verts": int(info["patch"].sum()) if "patch" in info else 0}
        # vertices of the output near a labelled candidate (caps included), by source position
        nm = np.zeros(nk, bool)
        if L.any():
            nm = cKDTree(X0[F0[ci[L]]].mean(1)).query(X2)[0] < NEAR
            nm &= np.isin(np.arange(nk), F2.ravel())
        cap_f = info["patch"][F2].any(1) if "patch" in info else np.zeros(len(F2), bool)
        for frame, Vg, Fg, Bg, tgt, Tt in frames:
            Y, Fy, ri = repose(X, F, src, tgt, W_body, cfg)
            Yt = apply(Tt, Y)
            row = {"frame": frame, "method": name, **scores(ri["X"], Y, Fy, src, tgt, ri["weights"]),
                   **chamfer_p2s(Yt, Fy, Vg, Fg)}
            E2 = np.unique(np.sort(np.concatenate([Fy[:, [0, 1]], Fy[:, [1, 2]], Fy[:, [2, 0]]]), 1), axis=0)
            e = E2[nm[E2].all(1)]
            if len(e):
                l0 = np.linalg.norm(ri["X"][e[:, 0]] - ri["X"][e[:, 1]], axis=1)
                l1 = np.linalg.norm(Y[e[:, 0]] - Y[e[:, 1]], axis=1)
                ok = l0 > 1e-9
                row["local_stretch"] = float(100 * np.abs(l1[ok] / l0[ok] - 1).mean())
                row["local_stretch_x2"] = float(100 * np.mean(l1[ok] / l0[ok] > 2))
                row["local_p2s"] = float(100 * closest_on_mesh(Yt[nm], Vg, Fg)[0].mean())
            fid, u, w = surface_samples(Y, Fy, 100000)
            pen = signed_distance(points_at(Y, Fy, fid, u, w), tgt.verts, tgt.faces)[0] < -0.002
            nf = nm[Fy[fid]].any(1)
            row.update(pen_area=float(100 * pen.mean()), pen_caps=float(100 * (pen & cap_f[fid]).mean()),
                       cap_area=float(100 * cap_f[fid].mean()),
                       pen_near=float(100 * (pen & nf).sum() / max(nf.sum(), 1)))
            rows.append(row)
        mres["time"] = time.time() - t0
        methods[name] = mres
        print(job["name"], name, {k: mres[k] for k in ("false_removed", "intact_removed", "wrong_side")}, flush=True)
    res["methods"], res["rows"] = methods, rows
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--econ", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--split", default="")
    ap.add_argument("--methods", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = {j["name"]: j for j in json.load(open(a.pairs))}
    for name in a.names:
        bench(jobs[name], a)
        print("done", name, flush=True)


if __name__ == "__main__":
    main()

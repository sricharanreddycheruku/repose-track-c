"""Where does the motion jitter come from? Jitter after each stage and for cloth-solve variants, and the
share of the acceleration on vertices whose refinement set or collision set changed between frames.

    cd <ECON>; python <repo>/scripts/diag_jitter.py --data <CAPE> --wild_econ <dir> --cape_econ <dir> \
        --smplx data/smpl_related/models --out <dir> --name <sequence>     (one sequence of eval_motion.JOBS)
    (make_tables.py --jitter_diag <dir> writes the table)

The refinement is the one in repose.deform.resolve_penetration, repeated here to record its sets.
"""
import argparse
import json
import os.path as osp
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

R_ = osp.dirname(osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, R_)
sys.path.insert(0, osp.join(R_, "scripts"))
from eval_cape import frames_of, load_frame, smpl_pose_to_smplx  # noqa
from eval_motion import JOBS, Local  # noqa
from repose import body as B  # noqa
from repose import econ_io as E  # noqa
from repose import pipeline as P  # noqa
from repose.geometry import as_np, closest_on_mesh, signed_distance, uniform_laplacian, vertex_normals  # noqa
from repose.physics import Cloth, solve  # noqa

REC = {}


def rec_resolve(Y, F, body_tgt, margin, lam=1.0, iters=20, eps=0.002, mu=0.1, max_push=0.03):
    Y0 = as_np(Y).copy()
    REC["S"] = Y0.copy()
    Yc = Y0.copy()
    L, _ = uniform_laplacian(len(Y0), F)
    LtL = (L.T @ L).tocsc()
    floor = np.minimum(margin, eps)
    V_b, F_b = as_np(body_tgt.verts), body_tgt.faces
    vn_b = vertex_normals(V_b, F_b)
    active = np.zeros(len(Y0), bool)
    stuck = np.zeros(len(Y0), bool)
    target = Y0.copy()
    budget = None
    nit = 0
    for _ in range(iters):
        s, fid, _ = signed_distance(Yc, V_b, F_b)
        if budget is None:
            budget = (floor - s).clip(0) + max_push
        stuck |= np.linalg.norm(Yc - Y0, axis=1) > budget
        active &= ~stuck
        target[stuck] = Y0[stuck]
        viol = (s < floor - 1e-5) & ~stuck
        if not viol.any():
            break
        nit += 1
        _, _, bary, _ = closest_on_mesh(Yc[viol], V_b, F_b)
        n = np.einsum("nk,nka->na", bary, vn_b[F_b[fid[viol]]])
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
        held = active & ~viol
        target[held] = Yc[held]
        target[viol] = Yc[viol] + (floor[viol] - s[viol])[:, None] * n
        active |= viol
        w = np.where(active, 1.0, mu)
        slv = spla.factorized((sp.diags(w) + lam * LtL).tocsc())
        rhs = w[:, None] * target + lam * (LtL @ Y0)
        Yc = np.stack([slv(rhs[:, k]) for k in range(3)], 1)
    REC["active"], REC["stuck"], REC["nit"] = active.copy(), stuck.copy(), nit
    return Yc


P.resolve_penetration = rec_resolve

# name: (k_t multiple of phys_near, iters, prediction base: pre | S | none, warm)
VARIANTS = {
    "cold15": (0, 15, None, False),
    "warm15": (0, 15, None, True),
    "t1": (1, 15, "pre", True),
    "t3": (3, 15, "pre", True),
    "t10": (10, 15, "pre", True),
    "t1_it40": (1, 40, "pre", True),
    "cold60": (0, 60, None, False),
    "s_t1": (1, 15, "S", True),
    "s_t3": (3, 15, "S", True),
}


def run(job, a):
    kind, name, msub, mtake = job
    torch.set_num_threads(2)
    econ = a.wild_econ if kind == "wild" else a.cape_econ
    X, F, p = E.load_reconstruction(osp.join(econ, "obj"), name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W_body = m.lbs_weights.numpy()
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    frames = frames_of(a.data, msub, mtake)[::2][:a.max_frames]
    cfg = P.PRESETS["ours"]
    loc, cloth = None, None
    hist = {}
    prev = {}
    sets = []
    out = {k: [] for k in ["S", "pre"] + list(VARIANTS)}
    attr = {k: {"flip_ref": [], "stable": [], "flip_col": [], "n_flip_ref": [], "n_flip_col": []} for k in out}
    for fi, frame in enumerate(frames):
        d = load_frame(a.data, msub, mtake, frame)
        pose = smpl_pose_to_smplx(torch.tensor(d["pose"], dtype=torch.float32).reshape(24, 3), src_pose)
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        Xs, Ypre, F2, info, W, R, margin, _, _ = P._prepare(X, F, src, tgt, W_body, cfg)
        S = REC["S"]
        if loc is None:
            loc, cloth = Local(Xs, src), Cloth(Xs, F2)
        alpha = info["alpha"]
        Rb = np.einsum("nj,jab->nab", W, R)[:, :3, :3]
        floor = np.minimum(margin, cfg.phys_margin)
        res = {"S": S, "pre": Ypre}
        col = {}
        for v, (kt, it, base, warm) in VARIANTS.items():
            y0 = y_t = None
            pv = prev.get(v)
            if pv is not None and warm:
                y0 = pv["Y"]
                if kt > 0:
                    b_now = Ypre if base == "pre" else S
                    y_t = y0 = b_now + np.einsum("nab,ncb,nc->na", Rb, pv["R"], pv["Y"] - pv[base])
            Y = solve(cloth, Ypre, alpha, tgt, floor, R=Rb, y0=y0, iters=it, k_b=cfg.phys_bend,
                      k_near=cfg.phys_near, collide=True, gated=True,
                      k_t=kt * cfg.phys_near if y_t is not None else 0.0, y_t=y_t)
            prev[v] = {"Y": Y, "pre": Ypre, "S": S, "R": Rb}
            res[v] = Y
            sd = signed_distance(Y, tgt.verts, tgt.faces)[0]
            col[v] = sd < 0.004
        sets.append({"ref": REC["active"] | REC["stuck"], "col": col})
        sets = sets[-3:]
        for k, Y in res.items():
            hist.setdefault(k, []).append(loc(Y, tgt))
            hist[k] = hist[k][-3:]
            if len(hist[k]) == 3:
                acc = 100 * np.linalg.norm(hist[k][0] - 2 * hist[k][1] + hist[k][2], axis=1)
                out[k].append(float(acc.mean()))
                fr = (sets[0]["ref"] != sets[1]["ref"]) | (sets[1]["ref"] != sets[2]["ref"])
                ck = k if k in VARIANTS else "cold15"
                fc = (sets[0]["col"][ck] != sets[1]["col"][ck]) | (sets[1]["col"][ck] != sets[2]["col"][ck])
                A = attr[k]
                A["flip_ref"].append(float(acc[fr].sum()))
                A["flip_col"].append(float(acc[fc & ~fr].sum()))
                A["stable"].append(float(acc[~fr & ~fc].sum()))
                A["n_flip_ref"].append(int(fr.sum()))
                A["n_flip_col"].append(int((fc & ~fr).sum()))
        if fi % 10 == 0:
            print(name, fi, flush=True)
    n = len(Xs)
    json.dump({"name": name, "n": n, "jitter": out, "attr": attr}, open(osp.join(a.out, name + ".json"), "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--wild_econ", required=True)
    ap.add_argument("--cape_econ", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_frames", type=int, default=80)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    run(next(j for j in JOBS if j[1] == a.name), a)

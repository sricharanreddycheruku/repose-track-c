"""Body error of SMPL-X fits against the CAPE ground-truth SMPL body of the source frame.

For every sequence and every fit folder (``<dir>/obj/<name>_smpl_00.npy`` as written by ECON or by
refine_body.py) the fitted SMPL-X body is converted to SMPL topology (ECON's smplx_to_smpl matrix),
aligned to the ground-truth body with the similarity transform that minimises the vertex error
(Procrustes with scale, since the image fixes neither depth nor absolute scale), and scored with

    PA-PVE   = mean_i | s R v_i + t - v*_i |                 (cm, 6890 vertices)
    PA-MPJPE = mean_j | s R J_j + t - J*_j |                 (cm, 24 SMPL joints regressed from both bodies)

With --repose PRESET the clothed reconstruction of every fit (<dir>/obj/<name>_0_full.obj) is also re-posed to the pair's target frames and
scored against ONE common reference, the ground-truth CAPE body and clothed registration (same metric frame for every fit): re-posed
Chamfer / P2S, area and vertex penetration of the re-posed cloth inside the ground-truth body (``*_gt``) next to the fit's own body
(``*_own``), the source reconstruction inside the ground-truth source body, and the shape drift against the fit tagged ``--ref``
(coefficient distance |beta - beta_ref| over the first 10 betas, and the PA-PVE between the two fitted bodies).

Run with the econ environment active:
    python scripts/eval_bodyfit.py --data <dir with cape_release> --smplx <ECON>/data/smpl_related/models \
        --pairs results/cape_pairs.json --fits old=<dir> init=<dir> full=<dir> --out results/bodyfit/body_error_cape.json
"""
import argparse
import json
import os.path as osp
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_4ddress import apply, similarity  # noqa: E402
from eval_cape import GroundTruth  # noqa: E402
from repose import econ_io as E  # noqa: E402


def reposed(d, name, job, p, m, src_body, to_smpl, gt, preset, T0, Bs):
    """Re-pose the fit's reconstruction to the pair's targets; score on the ground-truth body and registration."""
    from types import SimpleNamespace as NS
    from eval_cape import smpl_pose_to_smplx
    from repose import body as B
    from repose.geometry import signed_distance
    from repose.metrics import chamfer_p2s, penetration_rate
    from repose.pipeline import PRESETS, repose
    cfg = PRESETS[preset]
    X, F, _ = E.load_reconstruction(osp.join(d, "obj"), name)
    W = m.lbs_weights.numpy()
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    ref_src = NS(verts=Bs, faces=gt.faces)
    out = {"src_in_gt_vtx": 100 * float(np.mean(signed_distance(apply(T0, X), Bs, gt.faces)[0] < -0.002)),
           "src_in_gt_area": 100 * penetration_rate(apply(T0, X), F, ref_src),
           "src_in_own_area": 100 * penetration_rate(X, F, src_body)}
    acc = {}
    for frame in job["targets"]:
        Bg, Vg, gt_pose = gt(job["take"], frame)
        pose = smpl_pose_to_smplx(gt_pose, src_pose)
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        T = similarity(to_smpl @ tgt.verts.numpy().astype(np.float64), Bg)
        Y, F2, _ = repose(X, F, src_body, tgt, W, cfg)
        Yg = apply(T, Y)
        cp = chamfer_p2s(Yg, F2, Vg, gt.faces)
        row = {"chamfer_cm": cp["chamfer"], "p2s_cm": cp["p2s"],
               "gtcloth_in_gt_area": 100 * penetration_rate(Vg, gt.faces, NS(verts=Bg, faces=gt.faces)),
               "pen_gt_area": 100 * penetration_rate(Yg, F2, NS(verts=Bg, faces=gt.faces)),
               "pen_gt_vtx": 100 * float(np.mean(signed_distance(Yg, Bg, gt.faces)[0] < -0.002)),
               "pen_own_area": 100 * penetration_rate(Y, F2, tgt),
               "pen_own_vtx": 100 * float(np.mean(signed_distance(Y, tgt.verts, tgt.faces)[0] < -0.002))}
        for k, v in row.items():
            acc.setdefault(k, []).append(float(v))
    out.update({k: float(np.mean(v)) for k, v in acc.items()})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--fits", nargs="+", required=True, help="tag=<folder containing obj/>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repose", default="", help="preset: also re-pose every fit's reconstruction and score it on the common reference")
    ap.add_argument("--ref", default="init", help="tag of the fit the drift is measured against")
    ap.add_argument("--names", default="", help="comma-separated subset of pair names")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th pair from k")
    a = ap.parse_args()
    fits = dict(f.split("=", 1) for f in a.fits)
    with open(osp.join(a.smplx, "..", "smpl_data", "smplx_to_smpl.pkl"), "rb") as f:
        to_smpl = np.asarray(pickle.load(f)["matrix"], np.float64)
    gts, rows = {}, []
    k, n = map(int, a.shard.split("/"))
    keep = set(filter(None, a.names.split(",")))
    jobs = [j for i, j in enumerate(json.load(open(a.pairs))) if i % n == k and (not keep or j["name"] in keep)]
    for job in jobs:
        name = job["name"]
        gt = gts.setdefault(job["subject"], GroundTruth(a.data, a.smplx, job["subject"]))
        Jr = gt.model.J_regressor.numpy().astype(np.float64)
        Bs, Vs, gt_src = gt(job["take"], job["source"])
        row = {"name": name, "subject": job["subject"], "outfit": job["outfit"], "take": job["take"]}
        refV = refb = None
        if a.ref in fits and osp.exists(osp.join(fits[a.ref], "obj", f"{name}_smpl_00.npy")):
            pr = E.load_params(osp.join(fits[a.ref], "obj"), name)
            refb = pr["betas"].reshape(-1)[:10]
            refV = to_smpl @ E.source_body(E.model_for(pr, a.smplx), pr).verts.numpy().astype(np.float64)
        for tag, d in fits.items():
            path = osp.join(d, "obj", f"{name}_smpl_00.npy")
            if not osp.exists(path):
                continue
            p = E.load_params(osp.join(d, "obj"), name)
            m = E.model_for(p, a.smplx)
            src_body = E.source_body(m, p)
            V = to_smpl @ src_body.verts.numpy().astype(np.float64)
            T = similarity(V, Bs)
            Va = apply(T, V)
            Ja, Jg = Jr @ Va, Jr @ Bs
            row[tag] = {"pa_pve_cm": float(100 * np.linalg.norm(Va - Bs, axis=1).mean()),
                        "pa_mpjpe_cm": float(100 * np.linalg.norm(Ja - Jg, axis=1).mean()),
                        "scale": float(T[0])}
            if refV is not None:
                Tr = similarity(V, refV)
                row[tag]["drift_pve_cm"] = float(100 * np.linalg.norm(apply(Tr, V) - refV, axis=1).mean())
                row[tag]["drift_beta"] = float(np.linalg.norm(p["betas"].reshape(-1)[:10] - refb))
            if a.repose and osp.exists(osp.join(d, "obj", f"{name}_0_full.obj")):
                row[tag].update(reposed(d, name, job, p, m, src_body, to_smpl, gt, a.repose, T, Bs))
        rows.append(row)
        print(name, {k: round(v["pa_pve_cm"], 2) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

"""Decoupled body (R28D): re-pose the cur fit's reconstruction with an anatomical skeleton and a clothing proxy layer.

Every row re-poses the same clothed mesh (ECON's reconstruction from the shape-free fit ``--cur``) with ours_e1k.
Rows: cur (the default: the cur body plays every role); A0 (the init body plays every role); K1 hmr_cur (init skeleton,
proxy layer grown to the cur body); K2 F_cur (shape-frozen fit as skeleton, same layer); K3 hmr_cloth (init skeleton,
layer grown to the reconstructed cloth less 5 mm). Scored on one common reference: the ground-truth body and clothed
surface of the target frame, after the similarity fitted on the row's own target body. One json per item.
An anatomical body is first placed rigidly on the cur body (orthographic fits leave the depth free).

Run from the ECON root with the econ environment active (``--normals`` needs a GPU):
    python <repo>/scripts/eval_decoupled.py --set cape --data <dir with cape_release> --smplx data/smpl_related/models \
        --pairs <pairs.json> --name <item> --cur <fit dir> --init <fit dir> --F <fit dir> --out <dir>
"""
import argparse
import json
import os
import os.path as osp
import pickle
import sys
from types import SimpleNamespace as NS

import numpy as np
import torch
import trimesh

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_4ddress import apply, gt_meshes, gt_pose, similarity, take_dir  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import signed_distance  # noqa: E402
from repose.metrics import chamfer_p2s, normal_error, penetration_rate  # noqa: E402
from repose.pipeline import PRESETS, PRESETS_R28D, proxy_body, proxy_layer, repose  # noqa: E402

GAP_CLOTH, H_MAX = 0.005, 0.10
ROWS = {"cur": ("cur", None), "A0": ("init", None), "K1": ("init", "cur"), "K2": ("F", "cur"), "K3": ("init", "cloth")}


def to_econ(V, p):
    """Inverse of econ_io.to_body_frame: the fit's body frame to ECON's crop frame."""
    return (np.asarray(V, np.float64) + p["transl"].reshape(3)) * float(p["scale"].reshape(-1)[0]) * E.FLIP


def rigid(A, B_):
    """R, t minimising |R A + t - B| over corresponding rows (Umeyama without scale)."""
    _, R, _ = similarity(A, B_)
    return R, B_.mean(0) - R @ A.mean(0)


def fit(d, name, smplx_dir):
    p = E.load_params(osp.join(d, "obj"), name)
    m = E.model_for(p, smplx_dir)
    return NS(p=p, m=m, src=E.source_body(m, p), W=m.lbs_weights.numpy(), pose=B.full_pose_from_params(p).reshape(55, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["cape", "4dd"], required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--cur", required=True, help="fit folder (obj/) of the shape-free fit with its ECON reconstruction")
    ap.add_argument("--init", required=True, help="fit folder of the unrefined Multi-HMR body (only *_smpl_00.npy used)")
    ap.add_argument("--F", required=True, help="fit folder of the shape-frozen fit (only *_smpl_00.npy used)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--normals", action="store_true")
    a = ap.parse_args()
    out = osp.join(a.out, a.name + ".json")
    if osp.exists(out):
        return
    torch.set_num_threads(2)
    job = next(j for j in json.load(open(a.pairs)) if j["name"] == a.name)
    fits = {"cur": fit(a.cur, a.name, a.smplx), "init": fit(a.init, a.name, a.smplx), "F": fit(a.F, a.name, a.smplx)}
    mesh = trimesh.load(osp.join(a.cur, "obj", f"{a.name}_0_full.obj"), process=False)
    Xe, Fx = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    cur_e = to_econ(fits["cur"].src.verts.numpy(), fits["cur"].p)
    render = None
    if a.normals:
        sys.path.insert(0, ".")
        from lib.common.render import Render
        render = Render(size=512, device=torch.device("cuda:0"))

    if a.set == "cape":
        from eval_cape import GroundTruth, smpl_pose_to_smplx
        with open(osp.join(a.smplx, "..", "smpl_data", "smplx_to_smpl.pkl"), "rb") as f:
            to_gt = np.asarray(pickle.load(f)["matrix"], np.float64)
        gt = GroundTruth(a.data, a.smplx, job["subject"])
        gfaces = gt.faces

        def frame(fr, src_pose):
            Bg, Vg, gp = gt(job["take"], fr)
            return Bg, Vg, gfaces, smpl_pose_to_smplx(gp, src_pose)
        Bs = gt(job["take"], job["source"])[0]
    else:
        to_gt = None
        seq = take_dir(a.data, job["subject"], job["outfit"], job["take"])
        gfaces = fits["cur"].src.faces

        def frame(fr, src_pose):
            Vg, Fg, Bg = gt_meshes(seq, fr)
            pose, hands = gt_pose(seq, fr)
            pose = torch.as_tensor(pose, dtype=torch.float32).reshape(55, 3).clone()
            pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
            if not hands:
                pose[25:] = src_pose[25:]
            return Bg, Vg, Fg, pose
        Bs = gt_meshes(seq, job["source"])[2]
    gt_v = (lambda V: to_gt @ V) if to_gt is not None else (lambda V: V)

    res = {"name": a.name, "set": a.set, "rows": {}}
    for row in a.rows.split(","):
        body, layer = ROWS[row]
        f = fits[body]
        V = f.src.verts.numpy().astype(np.float64)
        Va = gt_v(V)
        T = similarity(Va, Bs)
        r = {"body": body, "layer": layer, "pa_pve_cm": float(100 * np.linalg.norm(apply(T, Va) - Bs, axis=1).mean())}
        X, Sc = E.to_body_frame(Xe, f.p), E.to_body_frame(cur_e, f.p)
        if body != "cur":                       # place A on the body the cloth was reconstructed around (depth is unobserved)
            R, t = rigid(V, Sc)
            X, Sc = (X - t) @ R, (Sc - t) @ R
            r["reg_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
            r["reg_cm"] = float(100 * np.linalg.norm(t + R @ V.mean(0) - V.mean(0)))
        h = None
        if layer == "cur":
            h = proxy_layer(V, f.src.faces, Sc, f.src.faces, h_max=H_MAX)
        elif layer == "cloth":
            h = proxy_layer(V, f.src.faces, X, Fx, gap=GAP_CLOTH, h_max=H_MAX)
        if h is not None:
            used = np.unique(f.src.faces)
            r["layer_mean_cm"], r["layer_p95_cm"] = float(100 * h[used].mean()), float(100 * np.percentile(h[used], 95))
        cfg = PRESETS["ours_e1k"] if h is None else PRESETS_R28D["ours_r28_proxy"]
        acc = {}
        for fr in job["targets"]:
            Bg, Vg, Fg, pose = frame(fr, f.pose)
            tgt = B.forward(f.m, f.p["betas"], pose, expression=f.p["expression"])
            Y, F2, _ = repose(X, Fx, f.src, tgt, f.W, cfg, proxy_h=h)
            Tt = similarity(gt_v(tgt.verts.numpy().astype(np.float64)), Bg)
            Yg = apply(Tt, Y)
            cp = chamfer_p2s(Yg, F2, Vg, Fg)
            gb = NS(verts=Bg, faces=gfaces)
            m = {"chamfer_cm": cp["chamfer"], "p2s_cm": cp["p2s"],
                 "pen_gt_area": 100 * penetration_rate(Yg, F2, gb),
                 "pen_gt_vtx": 100 * float(np.mean(signed_distance(Yg, Bg, gfaces)[0] < -0.002)),
                 "pen_anat_area": 100 * penetration_rate(Y, F2, tgt)}
            if h is not None:
                m["pen_proxy_area"] = 100 * penetration_rate(Y, F2, proxy_body(tgt, h))
            if render is not None:
                m["normal"] = normal_error(Yg, F2, Vg, Fg, render)
            for k, v in m.items():
                acc.setdefault(k, []).append(float(v))
        r.update({k: float(np.mean(v)) for k, v in acc.items()})
        res["rows"][row] = r
        print(a.name, row, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh, indent=1)
    os.replace(out + ".tmp", out)


if __name__ == "__main__":
    main()

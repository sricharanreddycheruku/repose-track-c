"""Held-object detection on every source reconstruction, and the effect of the rigid hold.

For each source the script counts the components find_held accepts with all rules, without the
reach rule (min_reach) and without the elongation rule (min_elong). Where an object is found it re-poses the subject to the in-the-wild motion
frames with `full` and `full_rigid` and measures, on the object's vertices only, the edge stretch,
the RMS residual of a rigid (Procrustes) fit to the source object and the vertex penetration.

    python scripts/check_held.py --smplx <ECON>/data/smpl_related/models --motion <rasputin_smplx.pkl> \
        --econ wild=<wild econ> cape=<cape econ> 4ddress=<4ddress econ> --out results/held.json
"""
import argparse
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

sys.path.insert(0, osp.join(osp.dirname(osp.abspath(__file__)), ".."))
from eval_wild import motion_poses  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import signed_distance, subdivide  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402
from repose.skinning import find_held, skin  # noqa: E402


def object_metrics(Xs, Y, F, mask, tgt):
    e = F[mask[F].all(1)][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    l0 = np.linalg.norm(Xs[e[:, 0]] - Xs[e[:, 1]], axis=1)
    l1 = np.linalg.norm(Y[e[:, 0]] - Y[e[:, 1]], axis=1)
    A, B_ = Xs[mask] - Xs[mask].mean(0), Y[mask] - Y[mask].mean(0)
    U, _, Vt = np.linalg.svd(B_.T @ A)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return {"stretch": float(100 * np.mean(np.abs(l1 / np.maximum(l0, 1e-9) - 1))),
            "rigid_rms_cm": float(100 * np.sqrt(((A @ R.T - B_) ** 2).sum(1).mean())),
            "penetration_vtx": float(100 * np.mean(signed_distance(Y[mask], tgt.verts, tgt.faces)[0] < -0.002))}


def check(name, econ, a, frames, poses):
    X, F, p = E.load_reconstruction(osp.join(econ, "obj"), name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    Xd, Fd, _ = subdivide(X, F, PRESETS["full"].max_edge)
    Xd, Fd, _, info = skin(Xd, Fd, src, W, contact=True)
    res = {"name": name, "found_no_reach": 0, "found_no_elong": 0, "found": 0}
    if "dist" in info:                                   # same condition as the pipeline
        res.update(found_no_reach=len(find_held(Xd, Fd, info, src.verts, W, min_reach=0.0)),
                   found_no_elong=len(find_held(Xd, Fd, info, src.verts, W, min_elong=0.0)),
                   found=len(find_held(Xd, Fd, info, src.verts, W)))
    if res["found"]:
        src_pose = E.B.full_pose_from_params(p).reshape(55, 3)
        rows = []
        for f, pose in zip(frames, poses):
            pose = pose.clone()
            pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
            tgt = E.B.forward(m, p["betas"], pose, expression=p["expression"])
            Yr, Fr, ir = repose(X, F, src, tgt, W, PRESETS["full_rigid"])
            Yf, _, i_f = repose(X, F, src, tgt, W, PRESETS["full"])
            mask = ir["hold"] >= 1.0
            rows.append({"frame": int(f), "verts": int(mask.sum()),
                         "full": object_metrics(i_f["X"], Yf, Fr, mask, tgt),
                         "full_rigid": object_metrics(ir["X"], Yr, Fr, mask, tgt)})
        res["frames"] = rows
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--econ", nargs="+", required=True, metavar="SET=DIR")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--out", default="results/held.json")
    a = ap.parse_args()
    torch.set_num_threads(4)
    frames, poses = motion_poses(a.motion, a.frames)
    out = {}
    for spec in a.econ:
        tag, econ = spec.split("=", 1)
        names = sorted(f[:-len("_0_full.obj")] for f in os.listdir(osp.join(econ, "obj")) if f.endswith("_0_full.obj"))
        out[tag] = [check(n, econ, a, frames, poses) for n in names]
        print(tag, len(names), "sources; found without reach rule:", sum(r["found_no_reach"] > 0 for r in out[tag]),
              "without elongation rule:", sum(r["found_no_elong"] > 0 for r in out[tag]),
              "with all rules:", sum(r["found"] > 0 for r in out[tag]), flush=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

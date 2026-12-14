"""Post-hoc split of the wild full-surface area penetration M1 of ours_e1k by region (report only).

Labels every penetrating sample of the metric (100k area-uniform samples, deeper than 2 mm, same seed as
metrics.penetration_split) into: buried_self (the target body intersects itself there), then among the rest
head_front (head joints, front half of the head frame), head_back, neck, hands, cloth. The parts add up to M1.

    python scripts/diag_m1_split.py --econ <out>/econ --motion <rasputin_smplx.pkl> --smplx <models> \
        --out results/diag_m1 --name <subject>            frames of eval_wild, re-posed with ours_e1k
    python scripts/diag_m1_split.py ... --source --name <subject>
        the ECON source mesh (raw, and after the input processing of ours_e1k) against its own source body, no re-posing

Without --name every subject runs in turn (or --names a b c).
"""
import argparse
import json
import os
import os.path as osp
import sys
from glob import glob

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_wild import motion_poses  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import as_np, signed_distance  # noqa: E402
from repose.metrics import points_at, surface_samples  # noqa: E402
from repose.pipeline import HEAD_JOINTS, PRESETS, repose  # noqa: E402
from repose.skinning import HANDS  # noqa: E402

HAND = [j for J in HANDS.values() for j in J]


def split(Y, F, joint, body, eps=0.002, n=100000, probe=0.003):
    """Area percentages of the penetrating samples by category; joint = skinning joint of every vertex of Y."""
    F = np.asarray(F)
    fid, u, v = surface_samples(Y, F, n)
    P = points_at(Y, F, fid, u, v)
    Vb, Fb = as_np(body.verts), np.asarray(body.faces)
    s, bf, C = signed_distance(P, Vb, Fb)
    pen = s < -eps
    buried = np.zeros(n, bool)
    if pen.any():
        t = Vb[Fb[bf[pen]]]
        nb = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
        buried[np.flatnonzero(pen)[signed_distance(C[pen] + probe * nb, Vb, Fb)[0] < 0]] = True
    j = np.asarray(joint)[F[fid, 0]]
    G = as_np(body.G)
    loc = np.einsum("ba,nb->na", G[15, :3, :3], P - G[15, :3, 3])      # head frame, the face is +z
    head = np.isin(j, HEAD_JOINTS)
    out = {"M1": 100 * pen.mean(), "buried_self": 100 * (pen & buried).mean()}
    rest = pen & ~buried
    for k, m in (("head_front", head & (loc[:, 2] > 0)), ("head_back", head & (loc[:, 2] <= 0)),
                 ("neck", j == 12), ("hands", np.isin(j, HAND))):
        out[k] = 100 * (rest & m).mean()
        rest = rest & ~m
    out["cloth"] = 100 * rest.mean()
    out["other"] = out["head_back"] + out["neck"]
    return {k: float(x) for k, x in out.items()}


def run(name, a):
    out = osp.join(a.out, f"{name}{'_source' if a.source else ''}.json")
    if osp.exists(out):
        return
    torch.set_num_threads(2)
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    cfg = PRESETS["ours_e1k"]
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    res = {"name": name}
    if a.source:
        Y, F2, info = repose(X, F, src, src, W, cfg)         # identity pose: only the input processing of ours_e1k matters
        raw_joint = W.argmax(1)[cKDTree(as_np(src.verts)).query(as_np(X))[1]]
        res["raw"] = split(X, F, raw_joint, src)
        res["e1k_input"] = split(info["X"], F2, np.asarray(info["weights"]).argmax(1), src)
    else:
        frames, poses = motion_poses(a.motion, a.frames)
        res["rows"] = []
        for f, pose in zip(frames, poses):
            pose = pose.clone()
            pose[0], pose[22:25] = src_pose[0], src_pose[22:25]      # as eval_wild
            tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
            Y, F2, info = repose(X, F, src, tgt, W, cfg)
            res["rows"].append({"frame": int(f), **split(Y, F2, np.asarray(info["weights"]).argmax(1), tgt)})
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--out", default="results/diag_m1")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--source", action="store_true")
    ap.add_argument("--name")
    ap.add_argument("--names", nargs="*")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    names = [a.name] if a.name else a.names or sorted(osp.basename(p)[:-len("_0_full.obj")]
                                                      for p in glob(osp.join(a.econ, "obj", "*_0_full.obj")))
    for n in names:
        run(n, a)
        print("done", n, flush=True)


if __name__ == "__main__":
    main()

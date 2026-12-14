"""Animate one ECON reconstruction with a SMPL-X motion: one re-posed mesh per frame.

    python scripts/animate.py --econ <out>/econ --name <image name> --motion <ECON>/examples/motions/rasputin_smplx.pkl \
        --smplx <ECON>/data/smpl_related/models --out results/anim/<image name> [--frames 30] [--method ours_ab3_f5]

The motion file holds per-frame (55, 3, 3) SMPL-X rotations under "pred_thetas" (the format of
ECON's example motions). The view direction, jaw and eyes of the reconstruction are kept.
"""
import argparse
import os
import os.path as osp
import sys

import numpy as np
import torch
import trimesh

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_wild import motion_poses  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True, help="ECON output folder containing obj/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--smplx", required=True, help="folder containing smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--method", default="ours_ab3_f5", choices=list(PRESETS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), a.name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    frames, poses = motion_poses(a.motion, a.frames)
    state = None
    for i, pose in enumerate(poses):
        pose = pose.clone()
        pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        Y, F2, info = repose(X, F, src, tgt, W, PRESETS[a.method], prev=state)
        state = info["state"]
        trimesh.Trimesh(Y, F2, process=False).export(osp.join(a.out, f"{i:04d}.obj"))
        trimesh.Trimesh(tgt.verts.numpy(), tgt.faces, process=False).export(osp.join(a.out, f"{i:04d}_body.obj"))
        print(f"frame {i + 1}/{len(poses)} (motion frame {frames[i]})", flush=True)


if __name__ == "__main__":
    main()

"""Post-hoc split of the in-the-wild area penetration of one preset into its parts.

Uses the samples of the metric (penetration_split, 100k area-uniform samples, < -2 mm) and labels
every penetrating sample by the first matching part:
  self   the target body intersects itself there (as in penetration_split);
  head   the face touches a head vertex, whose source penetration is kept by design;
  hand   the face touches a hand vertex;
  cap    the face touches a vertex of a cap closing a contact cut (info["patch"]);
  vertex a vertex of the face is itself deeper than 2 mm (released by the push budget or unresolved);
  dip    all three vertices are clear, the triangle dips into the body between them.
Also stored: the body region under each penetrating sample, its depth, and the total before the
cloth stage (the same preset without it).

    python scripts/diag_penetration.py --econ <out>/econ --motion <rasputin_smplx.pkl> \
        --smplx <models> --out results/diag_pen --method ours --pre full_clear_head
"""
import argparse
import json
import os
import os.path as osp
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_wild import motion_poses  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import as_np, signed_distance  # noqa: E402
from repose.metrics import penetration_rate, points_at, surface_samples  # noqa: E402
from repose.pipeline import HEAD_JOINTS, PRESETS, repose  # noqa: E402
from repose.skinning import HANDS  # noqa: E402

HAND_JOINTS = sorted(j for J in HANDS.values() for j in J)
PARTS = ["self", "head", "hand", "cap", "vertex", "dip"]
REGIONS = {"head": HEAD_JOINTS + [12], "hands": HAND_JOINTS, "arms": [16, 17, 18, 19],
           "legs": [1, 2, 4, 5, 7, 8, 10, 11], "torso": [0, 3, 6, 9, 13, 14]}
DEPTHS = [0.003, 0.005, 0.01]                        # bins: 2-3 mm, 3-5, 5-10, > 10


def split(Y, F, tgt, W, info, W_body, eps=0.002, n=100000, probe=0.003):
    fid, u, v = surface_samples(Y, F, n)
    P = points_at(Y, F, fid, u, v)
    Vb, Fb = as_np(tgt.verts), np.asarray(tgt.faces)
    s, bfid, C = signed_distance(P, Vb, Fb)
    pen = s < -eps
    out = {p: 0.0 for p in PARTS}
    out["total"] = 100 * float(pen.mean())
    if not pen.any():
        return out
    t = Vb[Fb[bfid[pen]]]
    nb = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
    buried = signed_distance(C[pen] + probe * nb, Vb, Fb)[0] < 0
    joint = W.argmax(1)
    tri = F[fid[pen]]
    sv = signed_distance(Y, Vb, Fb)[0]
    patch = info.get("patch", np.zeros(len(Y), bool))
    tests = [buried, np.isin(joint[tri], HEAD_JOINTS).any(1), np.isin(joint[tri], HAND_JOINTS).any(1),
             patch[tri].any(1), (sv[tri] < -eps).any(1), np.ones(len(tri), bool)]
    left = np.ones(len(tri), bool)
    for p, m in zip(PARTS, tests):
        out[p] = 100 * float((left & m).sum()) / n
        left &= ~m
    # body region under the non-self part, and depth of all of it
    bj = W_body[Fb[bfid[pen]]].sum(1).argmax(1)
    for r, J in REGIONS.items():
        out["region_" + r] = 100 * float((~buried & np.isin(bj, J)).sum()) / n
    d = -s[pen]
    edges = [eps] + DEPTHS + [np.inf]
    for lo, hi in zip(edges[:-1], edges[1:]):
        out[f"depth_{lo * 1000:g}"] = 100 * float(((d >= lo) & (d < hi)).sum()) / n
    return out


def evaluate_subject(name, a):
    torch.set_num_threads(2)
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    frames, poses = motion_poses(a.motion, a.frames)
    rows = []
    for f, pose in zip(frames, poses):
        pose = pose.clone()
        pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        row = {"frame": int(f)}
        if a.pre:
            Y, F2, _ = repose(X, F, src, tgt, W, PRESETS[a.pre])
            row["pre_total"] = 100 * penetration_rate(Y, F2, tgt)
        Y, F2, info = repose(X, F, src, tgt, W, PRESETS[a.method])
        row.update(split(as_np(Y), F2, tgt, info["weights"], info, W))
        rows.append(row)
    out = osp.join(a.out, f"{name}.json")
    with open(out + ".tmp", "w") as fh:
        json.dump({"name": name, "method": a.method, "rows": rows}, fh)
    os.replace(out + ".tmp", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--out", default="results/diag_pen")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--method", default="ours")
    ap.add_argument("--pre", default="full_clear_head", help="preset without the cloth stage ('' to skip)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--name")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.name:
        evaluate_subject(a.name, a)
        return
    names = sorted(osp.basename(p)[:-len("_0_full.obj")] for p in glob(osp.join(a.econ, "obj", "*_0_full.obj")))
    todo = [n for n in names if not osp.exists(osp.join(a.out, f"{n}.json"))]
    base = [sys.executable, osp.abspath(__file__), "--econ", a.econ, "--motion", a.motion, "--smplx", a.smplx,
            "--out", a.out, "--frames", str(a.frames), "--method", a.method, "--pre", a.pre]

    def run(n):
        r = subprocess.run(base + ["--name", n], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        return n, r.returncode, r.stderr.strip().splitlines()[-1:]

    with ThreadPoolExecutor(a.workers) as pool:
        for n, code, err in pool.map(run, todo):
            print("done" if code == 0 else f"FAILED {err}", n, flush=True)


if __name__ == "__main__":
    main()

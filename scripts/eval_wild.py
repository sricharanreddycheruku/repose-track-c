"""Track C without 3D ground truth: re-pose ECON reconstructions of in-the-wild images to
frames of a motion and measure penetration, volume change and edge stretch.

    python scripts/eval_wild.py --econ <out>/econ --motion <ECON>/examples/motions/rasputin_smplx.pkl \
        --smplx <ECON>/data/smpl_related/models --out results/wild

Each subject runs in its own process, so a crash in one is reported and does not stop the rest.
"""
import argparse
import json
import os
import os.path as osp
import subprocess
import sys
import time
from types import SimpleNamespace
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import signed_distance  # noqa: E402
from repose.metrics import (cloth_faces, edge_stretch, induced_penetration, penetration_cloth, penetration_rate,  # noqa: E402
                            cloth_vertices, penetration_split, volume_change)
from repose.pipeline import PRESETS, repose  # noqa: E402

BASELINES = ["econ_avatar", "econ_avatar_bodyJ"]
CLEAR = "econ_avatar_bodyJ_clear"     # bodyJ followed by the source-penetration step of ours (on request only)
AVH = "ours_avh"                     # ours on the avatarizer's surface with ECON's own head (on request only)


def motion_poses(path, n):
    th = np.asarray(np.load(path, allow_pickle=True)["pred_thetas"]).reshape(-1, 55, 3, 3)
    frames = np.linspace(0, len(th) - 1, n + 2)[1:-1].astype(int)
    return frames, [torch.tensor(Rotation.from_matrix(th[f]).as_rotvec(), dtype=torch.float32) for f in frames]


def scores(Xs, Y, F, src, tgt, W=None):
    """W: skin weights of Y's vertices (ours: info["weights"]; avatarizer baselines: their own lbs_weights),
    needed for the cloth penetration rate."""
    pen, pen_self = penetration_split(Y, F, tgt)
    inside = signed_distance(Y, tgt.verts, tgt.faces)[0] < -0.002
    out = {} if W is None else {"penetration_cloth": 100 * penetration_cloth(Y, F, tgt, cloth_faces(F, W)),
                                "penetration_cloth_vtx": 100 * float(np.mean(inside[cloth_vertices(W)]))}
    return {**out, "penetration": 100 * pen, "penetration_self": 100 * pen_self,
            "penetration_vtx": 100 * float(np.mean(inside)),
            "penetration_new": 100 * induced_penetration(Xs, Y, F, src, tgt),
            "volume": abs(volume_change(Xs, Y, F)),
            "stretch": edge_stretch(Xs, Y, F)}


def gt_scores(Y, F, Bg, Fb, W=None):
    """Penetration of Y into the ground-truth body (vertices Bg, faces Fb, same frame as Y), measured as in
    ``scores`` but against a body our method never saw. W (cloth rate) is given only for methods with skin weights."""
    body = SimpleNamespace(verts=Bg, faces=Fb)
    inside = signed_distance(Y, Bg, Fb)[0] < -0.002
    out = {} if W is None else {"gt_penetration_cloth": 100 * penetration_cloth(Y, F, body, cloth_faces(F, W)),
                                "gt_penetration_cloth_vtx": 100 * float(np.mean(inside[cloth_vertices(W)]))}
    return {"gt_penetration": 100 * penetration_rate(Y, F, body), **out,
            "gt_penetration_vtx": 100 * float(np.mean(inside))}


def evaluate_subject(name, a):
    out = osp.join(a.out, f"{name}.json")
    torch.set_num_threads(2)
    obj = osp.join(a.econ, "obj")
    X, F, p = E.load_reconstruction(obj, name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    cache = osp.join(a.econ, "cache", name)
    frames, poses = motion_poses(a.motion, a.frames)
    rows = []
    for f, pose in zip(frames, poses):
        pose = pose.clone()
        pose[0], pose[22:25] = src_pose[0], src_pose[22:25]     # keep view direction, jaw and eyes
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        if osp.exists(osp.join(cache, "econ.pt")):
            for tag, J in zip(BASELINES, [None, rest]):
                if a.methods and tag not in a.methods:
                    continue
                t = time.time()
                Va, Fa = E.avatarizer_repose(cache, src_pose, J)
                Ya, _ = E.avatarizer_repose(cache, pose, J)
                rows.append({"frame": int(f), "method": tag, "time": time.time() - t,
                             **scores(Va, Ya, Fa, src, tgt, E.avatarizer_weights(cache))})
                if tag == "econ_avatar_bodyJ" and CLEAR in (a.methods or []):
                    Wa = E.avatarizer_weights(cache)
                    Yc = E.clear_penetration(Va, Ya, Fa, Wa, src, tgt)
                    rows.append({"frame": int(f), "method": CLEAR, "time": time.time() - t,
                                 **scores(Va, Yc, Fa, src, tgt, Wa)})
        for k, cfg in PRESETS.items():
            if a.methods and k not in a.methods:
                continue
            t = time.time()
            Y, F2, info = repose(X, F, src, tgt, W, cfg)
            rows.append({"frame": int(f), "method": k, "time": time.time() - t,
                         **scores(info["X"], Y, F2, src, tgt, info["weights"])})
        if "ours_on_avatar" in (a.methods or []) and osp.exists(osp.join(cache, "econ.pt")):
            t = time.time()        # the body-joint avatarizer's surface at the source pose, re-posed by ours
            Va, Fa = E.avatarizer_repose(cache, src_pose, rest)
            Y, F2, info = repose(Va, Fa, src, tgt, W, PRESETS["ours"])
            rows.append({"frame": int(f), "method": "ours_on_avatar", "time": time.time() - t,
                         **scores(info["X"], Y, F2, src, tgt, info["weights"])})
        if AVH in (a.methods or []) and osp.exists(osp.join(cache, "econ.pt")):
            t = time.time()        # the avatarizer's surface with ECON's own head, re-posed by ours
            Va, Fa = E.head_hybrid(*E.avatarizer_repose(cache, src_pose, rest), X, F, src, W)
            Y, F2, info = repose(Va, Fa, src, tgt, W, PRESETS["ours"])
            rows.append({"frame": int(f), "method": AVH, "time": time.time() - t,
                         **scores(info["X"], Y, F2, src, tgt, info["weights"])})
    res = {"name": name, "source_penetration": 100 * penetration_rate(X, F, src), "rows": rows}
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


def run_one(name, a):
    cmd = [sys.executable, osp.abspath(__file__), "--econ", a.econ, "--motion", a.motion, "--smplx", a.smplx,
           "--out", a.out, "--frames", str(a.frames), "--name", name] + (["--methods", *a.methods] if a.methods else [])
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return name, r.returncode, r.stderr.strip().splitlines()[-1:] if r.returncode else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True, help="ECON output folder containing obj/ and cache/")
    ap.add_argument("--motion", required=True)
    ap.add_argument("--smplx", required=True, help="folder containing smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--out", default="results/wild")
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", help="evaluate only this subject (used internally)")
    ap.add_argument("--methods", nargs="*", help="subset of methods to evaluate (default: all)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.name:
        evaluate_subject(a.name, a)
        return
    names = sorted(osp.basename(p)[:-len("_0_full.obj")] for p in glob(osp.join(a.econ, "obj", "*_0_full.obj")))
    todo = [n for n in names if not osp.exists(osp.join(a.out, f"{n}.json"))]
    print(f"{len(names)} subjects, {len(todo)} to evaluate", flush=True)
    failed = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for name, code, err in pool.map(lambda n: run_one(n, a), todo):
            failed += code != 0
            print("done" if code == 0 else f"FAILED (exit {code}) {err}", name, flush=True)
    print(f"finished, {failed} failed", flush=True)
    if failed or not (names or glob(osp.join(a.out, "*.json"))):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

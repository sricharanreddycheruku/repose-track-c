"""Track C on 4D-DRESS: reconstruct from one frame, re-pose to other frames of the same take,
compare with the scans of those frames.

The source frame of each take is its first scan frame and the targets are spread evenly over
the rest of the take. Takes come from the 4D-DRESS single-view reconstruction benchmark.
Re-posed meshes live in ECON's body frame; each one is brought into the scan frame by the
similarity transform that maps the re-posed fitted body onto the ground-truth SMPL-X mesh of
the target frame (same topology, so this is a closed-form vertex Procrustes fit). The source
reconstruction is scored after refining that fit with trimmed ICP onto the scan, since its pose is
ECON's estimate rather than the ground truth.

1. pick frames and copy the source images (then run ECON + avatarizer on --images):
    python scripts/eval_4ddress.py prepare --data <4D-DRESS> --images <dir> --pairs results/4ddress_pairs.json
2. evaluate (from the ECON root when --normals is given):
    python <repo>/scripts/eval_4ddress.py eval --data <4D-DRESS> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --pairs <repo>/results/4ddress_pairs.json --out <repo>/results/4ddress
"""
import argparse
import json
import os
import os.path as osp
import pickle
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_wild import AVH, BASELINES, CLEAR, gt_scores, scores  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.metrics import chamfer_p2s, normal_error  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402

# 4D-DRESS single-view reconstruction benchmark: subject -> (inner takes, outer takes)
BENCHMARK = {
    "00122": (["Take5", "Take8"], ["Take11", "Take16"]), "00123": (["Take3", "Take5"], ["Take10", "Take11"]),
    "00127": (["Take8", "Take9"], ["Take16", "Take18"]), "00129": (["Take3", "Take5"], ["Take11", "Take13"]),
    "00134": (["Take5", "Take6"], ["Take12", "Take19"]), "00135": (["Take7", "Take10"], ["Take21", "Take24"]),
    "00136": (["Take8", "Take12"], ["Take19", "Take28"]), "00137": (["Take5", "Take7"], ["Take16", "Take19"]),
    "00140": (["Take6", "Take8"], ["Take19", "Take21"]), "00147": (["Take11", "Take12"], ["Take16", "Take19"]),
    "00148": (["Take6", "Take7"], ["Take16", "Take19"]), "00149": (["Take4", "Take12"], ["Take14", "Take24"]),
    "00151": (["Take4", "Take9"], ["Take15", "Take20"]), "00152": (["Take4", "Take8"], ["Take17", "Take18"]),
    "00154": (["Take5", "Take9"], ["Take20", "Take21"]), "00156": (["Take4", "Take8"], ["Take14", "Take19"]),
    "00160": (["Take6", "Take7"], ["Take17", "Take18"]), "00163": (["Take7", "Take10"], ["Take13", "Take15"]),
    "00167": (["Take7", "Take9"], ["Take12", "Take14"]), "00168": (["Take3", "Take7"], ["Take11", "Take16"]),
    "00169": (["Take3", "Take10"], ["Take17", "Take19"]), "00170": (["Take9", "Take11"], ["Take15", "Take24"]),
    "00174": (["Take6", "Take9"], ["Take13", "Take15"]), "00175": (["Take4", "Take9"], ["Take13", "Take20"]),
    "00176": (["Take3", "Take6"], ["Take11", "Take14"]), "00179": (["Take4", "Take8"], ["Take13", "Take15"]),
    "00180": (["Take3", "Take7"], ["Take14", "Take17"]), "00185": (["Take7", "Take8"], ["Take17", "Take18"]),
    "00187": (["Take4", "Take6"], ["Take10", "Take15"]), "00188": (["Take7", "Take8"], ["Take12", "Take18"]),
    "00190": (["Take2", "Take7"], ["Take14", "Take17"]), "00191": (["Take3", "Take6"], ["Take13", "Take19"]),
}
POSE_SIZES = {"global_orient": 3, "body_pose": 63, "jaw_pose": 3, "leye_pose": 3, "reye_pose": 3,
              "left_hand_pose": 45, "right_hand_pose": 45}


def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def take_dir(data, subj, outfit, take):
    return osp.join(data, subj, outfit, take)


def gt_pose(seq, frame):
    """(55, 3) axis-angle pose of the registered SMPL-X; missing or PCA hand poses become zeros."""
    p = load_pickle(osp.join(seq, "SMPLX", f"mesh-f{frame}_smplx.pkl"))
    p = {k: np.asarray(v) for k, v in p.items() if k in POSE_SIZES and np.size(v) == POSE_SIZES[k]}
    return B.full_pose_from_params(p), "left_hand_pose" in p


def gt_meshes(seq, frame):
    scan = load_pickle(osp.join(seq, "Meshes_pkl", f"mesh-f{frame}.pkl"))
    smplx = trimesh.load(osp.join(seq, "SMPLX", f"mesh-f{frame}_smplx.ply"), process=False)
    return (np.asarray(scan["vertices"], np.float64), np.asarray(scan["faces"], np.int64),
            np.asarray(smplx.vertices, np.float64))


def similarity(A, B_):
    """s, R, t minimising |s R A + t - B| over corresponding rows (Umeyama)."""
    ma, mb = A.mean(0), B_.mean(0)
    a, b = A - ma, B_ - mb
    U, S, Vt = np.linalg.svd(b.T @ a)
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = (S * np.diag(D)).sum() / (a ** 2).sum()
    return s, R, mb - s * R @ ma


def apply(T, V):
    s, R, t = T
    return s * np.asarray(V) @ R.T + t


def icp(T, X, Vg, Fg, iters=30, n=20000, keep=0.9, seed=0):
    """Refine the similarity T so that the points X lie on the surface (Vg, Fg): trimmed ICP
    against dense surface samples, starting from T."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    P = np.asarray(X, np.float64)[rng.choice(len(X), min(n, len(X)), replace=False)]
    np.random.seed(seed)
    G = trimesh.Trimesh(Vg, Fg, process=False).sample(200000)
    tree = cKDTree(G)
    for _ in range(iters):
        d, i = tree.query(apply(T, P))
        sel = d <= np.quantile(d, keep)
        T = similarity(P[sel], G[i[sel]])
    return T


def pose_angle(p, q):
    """Mean geodesic angle (degrees) between the body joints of two poses."""
    r = Rotation.from_rotvec(p[1:22].numpy()).inv() * Rotation.from_rotvec(q[1:22].numpy())
    return float(np.degrees(r.magnitude()).mean())


def prepare(a):
    os.makedirs(a.images, exist_ok=True)
    pairs = []
    for subj in a.subjects or sorted(BENCHMARK):
        for outfit, takes in zip(["Inner", "Outer"], BENCHMARK[subj]):
            if a.extra_takes:   # further takes of the same outfit instead of the benchmark ones
                takes = [t.split("/")[2] for t in a.extra_takes if t.startswith(f"{subj}/{outfit}/")]
            else:
                takes = takes[:a.takes]
            for take in takes:
                seq = take_dir(a.data, subj, outfit, take)
                if not osp.isdir(seq):
                    print("missing", seq)
                    continue
                frames = list(load_pickle(osp.join(seq, "basic_info.pkl"))["scan_frames"])
                src = frames[0]
                tgt = [frames[i] for i in np.linspace(0, len(frames) - 1, a.targets + 1).round().astype(int)[1:]]
                name = f"{subj}_{outfit}_{take}_f{src}"
                shutil.copy(osp.join(seq, "Capture", a.camera, "images", f"capture-f{src}.png"),
                            osp.join(a.images, f"{name}.png"))
                pairs.append({"name": name, "subject": subj, "outfit": outfit, "take": take,
                              "source": src, "targets": tgt})
    with open(a.pairs, "w") as f:
        json.dump(pairs, f, indent=1)
    print(len(pairs), "takes,", sum(len(p["targets"]) for p in pairs), "pairs")


def evaluate_take(job, a):
    out = osp.join(a.out, f"{job['name']}.json")
    torch.set_num_threads(2)
    seq = take_dir(a.data, job["subject"], job["outfit"], job["take"])
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), job["name"])
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    cache = osp.join(a.econ, "cache", job["name"])
    jid = list(B.JOINT_IDS.values())
    render = None
    if a.normals:
        sys.path.insert(0, ".")
        from lib.common.render import Render
        render = Render(size=512, device=torch.device("cuda:0"))

    # Stage 1: the reconstruction itself against the source scan
    Vs, Fs, Bs = gt_meshes(seq, job["source"])
    T = similarity(src.verts.numpy().astype(np.float64), Bs)
    res = {**{k: job[k] for k in ("name", "subject", "outfit", "take", "source")},
           "align_scale": float(T[0]),
           "align_body_cm": float(100 * np.linalg.norm(apply(T, src.verts.numpy()) - Bs, axis=1).mean())}
    T = icp(T, X, Vs, Fs)     # the estimated source pose differs from the scan's; align the surfaces
    res["reconstruction"] = chamfer_p2s(apply(T, X), F, Vs, Fs, joints=apply(T, src.joints.numpy())[jid])
    if render is not None:
        res["reconstruction"]["normal"] = normal_error(apply(T, X), F, Vs, Fs, render)
    gt_src, _ = gt_pose(seq, job["source"])

    Fb = B.skin_faces(m)     # the GT body has SMPL-X topology; drop the eyeballs as for our own bodies
    rows = []
    for frame in ([job["source"]] if a.identity_target else []) + job["targets"]:
        Vg, Fg, Bg = gt_meshes(seq, frame)
        pose, hands = gt_pose(seq, frame)
        pose[0], pose[22:25] = src_pose[0], src_pose[22:25]     # root comes from the alignment
        if not hands:
            pose[25:] = src_pose[25:]
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        T = similarity(tgt.verts.numpy().astype(np.float64), Bg)
        J = apply(T, tgt.joints.numpy())[jid]
        base = {"frame": frame, "pose_deg": pose_angle(gt_src, pose),
                "align_body_cm": float(100 * np.linalg.norm(apply(T, tgt.verts.numpy()) - Bg, axis=1).mean())}
        outs = []
        if osp.exists(osp.join(cache, "econ.pt")):
            for tag, Jr in zip(BASELINES, [None, rest]):
                if a.methods and tag not in a.methods:
                    continue
                t = time.time()
                Va, Fa = E.avatarizer_repose(cache, src_pose, Jr)
                Ya, _ = E.avatarizer_repose(cache, pose, Jr)
                outs.append((tag, Va, Ya, Fa, time.time() - t, E.avatarizer_weights(cache)))
                if tag == "econ_avatar_bodyJ" and CLEAR in (a.methods or []):
                    Yc = E.clear_penetration(Va, Ya, Fa, E.avatarizer_weights(cache), src, tgt)
                    outs.append((CLEAR, Va, Yc, Fa, time.time() - t, E.avatarizer_weights(cache)))
        for k, cfg in PRESETS.items():
            if a.methods and k not in a.methods:
                continue
            t = time.time()
            Y, F2, info = repose(X, F, src, tgt, W, cfg)
            outs.append((k, info["X"], Y, F2, time.time() - t, info["weights"]))
        if "ours_on_avatar" in (a.methods or []) and osp.exists(osp.join(cache, "econ.pt")):
            t = time.time()        # the body-joint avatarizer's surface at the source pose, re-posed by ours
            Va, Fa = E.avatarizer_repose(cache, src_pose, rest)
            Y, F2, info = repose(Va, Fa, src, tgt, W, PRESETS["ours"])
            outs.append(("ours_on_avatar", info["X"], Y, F2, time.time() - t, info["weights"]))
        if AVH in (a.methods or []) and osp.exists(osp.join(cache, "econ.pt")):
            t = time.time()
            Va, Fa = E.head_hybrid(*E.avatarizer_repose(cache, src_pose, rest), X, F, src, W)
            Y, F2, info = repose(Va, Fa, src, tgt, W, PRESETS["ours"])
            outs.append((AVH, info["X"], Y, F2, time.time() - t, info["weights"]))
        for tag, Xs, Y, Fy, dt, Wy in outs:
            row = {**base, "method": tag, "time": dt, **scores(Xs, Y, Fy, src, tgt, Wy),
                   **chamfer_p2s(apply(T, Y), Fy, Vg, Fg, joints=J)}
            if a.gt_pen:
                row.update(gt_scores(apply(T, Y), Fy, Bg, Fb, Wy))
            if render is not None:
                row["normal"] = normal_error(apply(T, Y), Fy, Vg, Fg, render)
            rows.append(row)
        if a.gt_pen:     # floor: the scan against the GT SMPL-X body (no skin weights, so no cloth rate)
            rows.append({**base, "method": "gt_clothed", **gt_scores(Vg, Fg, Bg, Fb)})
    res["rows"] = rows
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


def run_one(name, a):
    cmd = [sys.executable, osp.abspath(__file__), "eval", "--data", a.data, "--econ", a.econ,
           "--smplx", a.smplx, "--pairs", a.pairs, "--out", a.out, "--name", name] + (["--normals"] if a.normals else []) \
        + (["--identity_target"] if a.identity_target else []) + (["--methods", *a.methods] if a.methods else []) \
        + (["--gt_pen"] if a.gt_pen else [])
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return name, r.returncode, r.stderr.strip().splitlines()[-1:] if r.returncode else []


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prepare")
    pr.add_argument("--data", required=True)
    pr.add_argument("--images", required=True)
    pr.add_argument("--pairs", default="results/4ddress_pairs.json")
    pr.add_argument("--subjects", nargs="*")
    pr.add_argument("--takes", type=int, default=1, help="benchmark takes per outfit (1 or 2)")
    pr.add_argument("--targets", type=int, default=4, help="target frames per take")
    pr.add_argument("--camera", default="0004")
    pr.add_argument("--extra_takes", nargs="*", help="subject/outfit/take entries to use instead of the benchmark takes")
    ev = sub.add_parser("eval")
    ev.add_argument("--data", required=True)
    ev.add_argument("--econ", required=True, help="ECON output folder containing obj/ and cache/")
    ev.add_argument("--smplx", required=True, help="folder containing smplx/SMPLX_NEUTRAL.npz")
    ev.add_argument("--pairs", required=True)
    ev.add_argument("--out", default="results/4ddress")
    ev.add_argument("--normals", action="store_true", help="also ECON's normal consistency (needs a GPU)")
    ev.add_argument("--workers", type=int, default=8)
    ev.add_argument("--gt_pen", action="store_true",
                    help="also penetration into the ground-truth body, and a gt_clothed floor row per target")
    ev.add_argument("--name", help="evaluate only this take (used internally)")
    ev.add_argument("--methods", nargs="*", help="subset of methods to evaluate (default: all)")
    ev.add_argument("--identity_target", action="store_true",
                    help="also re-pose to the source frame itself (re-posing error = target minus source error)")
    a = ap.parse_args()
    if a.cmd == "prepare":
        return prepare(a)
    os.makedirs(a.out, exist_ok=True)
    jobs = {j["name"]: j for j in json.load(open(a.pairs))}
    if a.name:
        return evaluate_take(jobs[a.name], a)
    todo = [n for n in jobs if not osp.exists(osp.join(a.out, f"{n}.json"))
            and osp.exists(osp.join(a.econ, "obj", f"{n}_0_full.obj"))]
    missing = [n for n in jobs if n not in todo and not osp.exists(osp.join(a.out, f"{n}.json"))]
    print(f"{len(jobs)} takes, {len(todo)} to evaluate", flush=True)
    if missing:
        print(f"no reconstruction for {len(missing)}:", *missing, flush=True)
    failed = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for name, code, err in pool.map(lambda n: run_one(n, a), todo):
            failed += code != 0
            print("done" if code == 0 else f"FAILED (exit {code}) {err}", name, flush=True)
    print(f"finished, {failed} failed", flush=True)
    if failed or missing:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

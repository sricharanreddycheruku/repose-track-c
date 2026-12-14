"""Track C on CAPE: reconstruct from one frame of a sequence, re-pose to later frames of the same
sequence, compare with the registered clothed meshes of those frames.

CAPE has no texture, so the input image of each sequence is a shaded render of its first frame
(front view, root rotation removed), as in the CAPE benchmarks of ICON and ECON. Targets are spread
evenly over the rest of the sequence. The ground-truth body of a frame is the subject's minimal
shape posed with that frame's SMPL parameters. Re-posed meshes live in ECON's body frame; each one
is brought into the CAPE frame by the similarity transform that maps the re-posed fitted body
(converted to SMPL topology with ECON's smplx_to_smpl matrix) onto the ground-truth body. The source
reconstruction is scored after refining that fit with trimmed ICP onto the registration, since its
pose is ECON's estimate rather than the ground truth.

1. pick frames and render the source images (then run ECON + avatarizer on --images):
    python scripts/eval_cape.py prepare --data <dir with cape_release> --smplx <ECON>/data/smpl_related/models \
        --images <dir> --pairs results/cape_pairs.json
2. evaluate (from the ECON root when --normals is given):
    python <repo>/scripts/eval_cape.py eval --data <dir with cape_release> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --pairs <repo>/results/cape_pairs.json --out <repo>/results/cape
"""
import argparse
import json
import os
import os.path as osp
import pickle
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import numpy as np
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_4ddress import apply, icp, pose_angle, similarity  # noqa: E402
from eval_wild import AVH, BASELINES, CLEAR, gt_scores, scores  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.metrics import chamfer_p2s, normal_error  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402

SUBJECTS = ["00145", "00159", "03331", "03383"]


def release(data):
    return osp.join(data, "cape_release")


def frames_of(data, subj, seq):
    files = glob(osp.join(release(data), "sequences", subj, seq, f"{seq}.*.npz"))
    return sorted(int(re.search(r"\.(\d+)\.npz$", f).group(1)) for f in files)


def load_frame(data, subj, seq, frame):
    path = glob(osp.join(release(data), "sequences", subj, seq, f"{seq}.{frame:06d}.npz"))[0]
    return dict(np.load(path))


class GroundTruth:
    """Posed minimal body and registered clothed mesh of CAPE frames, in one common frame."""

    def __init__(self, data, smpl_dir, subj):
        import smplx
        with open(osp.join(release(data), "misc", "subj_genders.pkl"), "rb") as f:
            gender = pickle.load(f)[subj]
        vt = np.load(osp.join(release(data), "minimal_body_shape", subj, f"{subj}_minimal.npy"))
        self.model = smplx.create(smpl_dir, model_type="smpl", gender=gender,
                                  v_template=torch.tensor(vt, dtype=torch.float32))
        self.faces = np.load(osp.join(release(data), "misc", "smpl_tris.npy")).astype(np.int64)
        self.data, self.subj = data, subj

    def __call__(self, seq, frame):
        d = load_frame(self.data, self.subj, seq, frame)
        pose = torch.tensor(d["pose"], dtype=torch.float32).reshape(1, 72)
        with torch.no_grad():
            body = self.model(global_orient=pose[:, :3], body_pose=pose[:, 3:]).vertices[0].double().numpy()
        cloth = np.asarray(d["v_posed"], np.float64)
        # registrations are stored either with or without the global translation
        t = np.asarray(d["transl"], np.float64).reshape(3)
        if np.linalg.norm(cloth - (body + t), axis=1).mean() < np.linalg.norm(cloth - body, axis=1).mean():
            body = body + t
        return body, cloth, pose.reshape(24, 3)


def smpl_pose_to_smplx(smpl_pose, like):
    """SMPL (24, 3) pose as a SMPL-X (55, 3) pose: body joints 1-21 from SMPL, the rest from ``like``."""
    p = like.clone()
    p[1:22] = smpl_pose[1:22]
    return p


def render_source(V, F, root, out, size):
    from render_meshes import render
    import trimesh
    from PIL import Image
    R = Rotation.from_rotvec(root.numpy()).as_matrix()
    mesh = trimesh.Trimesh((V - V.mean(0)) @ R, F, process=False)    # undo the root rotation
    Image.fromarray(render([mesh], views=(0,), size=size, pad=1.25)).save(out)


def prepare(a):
    os.makedirs(a.images, exist_ok=True)
    pairs = []
    for subj in a.subjects:
        gt = GroundTruth(a.data, a.smplx, subj)
        lines = open(osp.join(release(a.data), "seq_lists", f"seq_list_{subj}.txt")).read().splitlines()
        seqs = [s.split()[0] for s in lines[3:] if s.strip()]
        seqs = [s for s in seqs if len(frames_of(a.data, subj, s)) > a.targets]
        if not seqs:
            print("missing", subj)
            continue
        for i in np.linspace(0, len(seqs) - 1, min(a.seqs or len(seqs), len(seqs))).round().astype(int):
            seq = seqs[i]
            frames = frames_of(a.data, subj, seq)
            src = frames[0]
            tgt = [frames[j] for j in np.linspace(0, len(frames) - 1, a.targets + 1).round().astype(int)[1:]]
            name = f"{subj}_{seq}_f{src}"
            _, cloth, pose = gt(seq, src)
            render_source(cloth, gt.faces, pose[0], osp.join(a.images, f"{name}.png"), a.size)
            pairs.append({"name": name, "subject": subj, "outfit": seq.split("_")[0], "take": seq,
                          "source": src, "targets": tgt})
    with open(a.pairs, "w") as f:
        json.dump(pairs, f, indent=1)
    print(len(pairs), "sequences,", sum(len(p["targets"]) for p in pairs), "pairs")


def evaluate_take(job, a):
    out = osp.join(a.out, f"{job['name']}.json")
    torch.set_num_threads(2)
    gt = GroundTruth(a.data, a.smplx, job["subject"])
    with open(osp.join(a.smplx, "..", "smpl_data", "smplx_to_smpl.pkl"), "rb") as f:
        to_smpl = np.asarray(pickle.load(f)["matrix"], np.float64)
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

    def fit(state, gt_body):
        return similarity(to_smpl @ state.verts.numpy().astype(np.float64), gt_body)

    def body_err(T, state, gt_body):
        return float(100 * np.linalg.norm(apply(T, to_smpl @ state.verts.numpy()) - gt_body, axis=1).mean())

    # Stage 1: the reconstruction itself against the source registration
    Bs, Vs, gt_src = gt(job["take"], job["source"])
    T = fit(src, Bs)
    res = {**{k: job[k] for k in ("name", "subject", "outfit", "take", "source")},
           "align_scale": float(T[0]), "align_body_cm": body_err(T, src, Bs)}
    T = icp(T, X, Vs, gt.faces)     # the estimated source pose differs from the ground truth; align the surfaces
    res["reconstruction"] = chamfer_p2s(apply(T, X), F, Vs, gt.faces, joints=apply(T, src.joints.numpy())[jid])
    if render is not None:
        res["reconstruction"]["normal"] = normal_error(apply(T, X), F, Vs, gt.faces, render)
    gt_src = smpl_pose_to_smplx(gt_src, src_pose)

    rows = []
    for frame in ([job["source"]] if a.identity_target else []) + job["targets"]:
        Bg, Vg, gt_pose = gt(job["take"], frame)
        pose = smpl_pose_to_smplx(gt_pose, src_pose)     # root comes from the alignment
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        T = fit(tgt, Bg)
        J = apply(T, tgt.joints.numpy())[jid]
        base = {"frame": frame, "pose_deg": pose_angle(gt_src, pose), "align_body_cm": body_err(T, tgt, Bg)}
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
                   **chamfer_p2s(apply(T, Y), Fy, Vg, gt.faces, joints=J)}
            if a.gt_pen:
                row.update(gt_scores(apply(T, Y), Fy, Bg, gt.faces, Wy))
            if render is not None:
                row["normal"] = normal_error(apply(T, Y), Fy, Vg, gt.faces, render)
            rows.append(row)
        if a.gt_pen:     # floor: the registered clothed GT against its own body (no skin weights, so no cloth rate)
            rows.append({**base, "method": "gt_clothed", **gt_scores(Vg, gt.faces, Bg, gt.faces)})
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
    pr.add_argument("--data", required=True, help="folder containing cape_release/")
    pr.add_argument("--smplx", required=True, help="folder containing smpl/SMPL_{MALE,FEMALE}.pkl")
    pr.add_argument("--images", required=True)
    pr.add_argument("--pairs", default="results/cape_pairs.json")
    pr.add_argument("--subjects", nargs="*", default=SUBJECTS)
    pr.add_argument("--seqs", type=int, help="sequences per subject (default: all)")
    pr.add_argument("--targets", type=int, default=4, help="target frames per sequence")
    pr.add_argument("--size", type=int, default=1024)
    ev = sub.add_parser("eval")
    ev.add_argument("--data", required=True)
    ev.add_argument("--econ", required=True, help="ECON output folder containing obj/ and cache/")
    ev.add_argument("--smplx", required=True, help="folder containing smpl/, smplx/ (../smpl_data/smplx_to_smpl.pkl)")
    ev.add_argument("--pairs", required=True)
    ev.add_argument("--out", default="results/cape")
    ev.add_argument("--normals", action="store_true", help="also ECON's normal consistency (needs a GPU)")
    ev.add_argument("--workers", type=int, default=4)
    ev.add_argument("--methods", nargs="*", help="subset of methods to evaluate (default: all)")
    ev.add_argument("--identity_target", action="store_true",
                    help="also re-pose to the source frame itself (re-posing error = target minus source error)")
    ev.add_argument("--gt_pen", action="store_true",
                    help="also penetration into the ground-truth body, and a gt_clothed floor row per target")
    ev.add_argument("--name", help="evaluate only this sequence (used internally)")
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
    print(f"{len(jobs)} sequences, {len(todo)} to evaluate", flush=True)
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

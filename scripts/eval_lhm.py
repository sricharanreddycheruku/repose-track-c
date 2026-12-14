"""Score the LHM baseline (meshes from run_lhm.py infer) with the protocol of eval_cape.py and eval_wild.py.

LHM's meshes live in LHM's SMPL-X frame. Each one is moved into ECON's body frame by the similarity
transform that maps LHM's own SMPL-X body in that pose onto ECON's fitted body in the same pose (same
betas and pose, so the two bodies differ only by the frame; the remaining gap is stored as
``frame_cm``). From there the alignment to CAPE and all metrics are those of eval_cape.py / eval_wild.py.

    python <repo>/scripts/eval_lhm.py cape --data <dir with cape_release> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --pairs <repo>/results/cape_pairs.json --lhm <mesh dir> \
        --out <repo>/results/lhm_cape --normals          # from the ECON root (normals need its renderer)
    python <repo>/scripts/eval_lhm.py wild --econ <out>/econ --smplx <...> --lhm <mesh dir> \
        --pack <export-wild dir> --out <repo>/results/lhm_wild
    python <repo>/scripts/eval_lhm.py 4dd --data <4D-DRESS> --econ <out>/econ --smplx <...> \
        --pairs <4D-DRESS work/pairs.json> --lhm <mesh dir> --out <repo>/results/lhm_4dd --normals
The 4dd subcommand follows eval_4ddress.py: same pairs, target poses and scan alignment.
"""
import argparse
import json
import os
import os.path as osp
import pickle
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_4ddress import apply, gt_meshes, gt_pose, icp, pose_angle, similarity, take_dir  # noqa: E402
from eval_cape import GroundTruth, smpl_pose_to_smplx  # noqa: E402
from eval_wild import scores  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.metrics import chamfer_p2s, normal_error, penetration_rate  # noqa: E402


def to_econ(V, body_lhm, state):
    """LHM mesh V into ECON's body frame, and the body gap (cm) left after the frame change."""
    target = state.verts.numpy().astype(np.float64)
    S = similarity(np.asarray(body_lhm, np.float64), target)
    return apply(S, np.asarray(V, np.float64)), float(100 * np.linalg.norm(apply(S, body_lhm) - target, axis=1).mean())


def lhm_meta(L):
    m = L["meta"]
    return {"gaussians": int(m[0]), "mesh_vertices": int(m[1]), "mesh_faces": int(m[2]),
            "net_s": float(m[3]), "total_s": float(m[4]), "peak_gib": float(m[5])}


def write(res, out):
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


def eval_cape(a):
    with open(osp.join(a.smplx, "..", "smpl_data", "smplx_to_smpl.pkl"), "rb") as f:
        to_smpl = np.asarray(pickle.load(f)["matrix"], np.float64)
    render = None
    if a.normals:
        sys.path.insert(0, ".")
        from lib.common.render import Render
        render = Render(size=512, device=torch.device("cuda:0"))
    jid = list(B.JOINT_IDS.values())
    gts = {}
    os.makedirs(a.out, exist_ok=True)
    for job in json.load(open(a.pairs)):
        name, out = job["name"], osp.join(a.out, job["name"] + ".json")
        if osp.exists(out) or not osp.exists(osp.join(a.lhm, name + ".npz")):
            continue
        try:
            if job["subject"] not in gts:
                gts[job["subject"]] = GroundTruth(a.data, a.smplx, job["subject"])
            gt = gts[job["subject"]]
            L = np.load(osp.join(a.lhm, name + ".npz"))
            F = L["faces"].astype(np.int64)
            p = E.load_params(osp.join(a.econ, "obj"), name)
            m = E.model_for(p, a.smplx)
            src = E.source_body(m, p)
            src_pose = B.full_pose_from_params(p).reshape(55, 3)

            def fit(state, gt_body):
                return similarity(to_smpl @ state.verts.numpy().astype(np.float64), gt_body)

            Xs, gap = to_econ(L["src"], L["body_src"], src)
            Bs, Vs, gt_src = gt(job["take"], job["source"])
            T = icp(fit(src, Bs), Xs, Vs, gt.faces)
            res = {**{k: job[k] for k in ("name", "subject", "outfit", "take", "source")},
                   "frame_cm_src": gap, "lhm": lhm_meta(L)}
            res["reconstruction"] = chamfer_p2s(apply(T, Xs), F, Vs, gt.faces, joints=apply(T, src.joints.numpy())[jid])
            if render is not None:
                res["reconstruction"]["normal"] = normal_error(apply(T, Xs), F, Vs, gt.faces, render)
            gt_src = smpl_pose_to_smplx(gt_src, src_pose)
            rows = []
            for i, frame in enumerate(job["targets"]):
                Bg, Vg, gt_pose = gt(job["take"], frame)
                pose = smpl_pose_to_smplx(gt_pose, src_pose)
                tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
                T = fit(tgt, Bg)
                J = apply(T, tgt.joints.numpy())[jid]
                Y, gap = to_econ(L["m_tgt"][i], L["body_tgt"][i], tgt)
                row = {"frame": frame, "pose_deg": pose_angle(gt_src, pose), "method": "lhm", "frame_cm": gap,
                       "time": res["lhm"]["total_s"], **scores(Xs, Y, F, src, tgt),
                       **chamfer_p2s(apply(T, Y), F, Vg, gt.faces, joints=J)}
                if render is not None:
                    row["normal"] = normal_error(apply(T, Y), F, Vg, gt.faces, render)
                rows.append(row)
            res["rows"] = rows
            write(res, out)
            print("done", name, flush=True)
        except Exception:
            print(name, "FAILED\n" + traceback.format_exc(), flush=True)


def fourdd_target_pose(pose, hands, src_pose):
    """Target pose of eval_4ddress.py: root and head from the source; source hands when the scan has none."""
    pose = pose.clone()
    pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
    if not hands:
        pose[25:] = src_pose[25:]
    return pose


def eval_4dd(a):
    render = None
    if a.normals:
        sys.path.insert(0, ".")
        from lib.common.render import Render
        render = Render(size=512, device=torch.device("cuda:0"))
    jid = list(B.JOINT_IDS.values())
    os.makedirs(a.out, exist_ok=True)
    for job in json.load(open(a.pairs)):
        name, out = job["name"], osp.join(a.out, job["name"] + ".json")
        if osp.exists(out) or not osp.exists(osp.join(a.lhm, name + ".npz")):
            continue
        try:
            seq = take_dir(a.data, job["subject"], job["outfit"], job["take"])
            L = np.load(osp.join(a.lhm, name + ".npz"))
            F = L["faces"].astype(np.int64)
            p = E.load_params(osp.join(a.econ, "obj"), name)
            m = E.model_for(p, a.smplx)
            src = E.source_body(m, p)
            src_pose = B.full_pose_from_params(p).reshape(55, 3)
            Xs, gap = to_econ(L["src"], L["body_src"], src)
            Vs, Fs, Bs = gt_meshes(seq, job["source"])
            T = icp(similarity(src.verts.numpy().astype(np.float64), Bs), Xs, Vs, Fs)
            res = {**{k: job[k] for k in ("name", "subject", "outfit", "take", "source")},
                   "frame_cm_src": gap, "lhm": lhm_meta(L)}
            res["reconstruction"] = chamfer_p2s(apply(T, Xs), F, Vs, Fs, joints=apply(T, src.joints.numpy())[jid])
            if render is not None:
                res["reconstruction"]["normal"] = normal_error(apply(T, Xs), F, Vs, Fs, render)
            gt_src, _ = gt_pose(seq, job["source"])
            rows = []
            for i, frame in enumerate(job["targets"]):
                Vg, Fg, Bg = gt_meshes(seq, frame)
                pose, hands = gt_pose(seq, frame)
                pose = fourdd_target_pose(pose, hands, src_pose)
                tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
                T = similarity(tgt.verts.numpy().astype(np.float64), Bg)
                J = apply(T, tgt.joints.numpy())[jid]
                Y, gap = to_econ(L["m_tgt"][i], L["body_tgt"][i], tgt)
                row = {"frame": frame, "pose_deg": pose_angle(gt_src, pose), "method": "lhm", "frame_cm": gap,
                       "align_body_cm": float(100 * np.linalg.norm(apply(T, tgt.verts.numpy()) - Bg, axis=1).mean()),
                       "time": res["lhm"]["total_s"], **scores(Xs, Y, F, src, tgt),
                       **chamfer_p2s(apply(T, Y), F, Vg, Fg, joints=J)}
                if render is not None:
                    row["normal"] = normal_error(apply(T, Y), F, Vg, Fg, render)
                rows.append(row)
            res["rows"] = rows
            write(res, out)
            print("done", name, flush=True)
        except Exception:
            print(name, "FAILED\n" + traceback.format_exc(), flush=True)


def eval_wild(a):
    os.makedirs(a.out, exist_ok=True)
    for path in sorted(f for f in os.listdir(a.lhm) if f.endswith(".npz")):
        name = path[:-4]
        out = osp.join(a.out, name + ".json")
        if osp.exists(out):
            continue
        try:
            L = np.load(osp.join(a.lhm, path))
            F = L["faces"].astype(np.int64)
            p = E.load_params(osp.join(a.econ, "obj"), name)
            m = E.model_for(p, a.smplx)
            src = E.source_body(m, p)
            Xs, gap0 = to_econ(L["src"], L["body_src"], src)
            rows = []
            P = np.load(osp.join(a.pack, name + ".npz"))
            for i, (f, pose) in enumerate(zip(P["frames_16"], P["poses_16"])):
                tgt = B.forward(m, p["betas"], torch.as_tensor(pose), expression=p["expression"])
                Y, gap = to_econ(L["m_16"][i], L["body_16"][i], tgt)
                rows.append({"frame": int(f), "method": "lhm", "frame_cm": gap, "time": lhm_meta(L)["total_s"],
                             **scores(Xs, Y, F, src, tgt)})
            write({"name": name, "frame_cm_src": gap0, "lhm": lhm_meta(L),
                   "source_penetration": 100 * penetration_rate(Xs, F, src), "rows": rows}, out)
            print("done", name, flush=True)
        except Exception:
            print(name, "FAILED\n" + traceback.format_exc(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for cmd in ("cape", "wild", "4dd"):
        p = sub.add_parser(cmd)
        p.add_argument("--econ", required=True, help="ECON output folder containing obj/")
        p.add_argument("--smplx", required=True)
        p.add_argument("--lhm", required=True, help="folder of run_lhm.py infer outputs")
        p.add_argument("--out", required=True)
        if cmd != "wild":
            p.add_argument("--data", required=True)
            p.add_argument("--pairs", required=True)
            p.add_argument("--normals", action="store_true")
        else:
            p.add_argument("--pack", required=True, help="run_lhm.py export-wild folder (target poses, frames)")
    a = ap.parse_args()
    {"cape": eval_cape, "wild": eval_wild, "4dd": eval_4dd}[a.cmd](a)


if __name__ == "__main__":
    main()

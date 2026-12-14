"""Oracle input on 4D-DRESS: re-pose the ground-truth source scan with the ground-truth SMPL-X bodies.

No reconstruction or body fit is involved, so the numbers isolate the re-posing step. The registered
SMPL-X parameters of each frame are rebuilt (gender from basic_info.pkl, 12-D PCA hands plus the
hand mean) and the re-posed scan is compared with the scan of the target frame; both live in the
same frame, so no alignment is needed.

    python scripts/eval_4ddress_oracle.py --data <4D-DRESS> --smplx <ECON>/data/smpl_related/models \
        --pairs results/4ddress_pairs.json --out results/4ddress_oracle [--take <name> ...]

With ``--regions`` each row also holds the error per garment label of the scan (4D-DRESS
Semantic/labels: skin, hair, shoe, upper, lower, outer) and per distance band to the nearest body
joint, and the next scan frame is added as a target (pose change near zero: the scan-noise floor).
    python scripts/make_tables.py --oracle results/4ddress_oracle --out results/tables
"""
import argparse
import json
import os
import os.path as osp
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

import eval_4ddress as D
from eval_wild import scores
from repose import body as B
from repose.metrics import chamfer_p2s
from repose.pipeline import PRESETS, repose

METHODS = ["lbs_knn", "dqs_knn", "lbs_nearest", "lbs_inpaint", "anchor", "anchor_ref", "full", "full_clear",
           "full_phys_clear"]


LABELS = ["skin", "hair", "shoe", "upper", "lower", "outer"]
BANDS = [0.0, 0.05, 0.1, 0.2, np.inf]                  # distance to the nearest body joint (m)


def region_errors(Y, LY, JY, Vg, Lg, Jg):
    """Symmetric vertex Chamfer (cm) restricted to each label and to each joint-distance band.

    CD_l = 0.5 (mean_{p in P_l} d(p, G) + mean_{g in G_l} d(g, P)), d to all vertices of the other
    surface; P_l and G_l are the vertices carrying label (or band) l on each side. Scan meshes are
    dense (about 40k vertices), so vertex distances stand in for point-to-surface ones.
    """
    dp = cKDTree(Vg).query(Y)[0]
    dg = cKDTree(Y).query(Vg)[0]
    out = {}
    bp = np.digitize(cKDTree(JY).query(Y)[0], BANDS[1:-1])
    bg = np.digitize(cKDTree(Jg).query(Vg)[0], BANDS[1:-1])
    for key, a, b in [*[(f"cd_{n}", LY == i, Lg == i) for i, n in enumerate(LABELS)],
                      *[(f"cd_band{k}", bp == k, bg == k) for k in range(len(BANDS) - 1)]]:
        if a.sum() >= 20 and b.sum() >= 20:
            out[key] = float(50 * (dp[a].mean() + dg[b].mean()))
    return out


def labels(seq, frame):
    return np.asarray(D.load_pickle(osp.join(seq, "Semantic", "labels", f"label-f{frame}.pkl"))["scan_labels"]).round()


class GroundTruth:
    """Ground-truth SMPL-X bodies of one take as repose BodyStates."""

    def __init__(self, seq, smplx_dir):
        info = D.load_pickle(osp.join(seq, "basic_info.pkl"))
        gender = info.get("gender", "neutral")
        self.seq = seq
        self.model = B.load_model(smplx_dir, gender, num_betas=10, num_expr=10)
        npz = np.load(osp.join(smplx_dir, "smplx", f"SMPLX_{gender.upper()}.npz"), allow_pickle=True)
        self.comp = {s: np.asarray(npz[f"hands_components{s}"])[:12] for s in "lr"}
        self.mean = {s: np.asarray(npz[f"hands_mean{s}"]) for s in "lr"}

    def params(self, frame):
        return D.load_pickle(osp.join(self.seq, "SMPLX", f"mesh-f{frame}_smplx.pkl"))

    def pose(self, p):
        hands = [p[f"{n}_hand_pose"] @ self.comp[s] + self.mean[s] for n, s in (("left", "l"), ("right", "r"))]
        full = np.concatenate([p["global_orient"], p["body_pose"], p["jaw_pose"], p["leye_pose"], p["reye_pose"],
                               *hands])
        return torch.as_tensor(full, dtype=torch.float32).reshape(55, 3)

    def body(self, frame):
        p = self.params(frame)
        return B.forward(self.model, p["betas"], self.pose(p), transl=p["transl"], expression=p["expression"])


def run(job, data, smplx_dir, out, methods, regions=False):
    seq = D.take_dir(data, job["subject"], job["outfit"], job["take"])
    gt = GroundTruth(seq, smplx_dir)
    X, F, _ = D.gt_meshes(seq, job["source"])
    src = gt.body(job["source"])
    W = gt.model.lbs_weights.numpy()
    joint_ids = list(B.JOINT_IDS.values())
    p0 = gt.pose(gt.params(job["source"]))
    res = {**{k: job[k] for k in ("name", "subject", "outfit", "take", "source")}, "scan_vertices": len(X),
           "rows": []}
    targets = list(job["targets"])
    if regions:
        Ls = labels(seq, job["source"])
        nxt = f"{int(job['source']) + 1:05d}"
        if osp.exists(osp.join(seq, "Meshes_pkl", f"mesh-f{nxt}.pkl")):
            targets = [nxt] + targets
    for frame in targets:
        Vg, Fg, _ = D.gt_meshes(seq, frame)
        tgt = gt.body(frame)
        base = {"frame": frame, "pose_deg": D.pose_angle(p0, gt.pose(gt.params(frame)))}
        for m in methods:
            t = time.time()
            Y, Fy, info = repose(X, F, src, tgt, W, PRESETS[m])
            dt = time.time() - t
            row = {**base, "method": m, "time": dt, **scores(info["X"], Y, Fy, src, tgt),
                   **chamfer_p2s(Y, Fy, Vg, Fg, joints=tgt.joints.numpy()[joint_ids])}
            if regions:
                LY = Ls[cKDTree(X).query(info["X"])[1]]          # output vertices inherit the source labels
                J = tgt.joints.numpy()[:22]
                row.update(region_errors(Y, LY, J, Vg, labels(seq, frame), J))
            res["rows"].append(row)
            print(job["name"], frame, m, f"{dt:.1f}s chamfer {res['rows'][-1]['chamfer']:.3f}", flush=True)
    with open(osp.join(out, job["name"] + ".json"), "w") as f:
        json.dump(res, f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="extracted 4D-DRESS root")
    ap.add_argument("--smplx", required=True, help="folder with smplx/SMPLX_*.npz")
    ap.add_argument("--pairs", default="results/4ddress_pairs.json")
    ap.add_argument("--out", default="results/4ddress_oracle")
    ap.add_argument("--take", nargs="*", default=[], help="only these take names (default: all pairs)")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--regions", action="store_true", help="per-garment and per-joint-distance errors, noise floor")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    for job in json.load(open(a.pairs)):
        if (not a.take or job["name"] in a.take) and not osp.exists(osp.join(a.out, job["name"] + ".json")):
            run(job, osp.expanduser(a.data), osp.expanduser(a.smplx), a.out, a.methods, a.regions)


if __name__ == "__main__":
    main()

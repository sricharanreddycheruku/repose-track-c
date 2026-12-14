"""Development helper for the cloth stage: cache the pre-solve state of a few frames, then run the
solver with different parameters on the cache (no skinning or refinement is repeated).

    python scripts/phys_dev.py cache --out <dir>
    python scripts/phys_dev.py sweep --cache <dir> --variants '{"tag": {"k_s": 2e4}}'
"""
import argparse
import dataclasses
import json
import os.path as osp
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_motion import frame_scores  # noqa: E402
from eval_wild import motion_poses  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.body import relative_transforms  # noqa: E402
from repose.geometry import as_np, signed_distance  # noqa: E402
from repose.physics import Cloth, solve  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402

DEV = ["baf3c945fa6b4349c59953a97740e70f", "1f7c9214b80a02071edfadd5be908d8e",
       "6c0a5def2287d9bfa4a42ee0ce9cb7f9", "26d2e846349647ff04c536816e0e8ca1"]
HOME = osp.expanduser("~/3dcv")


def cache(a):
    econ = osp.join(HOME, "runs/wild/econ")
    frames, poses = motion_poses(osp.join(HOME, "ECON/examples/motions/rasputin_smplx.pkl"), a.frames)
    for name in DEV:
        X, F, p = E.load_reconstruction(osp.join(econ, "obj"), name)
        m = E.model_for(p, osp.join(HOME, "ECON/data/smpl_related/models"))
        src = E.source_body(m, p)
        W = m.lbs_weights.numpy()
        sp_ = B.full_pose_from_params(p).reshape(55, 3)
        for f, pose in zip(frames, poses):
            pose = pose.clone()
            pose[0], pose[22:25] = sp_[0], sp_[22:25]
            tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
            for tag in ("full", "full_clear"):
                cfg = dataclasses.replace(PRESETS[tag], phys=False)
                Y, F2, info = repose(X, F, src, tgt, W, cfg)
                Xs = info["X"]
                margin = signed_distance(Xs, src.verts, src.faces)[0]
                if not cfg.keep_source:
                    margin = np.full(len(Xs), np.inf)
                R = np.einsum("nj,jab->nab", info["weights"], as_np(relative_transforms(src, tgt)))[:, :3, :3]
                d = dict(name=name, frame=int(f), tag=tag, X=Xs, F=F2, Y=Y, alpha=info["alpha"], margin=margin, R=R,
                         src=(as_np(src.verts), src.faces), tgt=(as_np(tgt.verts), tgt.faces))
                with open(osp.join(a.out, f"{name[:6]}_{f}_{tag}.pkl"), "wb") as fh:
                    pickle.dump(d, fh)
                print("cached", name[:6], f, tag, flush=True)


class Body:
    def __init__(self, v):
        import torch
        self.verts = torch.as_tensor(np.asarray(v[0]), dtype=torch.float32)
        self.faces = np.asarray(v[1])


def sweep(a):
    import glob
    variants = json.loads(a.variants)
    files = sorted(glob.glob(osp.join(a.cache, "*.pkl")))
    data = [pickle.load(open(f, "rb")) for f in files]
    for tag, kw in variants.items():
        rows = {}
        for d in data:
            src, tgt = Body(d["src"]), Body(d["tgt"])
            t = time.time()
            if kw.get("off"):
                Y = d["Y"]
            else:
                kw2 = {k: v for k, v in kw.items() if k not in ("off", "margin")}
                Y = solve(Cloth(d["X"], d["F"]), d["Y"], d["alpha"], tgt, np.minimum(d["margin"], kw.get("margin", 0.002)),
                          R=d["R"], **kw2)
            dt = time.time() - t
            sc = frame_scores(d["X"], Y, d["F"], src, tgt, 30000)
            Ee = np.unique(np.sort(np.concatenate([d["F"][:, [0, 1]], d["F"][:, [1, 2]], d["F"][:, [2, 0]]]), 1), axis=0)
            l0 = np.linalg.norm(d["X"][Ee[:, 0]] - d["X"][Ee[:, 1]], axis=1)
            ok = l0 > 1e-6
            r = 100 * np.abs(np.linalg.norm(Y[Ee[:, 0]] - Y[Ee[:, 1]], axis=1)[ok] / l0[ok] - 1)
            ea = d["alpha"][Ee][ok].mean(1)
            sc["str_p50"], sc["str_p90"], sc["str_p99"] = (float(np.percentile(r, q)) for q in (50, 90, 99))
            for lo, hi in [(0, .2), (.2, .8), (.8, 1.01)]:
                sc[f"str_a{lo}"] = float(r[(ea >= lo) & (ea < hi)].mean())
            sc["move_cm"] = 100 * float(np.linalg.norm(Y - d["Y"], axis=1).mean())
            sc["time"] = dt
            rows.setdefault(d["tag"], []).append(sc)
        for k, r in rows.items():
            print(f"{tag:>18s} {k:>10s}", {c: round(float(np.mean([x[c] for x in r])), 2) for c in r[0]
                                                      if c in ("penetration_vtx", "penetration", "penetration_new", "volume", "stretch", "str_p90", "move_cm")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sb = ap.add_subparsers(dest="cmd", required=True)
    c = sb.add_parser("cache")
    c.add_argument("--out", required=True)
    c.add_argument("--frames", type=int, default=2)
    s = sb.add_parser("sweep")
    s.add_argument("--cache", required=True)
    s.add_argument("--variants", required=True)
    a = ap.parse_args()
    cache(a) if a.cmd == "cache" else sweep(a)

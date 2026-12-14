"""Long-motion stress test: re-pose reconstructions through hundreds of frames of CAPE motion
sequences and measure, per frame, vertex penetration, new penetration, edge stretch, volume change
and temporal jitter.

Jitter is the mean per-vertex acceleration magnitude (cm per step^2, step = frame stride) of the
vertex positions expressed in the local frame of the posed body at the vertex's anchor (closest
point of the source body, a triangle frame), so rigid body motion cancels and only motion of the
cloth relative to the body remains.

    python scripts/eval_motion.py eval --data <dir with cape_release> --wild_econ <out>/econ \
        --cape_econ <cape work>/econ --smplx <ECON>/data/smpl_related/models --out results/motion
    python scripts/eval_motion.py summary --in results/motion --out results
"""
import argparse
import json
import os
import os.path as osp
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_cape import GroundTruth, frames_of, load_frame, smpl_pose_to_smplx  # noqa: E402
from eval_4ddress import apply, similarity  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import closest_on_mesh, signed_distance  # noqa: E402
from repose.metrics import chamfer_p2s, edge_stretch, induced_penetration, penetration_rate, volume_change  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402
from dataclasses import replace  # noqa: E402

# R26D: inertia sweep on the sequence preset, k_t = phys_near * phys_temporal (the anchored prediction and its floor are kept)
for _k in (0, 1, 3, 6):
    PRESETS[f"seq_k{_k}"] = replace(PRESETS["ours_ab3_f5"], phys_temporal=float(_k))

CLEAR = "econ_avatar_bodyJ_clear"     # bodyJ followed by the source-penetration step of ours (as in eval_wild.py)
METHODS = ["econ_avatar", "econ_avatar_bodyJ", "full", "full_clear"]
ALL_METHODS = METHODS + ["seq_k0", "seq_k1", "seq_k3", "seq_k6"] + ["full_phys", "full_phys_clear", "full_phys_cold", "ours", "ours_t01", "ours_t1", "ours_s3", "ours_s10", "ours_s5", "ours_s3_it8", "ours_ab3", "ours_ab10", "ours_ab3_f5", "ours_ab10_f5",
                         "ours_ab3_f5_n10", "ours_ab3_f5_n30", "ours_e1k", CLEAR]
BASE = {"econ_avatar": None, "econ_avatar_bodyJ": "rest", CLEAR: "rest"}

# (kind, subject, motion subject, motion take). Wild subjects are driven by CAPE takes.
JOBS = [
    ("wild", "1f7c9214b80a02071edfadd5be908d8e", "00145", "shortlong_twist_tilt_left"),   # dress
    ("wild", "baf3c945fa6b4349c59953a97740e70f", "00159", "shortshort_pose_model"),       # flared skirt
    ("wild", "6c0a5def2287d9bfa4a42ee0ce9cb7f9", "03331", "shortshort_twist_tilt_left"),  # long skirt
    ("wild", "26d2e846349647ff04c536816e0e8ca1", "00145", "shortlong_punching"),          # long coat
    ("wild", "930c782d63e180208e0a55754d607f34", "03383", "shortlong_pose_model"),        # trench coat, contact
    ("wild", "6f0029a9592a11530267b3a51413ae74", "00159", "shortlong_ATUsquat"),          # held umbrella, contact
    ("wild", "105545f93dcaecd13f2e3f01db92331c", "03331", "shortshort_punching"),         # tight jeans
    ("wild", "1af2662b5026ef82ed0e8b08b6698017", "00145", "shortlong_simple"),            # tight suit
    ("cape", "00145_shortlong_twist_tilt_left_f1", "00145", "shortlong_twist_tilt_left"),
    ("cape", "00159_shortshort_pose_model_f1", "00159", "shortshort_pose_model"),
    ("cape", "03331_shortshort_twist_tilt_left_f1", "03331", "shortshort_twist_tilt_left"),
    ("cape", "03383_shortlong_pose_model_f1", "03383", "shortlong_pose_model"),
]


def tri_frames(V, tri):
    """Orthonormal frames (N,3,3) of triangles tri (N,3) of mesh V."""
    a, b, c = (V[tri[:, k]] for k in range(3))
    e1 = (b - a) / np.linalg.norm(b - a, axis=1, keepdims=True).clip(1e-12)
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    return np.stack([e1, np.cross(n, e1), n], 1)


class Local:
    """Vertex positions in the frame of the posed body at a fixed body anchor."""

    def __init__(self, X, src):
        _, self.fid, self.bary, _ = closest_on_mesh(X, src.verts, src.faces)
        self.tri = src.faces[self.fid]

    def anchor(self, tgt):
        """World position of the fixed body anchor of every vertex on the posed body."""
        V = tgt.verts.numpy().astype(np.float64)
        return np.einsum("nk,nka->na", self.bary, V[self.tri])

    def __call__(self, Y, tgt):
        V = tgt.verts.numpy().astype(np.float64)
        p = np.einsum("nk,nka->na", self.bary, V[self.tri])
        return np.einsum("nab,nb->na", tri_frames(V, self.tri), Y - p)


def lag_stats(tb, ty, max_lag=3, min_std=0.01, smooth=True):
    """Delay of the cloth behind the body it is anchored to, in frames.

    ``tb`` / ``ty`` (T, n, 3): world positions over time of n body anchor points and of the cloth vertices anchored to them. For
    every vertex whose anchor moves (std along its principal direction >= min_std metres) both are projected on that direction.
    ``lag_xcorr``: lag in [-max_lag, max_lag] maximising the correlation of the two signals (parabolic refinement), positive = cloth
    behind the body. ``lag_reversal``: mean time difference between each reversal (local extremum of the 3-tap smoothed body signal
    with excursion >= 0.5 std) and the nearest extremum of the same kind of the cloth signal within max_lag frames.
    Means are weighted by the signal's std. Returns None when nothing moves.
    """
    B, Y = np.stack(tb), np.stack(ty)
    T = len(B)
    if T < 2 * max_lag + 4:
        return None
    Bc, Yc = B - B.mean(0), Y - Y.mean(0)
    d = np.linalg.svd(np.moveaxis(Bc, 1, 0), full_matrices=False)[2][:, 0]          # (n, 3) principal direction
    sb, sc = np.einsum("tna,na->tn", Bc, d), np.einsum("tna,na->tn", Yc, d)
    sd = sb.std(0)
    keep = sd >= min_std
    if not keep.any():
        return None
    sb, sc, sd = sb[:, keep], sc[:, keep], sd[keep]
    if smooth:
        k = np.array([0.25, 0.5, 0.25])
        sbs = np.apply_along_axis(lambda x: np.convolve(np.pad(x, 1, mode="edge"), k, "valid"), 0, sb)
        scs = np.apply_along_axis(lambda x: np.convolve(np.pad(x, 1, mode="edge"), k, "valid"), 0, sc)
    else:
        sbs, scs = sb, sc
    L = max_lag
    lags = np.arange(-L, L + 1)
    corr = np.zeros((len(lags), sb.shape[1]))
    for i, l in enumerate(lags):
        a, b = (sb[: T - l], sc[l:]) if l >= 0 else (sb[-l:], sc[: T + l])
        a, b = a - a.mean(0), b - b.mean(0)
        corr[i] = (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0)).clip(1e-12)
    i = corr.argmax(0)
    lag = lags[i].astype(float)
    inner = (i > 0) & (i < len(lags) - 1)
    ii = np.where(inner, i, 1)
    c0, c1, c2 = (corr[ii + o, np.arange(corr.shape[1])] for o in (-1, 0, 1))
    den = c0 - 2 * c1 + c2
    lag = lag + np.where(inner & (den < 0), 0.5 * (c0 - c2) / np.where(den < 0, den, -1.0), 0.0)
    out = {"lag_xcorr": float(np.average(lag, weights=sd)), "lag_xcorr_median": float(np.median(lag)),
           "n_vertices": int(keep.sum()), "mean_std_cm": float(100 * sd.mean())}
    delays, wts = [], []
    for j in range(sbs.shape[1]):
        for sign in (1, -1):
            x, y = sign * sbs[:, j], sign * scs[:, j]
            ex = [t for t in range(1, T - 1) if x[t] > x[t - 1] and x[t] >= x[t + 1] and x[t] - x.min() > 0.5 * sd[j]]
            ey = np.array([t for t in range(1, T - 1) if y[t] > y[t - 1] and y[t] >= y[t + 1]])
            for t in ex:
                if len(ey) and np.abs(ey - t).min() <= L:
                    delays.append(float(ey[np.abs(ey - t).argmin()] - t))
                    wts.append(sd[j])
    out["n_reversals"] = len(delays)
    out["lag_reversal"] = float(np.average(delays, weights=wts)) if delays else None
    return out


def frame_scores(Xs, Y, F, src, tgt, n):
    return {"penetration_vtx": 100 * float(np.mean(signed_distance(Y, tgt.verts, tgt.faces)[0] < -0.002)),
            "penetration": 100 * penetration_rate(Y, F, tgt, n=n),
            "penetration_new": 100 * induced_penetration(Xs, Y, F, src, tgt, n=n),
            "volume": abs(volume_change(Xs, Y, F)),
            "stretch": edge_stretch(Xs, Y, F)}


def evaluate_job(job, a):
    kind, name, msub, mtake = job
    out = osp.join(a.out, f"{name}.json")
    torch.set_num_threads(2)
    econ = a.wild_econ if kind == "wild" else a.cape_econ
    X, F, p = E.load_reconstruction(osp.join(econ, "obj"), name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    cache = osp.join(econ, "cache", name)
    frames = frames_of(a.data, msub, mtake)[::a.stride][:a.max_frames]
    state = {}
    rows = []
    gt = to_smpl = None
    if kind == "cape" and a.target_error:        # the registered clothed mesh of every frame is the target
        import pickle
        gt = GroundTruth(a.data, a.smplx, msub)
        with open(osp.join(a.smplx, "..", "smpl_data", "smplx_to_smpl.pkl"), "rb") as f:
            to_smpl = np.asarray(pickle.load(f)["matrix"], np.float64)
    for fi, frame in enumerate(frames):
        d = load_frame(a.data, msub, mtake, frame)
        pose = smpl_pose_to_smplx(torch.tensor(d["pose"], dtype=torch.float32).reshape(24, 3), src_pose)
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        for k in a.methods:
            t = time.time()
            if k in BASE:
                J = None if BASE[k] is None else rest
                Xs, F2 = E.avatarizer_repose(cache, src_pose, J)
                Y, _ = E.avatarizer_repose(cache, pose, J)
                if k == CLEAR:
                    Y = E.clear_penetration(Xs, Y, F2, E.avatarizer_weights(cache), src, tgt)
            else:
                cold = k.endswith("_cold")
                Y, F2, info = repose(X, F, src, tgt, W, PRESETS[k[:-5] if cold else k],
                                     prev=None if cold else state.get(k, {}).get("prev"))
                Xs = info["X"]
            dt = time.time() - t
            if k not in state:
                state[k] = {"loc": Local(Xs, src), "hist": []}
            s = state[k]
            if k not in BASE:
                s["prev"] = info["state"]
            s["hist"].append(s["loc"](Y, tgt))
            s["hist"] = s["hist"][-3:]
            if "idx" not in s:
                s["idx"] = np.random.default_rng(0).choice(len(Y), min(3000, len(Y)), replace=False)
                s["tb"], s["ty"] = [], []
            s["tb"].append(s["loc"].anchor(tgt)[s["idx"]])
            s["ty"].append(np.asarray(Y)[s["idx"]])
            row = {"frame": int(frame), "index": fi, "method": k, "time": dt,
                   **frame_scores(Xs, Y, F2, src, tgt, a.samples)}
            if gt is not None:
                Bg, Vg, _ = gt(mtake, frame)
                T = similarity(to_smpl @ tgt.verts.numpy().astype(np.float64), Bg)
                row.update({"target_" + q: v for q, v in chamfer_p2s(apply(T, Y), F2, Vg, gt.faces, n=10000).items()})
            if len(s["hist"]) == 3:
                acc = s["hist"][0] - 2 * s["hist"][1] + s["hist"][2]
                row["jitter_frame"] = int(frames[fi - 1])
                row["jitter"] = 100 * float(np.linalg.norm(acc, axis=1).mean())
            rows.append(row)
        if fi % 10 == 0:
            print(name, fi + 1, "/", len(frames), flush=True)
    res = {"name": name, "kind": kind, "motion": f"{msub}/{mtake}", "stride": a.stride,
           "frames": len(frames), "rows": rows,
           "lag": {k: lag_stats(v["tb"], v["ty"]) for k, v in state.items() if "tb" in v}}
    with open(out + ".tmp", "w") as fh:
        json.dump(res, fh)
    os.replace(out + ".tmp", out)


def run_one(job, a):
    cmd = [sys.executable, osp.abspath(__file__), "eval", "--data", a.data, "--wild_econ", a.wild_econ,
           "--cape_econ", a.cape_econ, "--smplx", a.smplx, "--out", a.out, "--stride", str(a.stride),
           "--max_frames", str(a.max_frames), "--samples", str(a.samples), "--name", job[1],
           "--target_error", str(int(a.target_error)),
           "--methods", *a.methods]
    r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return job[1], r.returncode, r.stderr.strip().splitlines()[-1:] if r.returncode else []


def summary(a):
    from make_tables import motion_summary
    motion_summary(a.inp, a.out, ALL_METHODS)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("eval")
    ev.add_argument("--data", required=True)
    ev.add_argument("--wild_econ", required=True)
    ev.add_argument("--cape_econ", required=True)
    ev.add_argument("--smplx", required=True)
    ev.add_argument("--out", default="results/motion")
    ev.add_argument("--stride", type=int, default=2)
    ev.add_argument("--max_frames", type=int, default=160)
    ev.add_argument("--samples", type=int, default=30000, help="surface samples for the area metrics")
    ev.add_argument("--methods", nargs="+", default=METHODS)
    ev.add_argument("--workers", type=int, default=10)
    ev.add_argument("--name")
    ev.add_argument("--target_error", type=int, default=1, help="CAPE sequences: Chamfer / P2S to the registered mesh of every frame")
    sm = sub.add_parser("summary")
    sm.add_argument("--in", dest="inp", nargs="+", default=["results/motion"])
    sm.add_argument("--out", default="results")
    a = ap.parse_args()
    if a.cmd == "summary":
        return summary(a)
    os.makedirs(a.out, exist_ok=True)
    if a.name:
        return evaluate_job(next(j for j in JOBS if j[1] == a.name), a)
    todo = [j for j in JOBS if not osp.exists(osp.join(a.out, f"{j[1]}.json"))]
    print(f"{len(JOBS)} sequences, {len(todo)} to evaluate", flush=True)
    failed = 0
    with ThreadPoolExecutor(a.workers) as pool:
        for name, code, err in pool.map(lambda j: run_one(j, a), todo):
            failed += code != 0
            print("done" if code == 0 else f"FAILED (exit {code}) {err}", name, flush=True)
    print(f"finished, {failed} failed", flush=True)


if __name__ == "__main__":
    main()

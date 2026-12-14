"""Geometry video: one subject driven through a motion file, the released avatarizer, the avatarizer
with body joints and our method side by side, normal-shaded without texture, cloth deeper than 2 mm
inside the target body in red. Frames are written as PNGs; encode them with
    ffmpeg -framerate 12 -i <frame_dir>/%04d.png -c:v libx264 -pix_fmt yuv420p -crf 20 geom_compare.mp4
An optional small GIF is written too.

Run from the ECON root with the econ environment active (headless):
    python <repo>/scripts/make_geom_video.py --images <dir> --econ <out>/econ --smplx <models> \
        --motion <ECON>/examples/motions/rasputin_smplx.pkl --name <image name> --frame_dir <dir> --gif results/figures/geom_compare.gif
"""
import argparse
import os.path as osp
import os
import sys
from glob import glob

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ".")
from eval_wild_identity import RES  # noqa: E402
from make_figures import font, geom_tile, method_mesh  # noqa: E402
from make_tables import LABEL  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402

SEQ = {"ours_ab3_f5": "Ours (sequence preset)", "ours": "Ours (single-frame default)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--methods", nargs="+", default=["econ_avatar", "econ_avatar_bodyJ", "ours_ab3_f5", "ours"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--count", type=int, default=240)
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--size", type=int, default=480)
    ap.add_argument("--crop", type=float, default=0.8)
    ap.add_argument("--frame_dir", required=True)
    ap.add_argument("--only", help="render only this method's column tiles into <frame_dir>/col_<method> (one process per method)")
    ap.add_argument("--span", type=int, nargs=2, help="with --only: render frames [a, b) only, after --warm discarded warm-up frames")
    ap.add_argument("--warm", type=int, default=10)
    ap.add_argument("--compose", action="store_true", help="build the frames from the column tiles of all methods")
    ap.add_argument("--gif", help="also write a small GIF here (every 2nd frame, half size)")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), a.name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    s = float(p["scale"].reshape(-1)[0])
    to_obj = lambda V: (np.asarray(V, np.float64) + p["transl"].reshape(3)) * s * E.FLIP
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
    cache = osp.join(a.econ, "cache", a.name)
    th = np.asarray(np.load(a.motion, allow_pickle=True)["pred_thetas"]).reshape(-1, 55, 3, 3)
    frames = np.arange(a.start, len(th), a.stride)[:a.count]
    poses = []
    for f in frames:
        pose = torch.tensor(Rotation.from_matrix(th[f]).as_rotvec(), dtype=torch.float32)
        pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
        poses.append(pose)
    # one camera scale for the whole clip, from the largest target extent
    tg = [B.forward(m, p["betas"], q, expression=p["expression"]) for q in poses]
    half = 0.6 * max(max(np.ptp(to_obj(t.verts.numpy()), 0)[:2]) for t in tg)
    S = a.size
    w = int(round(a.crop * S)) // 2 * 2
    x0 = (S - w) // 2
    H, Hf = 44, 26
    os.makedirs(a.frame_dir, exist_ok=True)
    if a.compose:
        return compose(a, len(poses), w, S, H, Hf)
    prev = {}
    lo, hi = a.span if a.span else (0, len(poses))
    for fi, (pose, tgt) in enumerate(zip(poses, tg)):
        if not max(0, lo - a.warm) <= fi < hi:
            continue
        bb = to_obj(tgt.verts.numpy())
        centre = (bb.max(0) + bb.min(0)) / 2
        for k in ([a.only] if a.only else a.methods):
            Y, F2, Wk, st = method_mesh(k, X, F, src, tgt, W, cache, src_pose, pose, rest, prev.get(k))
            prev[k] = st
            tile, rate = geom_tile(Y, F2, Wk, tgt, to_obj, centre, half, S, dev, 0.0)
            im = Image.fromarray(tile[:, x0:x0 + w].copy())
            ImageDraw.Draw(im).text((6, S - 22), f"surface vertices inside body: {rate:.1f}%", fill=(0, 0, 0), font=font(13))
            if fi < lo:
                continue
            os.makedirs(osp.join(a.frame_dir, "col_" + k), exist_ok=True)
            im.save(osp.join(a.frame_dir, "col_" + k, f"{fi:04d}.png"))
        print("frame", fi + 1, "/", len(poses), flush=True)
    if not a.only:
        compose(a, len(poses), w, S, H, Hf)


def compose(a, n, w, S, H, Hf):
    small = []
    for fi in range(n):
        cols = [np.array(Image.open(osp.join(a.frame_dir, "col_" + k, f"{fi:04d}.png"))) for k in a.methods]
        frame = Image.fromarray(np.full((S + H + Hf, w * len(a.methods), 3), 255, np.uint8))
        frame.paste(Image.fromarray(np.concatenate(cols, 1)), (0, H))
        dr = ImageDraw.Draw(frame)
        for j, k in enumerate(a.methods):
            dr.text((j * w + w // 2, H // 2), SEQ.get(k) or LABEL.get(k, k), fill=(0, 0, 0), font=font(17), anchor="mm")
        dr.text((8, S + H + Hf // 2), "Normal-shaded geometry, no texture. Red: cloth surface vertices more than 2 mm inside the target body.",
                fill=(0, 0, 0), font=font(13), anchor="lm")
        frame.save(osp.join(a.frame_dir, f"{fi:04d}.png"))
        if a.gif and fi % 2 == 0:
            small.append(frame.resize((frame.width // 2, frame.height // 2), Image.LANCZOS))
    if a.gif:
        small[0].save(a.gif, save_all=True, append_images=small[1:], duration=int(2000 / a.fps), loop=0, optimize=True)
    print("saved", n, "frames,", n / a.fps, "s at", a.fps, "fps")


if __name__ == "__main__":
    main()

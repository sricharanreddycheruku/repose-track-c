"""Motion GIF: one subject driven through consecutive frames of a motion file, side by side for the
released avatarizer, the re-posing stage alone and with the cloth stage (warm-started frame to frame).

Run from the ECON root with the econ environment active (headless):
    python <repo>/scripts/make_motion_gif.py --images <dir> --econ <out>/econ --smplx <models> \
        --motion <ECON>/examples/motions/rasputin_smplx.pkl --name <image name> --out results/figures/motion.gif
"""
import argparse
import os
import os.path as osp
import sys
from glob import glob

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ".")
from eval_wild import BASELINES  # noqa: E402
from eval_wild_identity import RES, Texture, person_mask  # noqa: E402
from make_figures import render  # noqa: E402
from make_tables import LABEL  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--econ", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--methods", nargs="+", default=["econ_avatar", "full", "full_phys"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--fps", type=float, default=8.0)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=360)
    ap.add_argument("--crop", type=float, default=0.7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--png_dir", help="also save every 8th frame as PNG here")
    a = ap.parse_args()

    from torchvision.models import detection
    from lib.common.imutils import process_image

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    detector = detection.maskrcnn_resnet50_fpn(weights=detection.MaskRCNN_ResNet50_FPN_V2_Weights).eval()
    path = glob(osp.join(a.images, a.name + ".*"))[0]
    with torch.no_grad():
        d = process_image(path, "pixie", True, RES, detector)
    u = d["uncrop_param"]
    Minv = (torch.inverse(u["M_square"][0]) @ torch.inverse(u["M_crop"][0])).numpy().astype(np.float64)
    image = d["img_raw"][0].permute(1, 2, 0).numpy().astype(np.float64)
    mask = person_mask(d)
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), a.name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    s = float(p["scale"].reshape(-1)[0])
    to_obj = lambda V: (np.asarray(V, np.float64) + p["transl"].reshape(3)) * s * E.FLIP
    half = 0.55 * np.ptp(to_obj(X)[:, :2], 0).max()
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
    cache = osp.join(a.econ, "cache", a.name)
    th = np.asarray(np.load(a.motion, allow_pickle=True)["pred_thetas"]).reshape(-1, 55, 3, 3)
    frames = np.arange(a.start, len(th), a.stride)[:a.count]
    S = a.size
    w = int(round(a.crop * S)) // 2 * 2
    x0 = (S - w) // 2
    tex, prev, tiles = {}, {}, []
    if a.png_dir:
        os.makedirs(a.png_dir, exist_ok=True)
    for fi, f in enumerate(frames):
        pose = torch.tensor(Rotation.from_matrix(th[f]).as_rotvec(), dtype=torch.float32)
        pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
        tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
        row = []
        for k in a.methods:
            if k in BASELINES:
                J = None if k == "econ_avatar" else rest
                Xs, F2 = E.avatarizer_repose(cache, src_pose, J)
                Y, _ = E.avatarizer_repose(cache, pose, J)
            else:
                Y, F2, info = repose(X, F, src, tgt, W, PRESETS[k], prev=prev.get(k))
                prev[k], Xs = info["state"], info["X"]
            if k not in tex:
                tex[k] = Texture(to_obj(Xs), F2, image, Minv, dev, mask)
            Yo = to_obj(Y)
            c = (Yo.max(0) + Yo.min(0)) / 2
            row.append(render(Yo, tex[k], c, half, S, a.yaw, dev)[:, x0:x0 + w])
        img = Image.fromarray(np.concatenate(row, 1))
        dr = ImageDraw.Draw(img)
        for j, k in enumerate(a.methods):
            dr.text((j * w + 4, 4), {"ours_s3": "Ours", "ours_ab3_f5": "Ours"}.get(k) or LABEL.get(k, k), fill=(0, 0, 0))
        tiles.append(img)
        if a.png_dir and fi % 8 == 0:
            img.save(osp.join(a.png_dir, f"{a.name[:6]}_{fi:03d}.png"))
        print("frame", fi + 1, "/", len(frames), flush=True)
    tiles[0].save(a.out, save_all=True, append_images=tiles[1:], duration=int(1000 / a.fps), loop=0, optimize=True)
    print("saved", a.out, osp.getsize(a.out) / 1e6, "MB", len(tiles) / a.fps, "s")


if __name__ == "__main__":
    main()

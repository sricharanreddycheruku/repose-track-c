"""Multi-HMR (Baradel et al., ECCV 2024, 896 L) SMPL-X estimates for a folder of images.

Run from the Multi-HMR checkout (it needs models/smplx/SMPLX_NEUTRAL.npz and the mean parameters):
    python <repo>/scripts/run_mhmr.py --images <dir> --out <dir> --ckpt <multiHMR_896_L.pt>

One npz per image with the most confident person: rotvec (53, 3: root, 21 body, 15 + 15 hands, jaw),
shape (10), expression (10), transl (3), j3d / v3d in camera space (60 degree field of view, square
896 px input with the image padded), and the detection score. Images already done are skipped.
"""
import argparse
import os
import os.path as osp
import sys
import types
from glob import glob

import numpy as np
import torch
from PIL import Image, ImageOps

if not hasattr(torch.nn.functional, "scaled_dot_product_attention"):      # torch < 2.0
    def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
        scale = q.shape[-1] ** -0.5 if scale is None else scale
        att = (q @ k.transpose(-2, -1)) * scale
        if attn_mask is not None:
            att = att + attn_mask if attn_mask.dtype != torch.bool else att.masked_fill(~attn_mask, float("-inf"))
        return att.softmax(-1) @ v
    torch.nn.functional.scaled_dot_product_attention = _sdpa

sys.path.insert(0, os.getcwd())
sys.modules.setdefault("pyrender", types.ModuleType("pyrender"))    # only used by Multi-HMR's renderers


def open_image(path, size, dev):
    """Resize keeping the aspect ratio and pad to a square, as in Multi-HMR's demo."""
    from utils import normalize_rgb
    img = ImageOps.pad(ImageOps.contain(Image.open(path).convert("RGB"), (size, size)), size=(size, size))
    return torch.from_numpy(normalize_rgb(np.asarray(img))).unsqueeze(0).to(dev)


def camera(size, fov, dev):
    from utils import get_focalLength_from_fieldOfView
    K = torch.eye(3)
    K[0, 0] = K[1, 1] = get_focalLength_from_fieldOfView(fov=fov, img_size=size)
    K[0, 2] = K[1, 2] = size // 2
    return K.unsqueeze(0).to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fov", type=float, default=60.0)
    ap.add_argument("--thresh", type=float, default=0.1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    from model import Model
    dev = torch.device("cuda")
    ckpt = torch.load(a.ckpt, map_location=dev)
    kw = dict(vars(ckpt["args"]))
    kw["type"] = ckpt["args"].train_return_type
    kw["img_size"] = ckpt["args"].img_size[0]
    model = Model(**kw).to(dev)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()
    size = kw["img_size"]
    K = camera(size, a.fov, dev)
    for path in sorted(glob(osp.join(a.images, "*"))):
        name = osp.splitext(osp.basename(path))[0]
        dst = osp.join(a.out, name + ".npz")
        if osp.exists(dst) or osp.splitext(path)[1].lower() not in (".png", ".jpg", ".jpeg"):
            continue
        x = open_image(path, size, dev)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=True):
            humans = model(x, is_training=False, nms_kernel_size=3, det_thresh=a.thresh, K=K)
        if not humans:
            print(name, "no person found", flush=True)
            continue
        h = max(humans, key=lambda p: float(p["scores"]))
        np.savez(dst, rotvec=h["rotvec"].float().cpu().numpy(), shape=h["shape"].float().cpu().numpy(),
                 expression=h["expression"].float().cpu().numpy(), transl=h["transl"].float().cpu().numpy(),
                 j3d=h["j3d"].float().cpu().numpy(), v3d=h["v3d"].float().cpu().numpy(),
                 score=float(h["scores"]))
        print(name, f"score {float(h['scores']):.2f}", flush=True)


if __name__ == "__main__":
    main()

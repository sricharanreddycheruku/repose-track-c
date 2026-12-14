"""Close-up renders of one re-posed wild frame for several presets, same camera for all.

Faces are coloured by the penetration split of scripts/diag_penetration.py: red = a cap closing a contact
cut with a penetrating sample, orange = a dip (penetrating sample, all three vertices clear), purple = other
penetrating faces (vertices inside, head, hands, target self-intersection), grey = clear. Regions:
  cap / dip   a 16 cm window around the densest cluster of that part in the first preset, seen along the body normal;
  head        a 30 cm window on the face, frontal; body: the whole surface, frontal (inflated clothing check).

    python scripts/diag_closeup.py --econ <out>/econ --motion <rasputin_smplx.pkl> --smplx <models> \
        --name <subject> --frame 2 --methods ours ours_c1 --region cap --out closeup.png
"""
import argparse
import os.path as osp
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from pytorch3d.renderer import (FoVOrthographicCameras, HardFlatShader, MeshRasterizer, MeshRenderer, PointLights,
                                RasterizationSettings, TexturesVertex, look_at_view_transform)
from pytorch3d.structures import Meshes

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
from eval_wild import motion_poses  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import as_np, signed_distance  # noqa: E402
from repose.metrics import points_at, surface_samples  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402

COLORS = {"clear": (0.75, 0.75, 0.75), "cap": (0.85, 0.1, 0.1), "dip": (1.0, 0.55, 0.0), "other": (0.55, 0.2, 0.75)}


def face_labels(Y, F, tgt, info, eps=0.002, n=100000):
    """Per-face label and the penetrating sample points with their label (cap / dip / other)."""
    fid, u, v = surface_samples(Y, F, n)
    P = points_at(Y, F, fid, u, v)
    Vb, Fb = as_np(tgt.verts), np.asarray(tgt.faces)
    pen = signed_distance(P, Vb, Fb)[0] < -eps
    sv = signed_distance(Y, Vb, Fb)[0]
    patch = info.get("patch", np.zeros(len(Y), bool))
    tri = F[fid[pen]]
    kind = np.where(patch[tri].any(1), "cap", np.where((sv[tri] < -eps).any(1), "other", "dip"))
    lab = np.full(len(F), "clear", dtype=object)
    for k in ("other", "dip", "cap"):
        lab[fid[pen][kind == k]] = k
    return lab, P[pen], kind


def view(region, pts, kind, tgt):
    """Window centre, viewing direction and half width."""
    if region in ("cap", "dip"):
        q = pts[kind == region]
        if len(q) == 0:
            q = pts
        q = q[::len(q) // 3000 + 1]
        c = q[np.argmax((np.linalg.norm(q[:, None] - q[None], axis=-1) < 0.05).sum(1))]
        Vb, Fb = as_np(tgt.verts), np.asarray(tgt.faces)
        _, bf, C = signed_distance(c[None], Vb, Fb)
        t = Vb[Fb[bf[0]]]
        nb = np.cross(t[1] - t[0], t[2] - t[0])
        return C[0], nb / np.linalg.norm(nb), 0.08
    if region == "head":
        return as_np(tgt.joints)[15] + [0, 0.02, 0], np.array([0, 0, 1.0]), 0.15
    V = as_np(tgt.verts)
    return 0.5 * (V.max(0) + V.min(0)), np.array([0, 0, 1.0]), 0.55 * (V.max(0) - V.min(0)).max()


def render(Y, F, lab, centre, normal, half, size, dev):
    tri = Y[F].reshape(-1, 3)                               # unshared vertices: one flat colour per face
    col = np.repeat(np.array([COLORS[k] for k in lab]), 3, axis=0)
    eye = centre + 1.0 * normal
    up = (0, 1, 0) if abs(normal[1]) < 0.9 else (0, 0, 1)
    R, T = look_at_view_transform(eye=(tuple(eye),), at=(tuple(centre),), up=(up,))
    cam = FoVOrthographicCameras(device=dev, R=R, T=T, min_x=-half, max_x=half, min_y=-half, max_y=half)
    light = PointLights(device=dev, location=torch.tensor([eye], dtype=torch.float32, device=dev))
    ras = RasterizationSettings(image_size=size, faces_per_pixel=1, bin_size=0)
    r = MeshRenderer(MeshRasterizer(cam, ras), HardFlatShader(dev, cam, light))
    mesh = Meshes([torch.tensor(tri, dtype=torch.float32, device=dev)],
                  [torch.arange(len(tri), device=dev).reshape(-1, 3)],
                  TexturesVertex([torch.tensor(col, dtype=torch.float32, device=dev)]))
    im = r(mesh)[0, ..., :3].clamp(0, 1).cpu().numpy()
    return Image.fromarray((255 * im).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--econ", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--frames", type=int, default=4, help="frames of the motion, as in the evaluation")
    ap.add_argument("--frame", type=int, default=0, help="index into those frames")
    ap.add_argument("--methods", nargs="+", default=["ours"])
    ap.add_argument("--region", choices=["cap", "dip", "head", "body"], default="cap")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), a.name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    frames, poses = motion_poses(a.motion, a.frames)
    pose = poses[a.frame].clone()
    pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
    tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
    tiles, cam = [], None
    for k in a.methods:
        Y, F2, info = repose(X, F, src, tgt, W, PRESETS[k])
        Y = as_np(Y)
        lab, pts, kind = face_labels(Y, F2, tgt, info)
        if cam is None:
            cam = view(a.region, pts, kind, tgt)
        im = render(Y, F2, lab, *cam, a.size, dev)
        d = ImageDraw.Draw(im)
        share = {c: 100 * np.mean(kind == c) * len(pts) / 100000 for c in ("cap", "dip", "other")}
        d.text((6, 6), f"{k}  area pen {100 * len(pts) / 100000:.2f}%", fill=(0, 0, 0))
        d.text((6, 20), "cap {cap:.2f}  dip {dip:.2f}  other {other:.2f} (%)".format(**share), fill=(0, 0, 0))
        tiles.append(im)
    out = Image.new("RGB", (a.size * len(tiles), a.size + 24), "white")
    for i, im in enumerate(tiles):
        out.paste(im, (i * a.size, 0))
    ImageDraw.Draw(out).text((6, a.size + 6), f"{a.name[:8]} frame {int(frames[a.frame])} ({a.region}); red cap, orange dip "
                             "(all vertices clear), purple other penetrating faces, grey clear; same camera", fill=(0, 0, 0))
    out.save(a.out)


if __name__ == "__main__":
    main()

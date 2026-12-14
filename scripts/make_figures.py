"""Qualitative figure: re-posed reconstructions, textured from the input image.

One row per (subject, method): the input crop, then the mesh re-posed to motion frames, rendered
from the input view with the projective texture of eval_wild_identity.py and light shading.
Subject blocks can be placed side by side (--per_row) and tiles narrowed (--crop).

Run from the ECON root with the econ environment active:
    python <repo>/scripts/make_figures.py --images <dir> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --motion <ECON>/examples/motions/rasputin_smplx.pkl \
        --names <image name> ... --methods econ_avatar full --frames 4 --out results/figures/fig.png
"""
import argparse
import os
import os.path as osp
import sys
from glob import glob

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ".")
from eval_wild import BASELINES, motion_poses  # noqa: E402
from eval_wild_identity import RES, Texture, person_mask, rasterize  # noqa: E402
from make_tables import LABEL  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import face_normals, signed_distance, vertex_normals  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402


def render(Vobj, tex, centre, half, size, yaw, dev, bg=255.0):
    a = np.deg2rad(yaw)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    V = (Vobj - centre) @ R.T / half
    p2f, _, bary = rasterize(V, tex.F, size, dev)
    img = np.full((size, size, 3), bg)
    m = p2f >= 0
    shade = np.abs(face_normals(V, tex.F)[p2f[m], 2])
    img[m] = tex.at(p2f[m], bary[m]) * (0.6 + 0.4 * shade)[:, None]
    return img.clip(0, 255).astype(np.uint8)


def render_geom(Vobj, F, inside, centre, half, size, dev, yaw=0.0, colour=None):
    """Untextured render: grey headlight-plus-side shading of the smooth normals, vertices flagged
    ``inside`` (cloth deeper than 2 mm inside the target body) in red, or in the per-vertex ``colour``."""
    a = np.deg2rad(yaw)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    V = (Vobj - centre) @ R.T / half
    F = np.asarray(F)
    p2f, _, bary = rasterize(V, F, size, dev)
    img = np.full((size, size, 3), 255.0)
    m = p2f >= 0
    vn = vertex_normals(V, F)
    tri = F[p2f[m]]
    n = (vn[tri] * bary[m][..., None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
    n *= np.where(n[:, 2:3] < 0, -1.0, 1.0)
    light = np.array([-0.35, 0.5, 0.8])
    shade = 0.3 + 0.7 * np.clip(n @ (light / np.linalg.norm(light)), 0, 1)
    red = (inside[tri] * bary[m]).sum(1) > 0.5
    base = np.where(red[:, None], np.array([225.0, 30.0, 30.0]), np.array([205.0, 205.0, 210.0]))
    if colour is not None:
        base = (np.asarray(colour, np.float64)[tri] * bary[m][..., None]).sum(1)
    img[m] = base * shade[:, None]
    return img.clip(0, 255).astype(np.uint8)


def vertex_cloth(W):
    """Per-vertex flag: not skinned to the head, neck or hands (the vertices cloth_faces counts)."""
    from repose.metrics import HANDS, HEAD_JOINTS
    return ~np.isin(np.asarray(W).argmax(1), HEAD_JOINTS + [12] + [j for J in HANDS.values() for j in J])


def method_mesh(k, X, F, src, tgt, W, cache, src_pose, pose, rest, prev=None):
    """Re-posed mesh of method k as (Y, F2, per-vertex skin weights, state for the next frame)."""
    if k in BASELINES:
        J = None if k == "econ_avatar" else rest
        Y, F2 = E.avatarizer_repose(cache, pose, J)
        return Y, F2, E.avatarizer_weights(cache), None
    Y, F2, info = repose(X, F, src, tgt, W, PRESETS[k], prev=prev)
    return Y, F2, info["weights"], info["state"]


def geom_tile(Y, F2, Wk, tgt, to_obj, centre, half, S, dev, yaw):
    inside = signed_distance(Y, tgt.verts, tgt.faces)[0] < -0.002
    cloth = vertex_cloth(Wk)
    inside &= cloth
    rate = 100 * float(inside.sum()) / max(int(cloth.sum()), 1)
    return render_geom(to_obj(Y), F2, inside, centre, half, S, dev, yaw), rate


def font(size):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


GEOM_LABEL = {"ours": "Ours (full + cloth stage)", "ours_i40": "Ours, previous default (40 iterations)"}


def geom_main(a, dev, detector):
    """Rows: subjects; columns: input, then each method at the chosen target poses."""
    from lib.common.imutils import process_image
    obj = osp.join(a.econ, "obj")
    S = a.size
    w = int(round(a.crop * S)) // 2 * 2
    x0 = (S - w) // 2
    rows = []
    caps = a.captions or [""] * len(a.names)
    for name, cap in zip(a.names, caps):
        path = glob(osp.join(a.images, name + ".*"))[0]
        with torch.no_grad():
            d = process_image(path, "pixie", True, RES, detector)
        crop = (d["img_crop"][0, :3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        X, F, p = E.load_reconstruction(obj, name)
        m = E.model_for(p, a.smplx)
        src = E.source_body(m, p)
        W = m.lbs_weights.numpy()
        s = float(p["scale"].reshape(-1)[0])
        to_obj = lambda V: (np.asarray(V, np.float64) + p["transl"].reshape(3)) * s * E.FLIP
        src_pose = B.full_pose_from_params(p).reshape(55, 3)
        rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
        cache = osp.join(a.econ, "cache", name)
        _, poses = motion_poses(a.motion, a.frames)
        tgts = []
        for i in a.pose_idx:
            pose = poses[i].clone()
            pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
            tgts.append((pose, B.forward(m, p["betas"], pose, expression=p["expression"])))
        ext = [np.ptp(to_obj(t.verts.numpy()), 0)[:2].max() for _, t in tgts] + [np.ptp(to_obj(X)[:, :2], 0).max()]
        half = 0.6 * max(ext)
        tiles = [np.array(Image.fromarray(crop).resize((S, S)))[:, x0:x0 + w]]
        for k in a.methods:
            for pose, tgt in tgts:
                Y, F2, Wk, _ = method_mesh(k, X, F, src, tgt, W, cache, src_pose, pose, rest)
                bb = to_obj(tgt.verts.numpy())
                tile, rate = geom_tile(Y, F2, Wk, tgt, to_obj, (bb.max(0) + bb.min(0)) / 2, half, S, dev, a.yaw)
                tile = tile[:, x0:x0 + w].copy()
                im = Image.fromarray(tile)
                ImageDraw.Draw(im).text((6, S - 22), f"surface vertices inside body: {rate:.1f}%", fill=(0, 0, 0), font=font(10))
                if cap and k == a.methods[0] and pose is tgts[0][0]:
                    for li, line in enumerate(cap.split("|")):
                        ImageDraw.Draw(im).text((6, 6 + 13 * li), line, fill=(150, 0, 0), font=font(10))
                tiles.append(np.array(im))
            print(name, k, "done", flush=True)
        rows.append(np.concatenate(tiles, 1))
    img = np.concatenate(rows, 0)
    H = 44
    head = Image.fromarray(np.full((H, img.shape[1], 3), 255, np.uint8))
    dr = ImageDraw.Draw(head)
    n = len(a.pose_idx)
    for j, k in enumerate(a.methods):
        x = w + j * n * w
        dr.text((x + n * w // 2, H // 2), GEOM_LABEL.get(k) or LABEL.get(k, k), fill=(0, 0, 0), font=font(15), anchor="mm")
        dr.line([(x + 6, H - 3), (x + n * w - 6, H - 3)], fill=(120, 120, 120), width=2)
    dr.text((w // 2, H // 2), "input", fill=(0, 0, 0), font=font(15), anchor="mm")
    foot = Image.fromarray(np.full((26, img.shape[1], 3), 255, np.uint8))
    ImageDraw.Draw(foot).text((8, 13), "Normal-shaded geometry, no texture. Red: cloth surface vertices more than 2 mm inside the target body.",
                              fill=(0, 0, 0), font=font(13), anchor="lm")
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    Image.fromarray(np.concatenate([np.array(head), img, np.array(foot)], 0)).save(a.out)


GROUP_COLOURS = np.array([[205, 205, 210], [70, 130, 220], [235, 150, 40], [80, 170, 90], [200, 80, 170]], np.float64)


def pipeline_main(a, dev, detector):
    """Thumbnails of the overview figure for one subject, saved as <out stem>_<k>.png: input, ECON mesh,
    fitted body, mesh coloured by kinematic group of its skin weights (after the contact cuts), re-posed result."""
    from lib.common.imutils import process_image
    from repose.skinning import joint_to_group
    name = a.names[0]
    S = a.size
    w = int(round(a.crop * S)) // 2 * 2
    x0 = (S - w) // 2
    path = glob(osp.join(a.images, name + ".*"))[0]
    with torch.no_grad():
        d = process_image(path, "pixie", True, RES, detector)
    u = d["uncrop_param"]
    Minv = (torch.inverse(u["M_square"][0]) @ torch.inverse(u["M_crop"][0])).numpy().astype(np.float64)
    image = d["img_raw"][0].permute(1, 2, 0).numpy().astype(np.float64)
    mask = person_mask(d)
    crop = (d["img_crop"][0, :3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), name)
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    s = float(p["scale"].reshape(-1)[0])
    to_obj = lambda V: (np.asarray(V, np.float64) + p["transl"].reshape(3)) * s * E.FLIP
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    _, poses = motion_poses(a.motion, a.frames)
    pose = poses[a.pose_idx[0]].clone()
    pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
    tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
    Y, F2, info = repose(X, F, src, tgt, W, PRESETS[a.methods[-1]])
    Xs = info["X"]
    half = 0.58 * np.ptp(to_obj(Xs)[:, :2], 0).max()
    centre = lambda V: (V.max(0) + V.min(0)) / 2
    grp = joint_to_group()[np.asarray(info["weights"]).argmax(1)]
    tex = Texture(to_obj(Xs), F2, image, Minv, dev, mask)
    Xo, Yo, Bo = to_obj(Xs), to_obj(Y), to_obj(src.verts.numpy())
    tiles = [np.array(Image.fromarray(crop).resize((S, S))),
             render_geom(to_obj(X), F, np.zeros(len(X), bool), centre(Xo), half, S, dev),
             render_geom(Bo, src.faces, np.zeros(len(Bo), bool), centre(Xo), half, S, dev, colour=np.tile([120.0, 160.0, 225.0], (len(Bo), 1))),
             render_geom(Xo, F2, np.zeros(len(Xo), bool), centre(Xo), half, S, dev, colour=GROUP_COLOURS[grp]),
             render(Yo, tex, centre(Yo), 1.15 * half, S, 0.0, dev)]
    stem = osp.splitext(a.out)[0]
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    tiles = [t[:, x0:x0 + w] for t in tiles]
    rows = np.where(np.any([(t < 250).any(2).any(1) for t in tiles[1:]], 0))[0]
    r0, r1 = max(rows.min() - 4, 0), rows.max() + 5
    for k, t in enumerate(tiles):
        Image.fromarray(t[r0:r1]).save(f"{stem}_{k}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--econ", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--motion", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["econ_avatar", "full"])
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--crop", type=float, default=1.0, help="fraction of each tile's width kept (centred)")
    ap.add_argument("--per_row", type=int, default=1, help="subjects placed side by side")
    ap.add_argument("--geom", action="store_true",
                    help="untextured normal-shaded geometry with penetrating cloth in red, one row per subject")
    ap.add_argument("--pipeline", action="store_true", help="thumbnails of the overview figure (one subject)")
    ap.add_argument("--pose_idx", type=int, nargs="+", default=[1, 2],
                    help="--geom: which of the --frames motion frames to show")
    ap.add_argument("--captions", nargs="+", help="--geom: one caption per name ('|' breaks a line, empty string for none)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from torchvision.models import detection
    from lib.common.imutils import process_image

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    detector = detection.maskrcnn_resnet50_fpn(weights=detection.MaskRCNN_ResNet50_FPN_V2_Weights).eval()
    if a.geom:
        return geom_main(a, dev, detector)
    if a.pipeline:
        return pipeline_main(a, dev, detector)
    obj = osp.join(a.econ, "obj")
    S = a.size
    w = int(round(a.crop * S)) // 2 * 2
    x0 = (S - w) // 2
    blocks = []
    for name in a.names:
        path = glob(osp.join(a.images, name + ".*"))[0]
        with torch.no_grad():
            d = process_image(path, "pixie", True, RES, detector)
        u = d["uncrop_param"]
        Minv = (torch.inverse(u["M_square"][0]) @ torch.inverse(u["M_crop"][0])).numpy().astype(np.float64)
        image = d["img_raw"][0].permute(1, 2, 0).numpy().astype(np.float64)
        mask = person_mask(d)
        crop = (d["img_crop"][0, :3].permute(1, 2, 0).numpy() * 255).astype(np.uint8)

        X, F, p = E.load_reconstruction(obj, name)
        m = E.model_for(p, a.smplx)
        src = E.source_body(m, p)
        W = m.lbs_weights.numpy()
        s = float(p["scale"].reshape(-1)[0])
        to_obj = lambda V: (np.asarray(V, np.float64) + p["transl"].reshape(3)) * s * E.FLIP
        half = 0.55 * np.ptp(to_obj(X)[:, :2], 0).max()
        src_pose = B.full_pose_from_params(p).reshape(55, 3)
        rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
        cache = osp.join(a.econ, "cache", name)
        _, poses = motion_poses(a.motion, a.frames)
        tgts = []
        for pose in poses:
            pose = pose.clone()
            pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
            tgts.append((pose, B.forward(m, p["betas"], pose, expression=p["expression"])))
        rows = []
        for mi, k in enumerate(a.methods):
            tiles = [np.array(Image.fromarray(crop).resize((S, S))) if mi == 0 else np.full((S, S, 3), 255, np.uint8)]
            tex = None
            for pose, tgt in tgts:
                if k in BASELINES:
                    J = None if k == "econ_avatar" else rest
                    Xs, F2 = E.avatarizer_repose(cache, src_pose, J)
                    Y, _ = E.avatarizer_repose(cache, pose, J)
                else:
                    Y, F2, info = repose(X, F, src, tgt, W, PRESETS[k])
                    Xs = info["X"]
                if tex is None:
                    tex = Texture(to_obj(Xs), F2, image, Minv, dev, mask)
                Yo = to_obj(Y)
                c = (Yo.max(0) + Yo.min(0)) / 2
                tiles.append(render(Yo, tex, c, half, S, a.yaw, dev))
            row = Image.fromarray(np.concatenate([t[:, x0:x0 + w] for t in tiles], 1))
            rows.append(np.array(row))
            print(name, k, "done", flush=True)
        blocks.append(np.concatenate(rows, 0))
    gap = np.full((blocks[0].shape[0], 12, 3), 255, np.uint8)
    lines = []
    for i in range(0, len(blocks), a.per_row):
        line = blocks[i:i + a.per_row]
        line += [np.full_like(blocks[0], 255)] * (a.per_row - len(line))
        lines.append(np.concatenate([x for b in line for x in (b, gap)][:-1], 1))
    os.makedirs(osp.dirname(osp.abspath(a.out)), exist_ok=True)
    Image.fromarray(np.concatenate(lines, 0)).save(a.out)


if __name__ == "__main__":
    main()

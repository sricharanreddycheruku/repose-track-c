"""Error heatmaps on 4D-DRESS: the ground-truth target scan coloured by its distance to each method.

For each take the reconstruction is re-posed to one target frame exactly as in eval_4ddress.py
(same body, same alignment), and every vertex of the target scan gets its distance to the
re-posed surface, d(g, P), on a shared 0-5 cm scale. Columns: target scan, then one per method.

Run from the ECON root with the econ environment active:
    python <repo>/scripts/make_heatmaps.py --data <4D-DRESS> --econ <econ out> \
        --smplx data/smpl_related/models --pairs <pairs.json> --names <take> <take> \
        --methods econ_avatar_bodyJ ours --out results/figures/heatmaps.png
"""
import argparse
import json
import os.path as osp
import sys

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
from matplotlib import cm  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import eval_4ddress as D  # noqa: E402
from make_tables import LABEL  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.geometry import closest_on_mesh  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402

SHORT = {"econ_avatar": "avatarizer", "econ_avatar_bodyJ": "body joints", "ours": "ours"}


def predict(job, frame, a, methods):
    seq = D.take_dir(a.data, job["subject"], job["outfit"], job["take"])
    X, F, p = E.load_reconstruction(osp.join(a.econ, "obj"), job["name"])
    m = E.model_for(p, a.smplx)
    src = E.source_body(m, p)
    W = m.lbs_weights.numpy()
    rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
    src_pose = B.full_pose_from_params(p).reshape(55, 3)
    Vg, Fg, Bg = D.gt_meshes(seq, frame)
    pose, hands = D.gt_pose(seq, frame)
    pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
    if not hands:
        pose[25:] = src_pose[25:]
    tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
    T = D.similarity(tgt.verts.numpy().astype(np.float64), Bg)
    cache = osp.join(a.econ, "cache", job["name"])
    out = {}
    for k in methods:
        if k in D.BASELINES:
            Jr = None if k == "econ_avatar" else rest
            Y, Fy = E.avatarizer_repose(cache, pose, Jr)
        else:
            Y, Fy, _ = repose(X, F, src, tgt, W, PRESETS[k])
        Y = D.apply(T, np.asarray(Y, np.float64))
        out[k] = 100 * closest_on_mesh(Vg, Y, np.asarray(Fy))[0]
    return Vg, Fg, out


def render(V, F, colors, size, azim, dev):
    from pytorch3d.renderer import (FoVOrthographicCameras, HardPhongShader, MeshRasterizer, MeshRenderer,
                                    PointLights, RasterizationSettings, TexturesVertex, look_at_view_transform)
    from pytorch3d.structures import Meshes
    c = (V.max(0) + V.min(0)) / 2
    half = (V.max(0) - V.min(0)).max() / 2 * 1.05
    R, T = look_at_view_transform(dist=3.0, elev=0, azim=azim, at=((0, 0, 0),))
    cam = FoVOrthographicCameras(device=dev, R=R, T=T, min_x=-half, max_x=half, min_y=-half, max_y=half)
    light = PointLights(device=dev, location=cam.get_camera_center(), ambient_color=((0.6, 0.6, 0.6),),
                        diffuse_color=((0.4, 0.4, 0.4),), specular_color=((0.0, 0.0, 0.0),))
    r = MeshRenderer(MeshRasterizer(cam, RasterizationSettings(image_size=size, faces_per_pixel=1, bin_size=0)),
                     HardPhongShader(dev, cam, light))
    v = torch.tensor(V - c, dtype=torch.float32, device=dev)
    mesh = Meshes([v], [torch.tensor(F, device=dev)],
                  TexturesVertex(torch.tensor(colors, dtype=torch.float32, device=dev)[None]))
    img = r(mesh)[0].cpu().numpy()
    rgb = img[..., :3] * img[..., 3:] + (1 - img[..., 3:])
    return Image.fromarray((rgb.clip(0, 1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--econ", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--target", type=int, default=-1, help="index into the take's target frames")
    ap.add_argument("--methods", nargs="+", default=["econ_avatar_bodyJ", "ours"])
    ap.add_argument("--vmax", type=float, default=5.0, help="top of the colour scale (cm)")
    ap.add_argument("--azim", type=float, default=0.0)
    ap.add_argument("--size", type=int, default=360)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    jobs = {j["name"]: j for j in json.load(open(a.pairs))}
    cmap = matplotlib.colormaps["viridis"]
    tiles, stats = [], {}
    for name in a.names:
        job = jobs[name]
        frame = job["targets"][a.target]
        Vg, Fg, d = predict(job, frame, a, a.methods)
        row = [render(Vg, Fg, np.full((len(Vg), 3), 0.8), a.size, a.azim, dev)]
        for k in a.methods:
            row.append(render(Vg, Fg, cmap(np.clip(d[k] / a.vmax, 0, 1))[:, :3], a.size, a.azim, dev))
            stats[f"{name}/{k}"] = {"mean_cm": float(d[k].mean()), "over_2cm": float(100 * (d[k] > 2).mean())}
        tiles.append((f"{job['outfit']} {job['subject']}", row, d))
    # large column labels only; per-scan means go to the .json (and the figure caption)
    head, s = 60, a.size
    canvas = Image.new("RGB", (s * (len(a.methods) + 1), head + s * len(tiles)), "white")
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(["target scan"] + [SHORT.get(k, LABEL.get(k, k)) for k in a.methods]):
        draw.text((j * s + s // 2, head // 2), label, fill="black", font=ImageFont.truetype("DejaVuSans-Bold.ttf", 44),
                  anchor="mm")
    for i, (title, row, d) in enumerate(tiles):
        for j, im in enumerate(row):
            canvas.paste(im, (j * s, head + i * s))
    fig, ax = plt.subplots(figsize=(canvas.width / 100, 1.5), dpi=100)
    fig.colorbar(cm.ScalarMappable(matplotlib.colors.Normalize(0, a.vmax), cmap), cax=ax, orientation="horizontal")
    ax.tick_params(labelsize=32)
    ax.set_xlabel("distance (cm)", fontsize=32)
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.62, top=0.92)
    fig.canvas.draw()
    bar = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    full = Image.new("RGB", (canvas.width, canvas.height + bar.height), "white")
    full.paste(canvas, (0, 0))
    full.paste(bar, (0, canvas.height))
    full.save(a.out)
    with open(osp.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

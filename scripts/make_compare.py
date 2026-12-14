"""Examiner-facing comparison on 4D-DRESS: source photo once, then the real target scan, econ_avatar_bodyJ and ours.

All tiles of a target use the same camera (orthographic, front view, fixed from the target scan), the same
alignment and shading as eval_4ddress.py / make_heatmaps.py. Method tiles are the target scan coloured by its
distance to the re-posed surface on one fixed scale. The close-up zooms on the region where the two methods
differ most (smoothed over 5 cm neighbourhoods); --sign 1 picks where ours is better, -1 where it is worse.

Run from the ECON root with the econ environment active:
    python make_compare.py --repo <repo> --data <4D-DRESS> --econ <econ out> --smplx data/smpl_related/models \
        --pairs <pairs.json> --images <source photos> --results <repo>/results/4ddress \
        --name <take> --title "..." --out results/figures/4ddress_compare.png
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
from scipy.spatial import cKDTree  # noqa: E402


def font(size):
    try:
        return ImageFont.truetype(osp.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf"), size)
    except OSError:
        return ImageFont.load_default()


def view(V, F, colors, size, dev, c, half):
    from pytorch3d.renderer import (FoVOrthographicCameras, HardPhongShader, MeshRasterizer, MeshRenderer,
                                    PointLights, RasterizationSettings, TexturesVertex, look_at_view_transform)
    from pytorch3d.structures import Meshes
    R, T = look_at_view_transform(dist=3.0, elev=0, azim=0, at=((0, 0, 0),))
    cam = FoVOrthographicCameras(device=dev, R=R, T=T, min_x=-half, max_x=half, min_y=-half, max_y=half)
    light = PointLights(device=dev, location=cam.get_camera_center(), ambient_color=((0.6, 0.6, 0.6),),
                        diffuse_color=((0.4, 0.4, 0.4),), specular_color=((0.0, 0.0, 0.0),))
    r = MeshRenderer(MeshRasterizer(cam, RasterizationSettings(image_size=size, faces_per_pixel=1, bin_size=0)),
                     HardPhongShader(dev, cam, light))
    mesh = Meshes([torch.tensor(V - c, dtype=torch.float32, device=dev)], [torch.tensor(F, device=dev)],
                  TexturesVertex(torch.tensor(colors, dtype=torch.float32, device=dev)[None]))
    img = r(mesh)[0].cpu().numpy()
    return Image.fromarray(((img[..., :3] * img[..., 3:] + (1 - img[..., 3:])).clip(0, 1) * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--econ", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--results", required=True, help="folder with the take's evaluation json (pose angles)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--sign", type=int, default=1)
    ap.add_argument("--methods", nargs="+", default=["econ_avatar_bodyJ", "ours"])
    ap.add_argument("--vmax", type=float, default=3.0)
    ap.add_argument("--size", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, osp.join(a.repo, "scripts"))
    sys.path.insert(0, a.repo)
    import make_heatmaps as H
    from make_tables import LABEL

    dev = torch.device("cpu")
    job = {j["name"]: j for j in json.load(open(a.pairs))}[a.name]
    res = json.load(open(osp.join(a.results, a.name + ".json")))
    deg = {r["frame"]: r["pose_deg"] for r in res["rows"] if r["method"] == "ours"}
    cmap = matplotlib.colormaps["viridis"]
    grey = None
    data = []
    for fr in job["targets"]:
        Vg, Fg, d = H.predict(job, fr, a, a.methods)
        data.append((fr, Vg, Fg, d))
        print("frame", fr, {k: round(float(v.mean()), 2) for k, v in d.items()}, flush=True)

    # close-up: target and scan neighbourhood where the methods differ most
    best = None
    for i, (fr, Vg, Fg, d) in enumerate(data):
        diff = a.sign * (d[a.methods[0]] - d[a.methods[1]]) / 100
        tree = cKDTree(Vg)
        sm = np.array([diff[n].mean() for n in tree.query_ball_point(Vg[::7], 0.05)])
        j = int(sm.argmax())
        if best is None or sm[j] > best[0]:
            best = (float(sm[j]), i, Vg[::7][j])
    _, ci, cc = best

    s = a.size
    rows = ["Target scan"] + [LABEL.get(k, k).replace(" (released)", "") for k in a.methods]
    lw, top, gap = 240, 104, 26
    ncol = len(data)
    photo = Image.open(osp.join(a.images, a.name + ".png")).convert("RGB")
    ph = int(photo.height * (3 * s) / photo.height)
    photo = photo.resize((int(photo.width * ph / photo.height), ph))
    W = photo.width + 20 + lw + ncol * s + 10
    H_ = top + 3 * s + gap + 44 + s + 30
    img = Image.new("RGB", (W, H_), "white")
    dr = ImageDraw.Draw(img)
    dr.text((10, 8), a.title, fill="black", font=font(16))
    dr.text((10, 32), f"{a.name}; same orthographic front camera, scale and alignment in every tile;", fill="black", font=font(12))
    dr.text((10, 50), "error = distance from each target-scan vertex to the re-posed surface", fill="black", font=font(12))
    x0 = photo.width + 20
    img.paste(photo, (10, top))
    dr.text((10, top - 18), f"Source photo (input to both methods)", fill="black", font=font(12))
    for r, lab in enumerate(rows):
        dr.text((x0 + 4, top + r * s + s // 2 - 8), lab, fill="black", font=font(13))
    for c, (fr, Vg, Fg, d) in enumerate(data):
        ctr = (Vg.max(0) + Vg.min(0)) / 2
        half = (Vg.max(0) - Vg.min(0)).max() / 2 * 1.05
        dr.text((x0 + lw + c * s + 4, top - 38), f"target pose {c + 1}: scan frame {fr}", fill="black", font=font(12))
        dr.text((x0 + lw + c * s + 4, top - 22), f"pose change {deg[fr]:.0f} deg from source", fill="black", font=font(12))
        tiles = [view(Vg, Fg, np.full((len(Vg), 3), 0.8), s, dev, ctr, half)]
        for k in a.methods:
            tiles.append(view(Vg, Fg, cmap(np.clip(d[k] / a.vmax, 0, 1))[:, :3], s, dev, ctr, half))
        for r, t in enumerate(tiles):
            img.paste(t, (x0 + lw + c * s, top + r * s))
            if r:
                dr.text((x0 + lw + c * s + 4, top + r * s + 4), f"mean {d[a.methods[r - 1]].mean():.2f} cm",
                        fill="black", font=font(12))
    # close-up row
    y = top + 3 * s + gap
    fr, Vg, Fg, d = data[ci]
    dr.text((10, y - 2), f"Close-up (zoom x5) on target pose {ci + 1} (frame {fr}): region where the two methods differ most "
            f"({'ours better' if a.sign > 0 else 'ours worse'}, 5 cm neighbourhood average)", fill="black", font=font(13))
    y += 44
    zh = 0.2
    zoom = [view(Vg, Fg, np.full((len(Vg), 3), 0.8), s, dev, cc, zh)]
    for k in a.methods:
        zoom.append(view(Vg, Fg, cmap(np.clip(d[k] / a.vmax, 0, 1))[:, :3], s, dev, cc, zh))
    for r, t in enumerate(zoom):
        img.paste(t, (x0 + lw + r * s, y))
        dr.text((x0 + lw + r * s + 4, y - 20), rows[r], fill="black", font=font(12))
    # colour bar
    fig, ax = plt.subplots(figsize=(4.2, 1.0), dpi=100)
    fig.colorbar(cm.ScalarMappable(matplotlib.colors.Normalize(0, a.vmax), cmap), cax=ax, orientation="horizontal",
                 label="distance to re-posed surface (cm), fixed scale")
    fig.subplots_adjust(left=0.06, right=0.94, bottom=0.5, top=0.92)
    fig.canvas.draw()
    bar = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    img.paste(bar, (10, y + 20))
    img.save(a.out)
    stats = {str(fr): {k: float(d[k].mean()) for k in a.methods} for fr, _, _, d in data}
    stats["closeup_frame"] = fr
    stats["closeup_centre_m"] = [float(v) for v in cc]
    json.dump(stats, open(osp.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(a.out, img.size)


if __name__ == "__main__":
    main()

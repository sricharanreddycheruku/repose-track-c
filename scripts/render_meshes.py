"""Render meshes side by side (front and side view, shaded) into one PNG.

    python scripts/render_meshes.py out.png a.ply b.ply ... [--labels A B ...] [--views 0 90] [--flip]
"""
import argparse

import numpy as np
import torch
import trimesh
from PIL import Image, ImageDraw
from pytorch3d.renderer import (FoVOrthographicCameras, HardPhongShader, MeshRasterizer, MeshRenderer,
                                PointLights, RasterizationSettings, TexturesVertex, look_at_view_transform)
from pytorch3d.structures import Meshes


def render(meshes, views=(0, 90), size=512, device="cuda", pad=1.05):
    allV = np.concatenate([m.vertices for m in meshes])
    center = (allV.max(0) + allV.min(0)) / 2
    half = (allV.max(0) - allV.min(0)).max() / 2 * pad
    raster = RasterizationSettings(image_size=size, faces_per_pixel=1, bin_size=0)
    rows = []
    for az in views:
        R, T = look_at_view_transform(dist=3.0, elev=0, azim=az, at=((0, 0, 0),))
        cam = FoVOrthographicCameras(device=device, R=R, T=T, min_x=-half, max_x=half, min_y=-half, max_y=half)
        light = PointLights(device=device, location=cam.get_camera_center())
        r = MeshRenderer(MeshRasterizer(cam, raster), HardPhongShader(device, cam, light))
        row = []
        for m in meshes:
            v = torch.tensor(m.vertices - center, dtype=torch.float32, device=device)
            f = torch.tensor(np.asarray(m.faces), dtype=torch.int64, device=device)
            tex = TexturesVertex(torch.full_like(v, 0.75)[None])
            img = r(Meshes([v], [f], tex))[0, ..., :3].clamp(0, 1).cpu().numpy()
            row.append((img * 255).astype(np.uint8))
        rows.append(np.concatenate(row, 1))
    return np.concatenate(rows, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("meshes", nargs="+")
    ap.add_argument("--labels", nargs="*")
    ap.add_argument("--views", nargs="*", type=float, default=[0, 90])
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--flip", action="store_true", help="meshes are in ECON's camera frame (y down)")
    a = ap.parse_args()
    meshes = [trimesh.load(p, process=False) for p in a.meshes]
    if a.flip:
        for m in meshes:
            m.vertices = m.vertices * np.array([1.0, -1.0, -1.0])
    img = Image.fromarray(render(meshes, a.views, a.size))
    if a.labels:
        d = ImageDraw.Draw(img)
        for i, t in enumerate(a.labels):
            d.text((i * a.size + 8, 8), t, fill=(0, 0, 0))
    img.save(a.out)


if __name__ == "__main__":
    main()

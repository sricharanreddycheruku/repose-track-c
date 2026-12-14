"""GT-body penetration fields: a shell outside the body scores ~0, a shell inside it ~100."""
import os.path as osp
import sys

import numpy as np
import trimesh

sys.path.insert(0, osp.join(osp.dirname(osp.dirname(osp.abspath(__file__))), "scripts"))
from eval_wild import gt_scores  # noqa: E402


def sphere(r):
    m = trimesh.creation.icosphere(subdivisions=3, radius=r)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def test_gt_pen_outside_and_inside():
    Bg, Fb = sphere(1.0)
    W = np.zeros((len(sphere(1.05)[0]), 55))
    W[:, 3] = 1.0                                   # all vertices on the spine: every face is cloth
    out = gt_scores(*sphere(1.05), Bg, Fb, W)
    assert out["gt_penetration"] < 1e-6 and out["gt_penetration_vtx"] < 1e-6 and out["gt_penetration_cloth"] < 1e-6
    inn = gt_scores(*sphere(0.95), Bg, Fb, W)
    assert inn["gt_penetration"] > 99 and inn["gt_penetration_vtx"] > 99 and inn["gt_penetration_cloth"] > 99
    assert "gt_penetration_cloth" not in gt_scores(*sphere(1.05), Bg, Fb)

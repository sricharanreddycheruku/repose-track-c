"""Calibrated offset along the target body's outward normal (Round 22, ours_r22_cal).

The offset table is fitted on 4D-DRESS DEV people only (scripts/r22_cal_fit.py -> repose/data/offset_cal.json):
per body part two ridge parameters b0, b1 for the signed distance from the re-posed surface to the scan along the
body normal, delta = b0 + b1 * min(g, 45) / 45 with g the rotation (deg) of the dominant joint between the source and
the target pose. It is applied to vertices whose anchoring weight lies in [alpha_lo, alpha_hi).
"""
import json
import os.path as osp

import numpy as np


PARTS = {"torso": [0, 3, 6, 9, 13, 14], "head": [12, 15, 22, 23, 24], "thigh": [1, 2],
         "shin": [4, 5, 7, 8, 10, 11], "upper_arm": [16, 17], "forearm": [18, 19, 20, 21] + list(range(25, 55))}
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15]
                   + [20, 25, 26, 20, 28, 29, 20, 31, 32, 20, 34, 35, 20, 37, 38]
                   + [21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53])
ANGLE_CAP = 45.0
_TABLE = osp.join(osp.dirname(osp.abspath(__file__)), "data", "offset_cal.json")


def load(path=None):
    with open(path or _TABLE) as fh:
        return json.load(fh)


def part_index():
    lab = np.full(55, -1)
    for i, js in enumerate(PARTS.values()):
        lab[js] = i
    return lab


def joint_angles(body_src, body_tgt):
    """Rotation angle (deg) of every joint's local rotation between the two poses."""
    from .geometry import as_np
    out = []
    for G in (as_np(body_src.G), as_np(body_tgt.G)):
        R = G[:, :3, :3]
        P = np.where(PARENTS[:, None, None] >= 0, R[np.maximum(PARENTS, 0)], np.eye(3))
        out.append(np.einsum("jba,jbc->jac", P, R))
    d = np.einsum("jba,jbc->jac", out[0], out[1])
    return np.degrees(np.arccos(np.clip((np.trace(d, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0)))


def offset_cal(Y, W, alpha, body_src, body_tgt, cal=None):
    """Y_i += delta(part, angle) n_i for anchoring weights in [alpha_lo, alpha_hi); n: outward normal of the target body."""
    from .geometry import as_np, closest_on_mesh, face_normals
    cal = cal or load()
    j = np.asarray(W).argmax(1)
    lab = part_index()[j]
    ang = np.minimum(joint_angles(body_src, body_tgt)[j], ANGLE_CAP) / ANGLE_CAP
    delta = np.zeros(len(Y))
    for i, name in enumerate(PARTS):
        c = cal["parts"].get(name)
        if c is not None:
            delta = np.where(lab == i, c["b0"] + c["b1"] * ang, delta)
    a = np.asarray(alpha)
    delta = np.where((a >= cal["alpha_lo"]) & (a < cal["alpha_hi"]), delta, 0.0)
    if not delta.any():
        return Y
    Vb = as_np(body_tgt.verts).astype(np.float64)
    fid = closest_on_mesh(Y, Vb, body_tgt.faces)[1]
    return Y + delta[:, None] * face_normals(Vb, body_tgt.faces)[fid]

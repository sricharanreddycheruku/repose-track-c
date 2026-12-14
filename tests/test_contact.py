"""Contact decision: keep the attachment, withhold it, or cut a supported false bridge."""
import os
from dataclasses import asdict, replace

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from repose import body as B
from repose.geometry import signed_distance, uniform_laplacian
from repose.pipeline import PRESETS, PRESETS_R26A, repose
from repose.skinning import GROUP_NAMES, cut_bridges, nonneg_conductance, skin, supported_bridges

MODEL_DIR = os.environ.get("SMPLX_DIR", os.path.expanduser("~/3dcv/ECON/data/smpl_related/models"))
needs_model = pytest.mark.skipif(not os.path.isdir(os.path.join(MODEL_DIR, "smplx")),
                                 reason="SMPL-X model files not found (set SMPLX_DIR)")
L_LEG, R_LEG = GROUP_NAMES.index("l_leg"), GROUP_NAMES.index("r_leg")


def one_face(d_a, d_b, posed_gap=0.02, rest_gap=0.10):
    """A face whose corners lie in the two leg groups, at distance d_a / d_b from them, with an accidental contact."""
    F = np.array([[0, 1, 2], [3, 4, 5]])     # the second face is elsewhere on the torso
    n, ng = 6, len(GROUP_NAMES)
    D = np.full((n, ng), 1.0)
    D[:3, L_LEG], D[:3, R_LEG] = d_a, d_b
    P, R = np.zeros((n, ng, 3)), np.zeros((n, ng, 3))
    P[:, R_LEG, 0], R[:, R_LEG, 0] = posed_gap, rest_gap
    group = np.array([L_LEG, R_LEG, R_LEG, 0, 0, 0])
    return F, {"group": group, "dgrp": D, "P": P, "P_rest": R}


def test_reviewer_counterexample_is_not_cut():
    # d1 = 12 cm, d2 = 12.5 cm: within 2 cm of each other, accidental, but far from both groups
    F, info = one_face(0.12, 0.125)
    assert not supported_bridges(F, info).any()
    # inside the 5 cm gate but beyond tau_near: the old rule cuts it, the new one does not
    F, info = one_face(0.04, 0.045)
    assert not supported_bridges(F, info).any()
    V = np.r_[np.eye(3), np.eye(3) + 1.0]
    _, F2, _, _ = cut_bridges(V, F, info["group"], info["P"], info["P_rest"], np.ones(6, bool))
    assert not (np.sort(np.reshape(F2, (-1, 3)), 1) == [0, 1, 2]).all(1).any()
    # close to both groups: a supported bridge
    F, info = one_face(0.01, 0.015)
    assert supported_bridges(F, info).tolist() == [True, False]
    # same distances, but the two groups are no further apart at rest: an anatomical joint, kept
    F, info = one_face(0.01, 0.015, rest_gap=0.03)
    assert not supported_bridges(F, info).any()


def test_nonneg_conductance():
    L = sp.csr_matrix(np.array([[1.0, -1.5, 0.5], [-1.5, 2.0, -0.5], [0.5, -0.5, 0.0]]))
    C = nonneg_conductance(L).toarray()
    off = C - np.diag(np.diag(C))
    assert (off <= 0).all() and np.allclose(C.sum(1), 0) and np.isclose(C[0, 1], -1.5) and C[0, 2] == 0


def test_r26a_presets_off_by_default():
    base = asdict(PRESETS["ours"])
    assert base["contact_rule"] == "r19" and base["contact_veto"] and base["contact_cut"]
    assert not any(k in PRESETS for k in PRESETS_R26A)
    diff = {k: {n for n, v in asdict(c).items() if v != base[n]} for k, c in PRESETS_R26A.items()}
    assert diff == {"ours_r26a_none": {"contact_rule", "contact_veto", "contact_cut"},
                    "ours_r26a_veto": {"contact_rule", "contact_cut"},
                    "ours_r26a_cut": {"contact_rule", "contact_veto"},
                    "ours_r26a_full": {"contact_rule"},
                    "ours_r26a_parts": {"contact_rule", "contact_veto"},
                    "ours_r26a_abd": {"weights", "contact"},
                    "ours_r26a_veto19": {"contact_cut"},
                    "ours_r26a_cut19": {"contact_veto"}}


# ------------------------------------------------------------------------ shells on a real body
def shell(body, extra=None, offset=0.015, h=0.01):
    """Closed surface at ``offset`` around the body (fused where body parts are closer than 2 offset), united
    with the solid ``extra`` (signed distance function of points, negative inside)."""
    import trimesh
    from skimage.measure import marching_cubes
    V = body.verts.numpy().astype(np.float64)
    lo, hi = V.min(0) - 0.08, V.max(0) + 0.08
    g = [np.arange(lo[i], hi[i], h) for i in range(3)]
    P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    d = signed_distance(P, V, body.faces)[0] - offset
    if extra is not None:
        d = np.minimum(d, extra(P))
    v, f, _, _ = marching_cubes(d.reshape([len(x) for x in g]), level=0.0, spacing=(h, h, h))
    m = max(trimesh.Trimesh(v + lo, f[:, ::-1]).split(only_watertight=False), key=lambda c: len(c.faces))
    F = np.asarray(m.faces)
    return m.vertices, (F[:, ::-1].copy() if m.volume < 0 else F)


def long_edges(Y, F, X, ratio=5):
    _, E = uniform_laplacian(len(Y), F)
    r = np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1) / np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    return int((r > ratio).sum())


@pytest.fixture(scope="module")
def model():
    return B.load_model(MODEL_DIR)


@pytest.fixture(scope="module")
def fused(model):
    """Arms down against the torso, hands at the hips, shell fused there; the target raises the arms."""
    down = torch.zeros(55, 3)
    down[16, 2], down[17, 2] = -1.25, 1.25
    down[1, 2], down[2, 2] = 0.05, -0.05
    up = down.clone()
    up[16, 2], up[17, 2] = 0.2, -0.2
    src, tgt = B.forward(model, torch.zeros(10), down), B.forward(model, torch.zeros(10), up)
    return src, tgt, shell(src)


@needs_model
def test_fusion_is_cut(model, fused):
    """A genuine arm-torso / hand-hip fusion must be cut: no long edges after raising the arms, still closed."""
    import trimesh
    src, tgt, (X, F) = fused
    W = model.lbs_weights.numpy()
    base = replace(PRESETS["full"], contact_rule="r26")
    out = {}
    for k, cfg in {"none": replace(base, contact_veto=False, contact_cut=False), "veto": replace(base, contact_cut=False),
                   "full": base}.items():
        Y, F2, info = repose(X, F, src, tgt, W, cfg)
        out[k] = (long_edges(Y, F2, info["X"]), info, trimesh.Trimesh(Y, F2, process=False).is_watertight)
    assert out["none"][0] > 100
    n, info, watertight = out["full"]
    assert n < 10 and info["n_bridge"] > 0 and watertight
    # veto alone keeps the mesh: same faces, ambiguous vertices are unknowns of the inpainting
    veto = out["veto"][1]
    assert "patch" not in veto and veto["ambiguous"].any() and not veto["confident"][veto["ambiguous"]].any()


@needs_model
def test_weights_rows_and_same_side_caps(model, fused):
    src, _, (X, F) = fused
    W_body = model.lbs_weights.numpy()
    from repose.skinning import body_face_groups, joint_to_group
    X2, F2, W, info = skin(X, F, src, W_body, rule="r26")
    assert W.min() >= -1e-9 and np.abs(W.sum(1) - 1).max() < 1e-6
    caps = info["patch"]
    assert caps.any() and info["confident"][caps].all()
    assert (body_face_groups(W_body, src.faces)[info["fid"][caps]] == info["group"][caps]).all()
    assert (joint_to_group()[W[caps].argmax(1)] == info["group"][caps]).mean() > 0.95


@needs_model
def test_skirt_between_legs_is_kept(model):
    """Legs together under a skirt: the panel in front of and behind the thighs is within the 5 cm gate of both
    legs but not within tau_near of both, so it is kept (the pressed thighs below the hem are a real fusion)."""
    pose = torch.zeros(55, 3)
    pose[16, 2], pose[17, 2] = -0.6, 0.6                # arms away from the body
    pose[1, 2], pose[2, 2] = -0.12, 0.12                # thighs pressed together
    src = B.forward(model, torch.zeros(10), pose)
    tgt = B.forward(model, torch.zeros(10), torch.zeros(55, 3))
    J = src.joints.numpy()
    c = 0.5 * (J[1] + J[2])
    V = src.verts.numpy()
    thigh = (V[:, 1] < J[1, 1]) & (V[:, 1] > J[4, 1] + 0.1)
    ax = np.abs(V[thigh, 0] - c[0]).max() + 0.012
    az = np.abs(V[thigh, 2] - c[2]).max() + 0.04

    def skirt(P):
        r = np.sqrt(((P[:, 0] - c[0]) / ax) ** 2 + ((P[:, 2] - c[2]) / az) ** 2) - 1
        y = np.maximum(P[:, 1] - J[0, 1], J[4, 1] + 0.12 - P[:, 1])
        return np.maximum(r * min(ax, az), y)

    X, F = shell(src, skirt)
    W = model.lbs_weights.numpy()
    def wall(faces):   # panel faces, away from the hem (where the skirt meets the pressed thighs) and the waist
        m = X[faces].mean(1)
        return (np.abs(skirt(m)) < 0.01) & (m[:, 1] > J[4, 1] + 0.14) & (m[:, 1] < J[0, 1] - 0.02)
    _, _, _, info = skin(X, F, src, W, rule="r26")
    assert wall(F).sum() > 1000 and not wall(info["bridge"]).any()

"""Formulation checks: the skinning map, source-pose identity, rigid-motion equivariance, transport guards, diagnostics."""
import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

from repose import body as B
from repose.deform import (_min_rotation, anchor_blend, anchor_frame, anchored, anchored_normal, dqs, lbs,
                           resolve_penetration)
from repose.geometry import closest_on_mesh, vertex_normals
from repose.pipeline import PRESETS, repose

MODEL_DIR = os.environ.get("SMPLX_DIR", os.path.expanduser("~/3dcv/ECON/data/smpl_related/models"))
has_model = os.path.isdir(os.path.join(MODEL_DIR, "smplx"))


def rigid(rng, t_scale=0.3):
    T = np.eye(4)
    T[:3, :3] = Rotation.random(random_state=rng.integers(1 << 30)).as_matrix()
    T[:3, 3] = t_scale * rng.standard_normal(3)
    return T


def toy(rng, joints=3, n_cloth=400):
    """Icosphere body with smooth weights on ``joints`` joints, relative transforms R, cloth near the body."""
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    dirs = rng.standard_normal((joints, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    W = np.exp(12.0 * V @ dirs.T)
    W /= W.sum(1, keepdims=True)
    R = np.stack([rigid(rng) for _ in range(joints)])
    n = vertex_normals(V, F)
    idx = rng.integers(0, len(V), n_cloth)
    tang = rng.standard_normal((n_cloth, 3))
    tang -= (tang * n[idx]).sum(1, keepdims=True) * n[idx]
    X = V[idx] + rng.uniform(0.002, 0.03, (n_cloth, 1)) * n[idx] + 0.01 * tang
    return V, F, W, R, X


def make_body(V, F):
    return SimpleNamespace(verts=V, faces=F)


def toy_anchor(V, F, X):
    d, fid, bary, _ = closest_on_mesh(X, V, F)
    return dict(dist=d, fid=fid, bary=bary)


# ----------------------------------------------------------------------------------------- the skinning map
def test_lbs_is_blended_relative_transform_not_blended_inverse():
    rng = np.random.default_rng(0)
    V, F, W, R, X = toy(rng)
    Gs = np.stack([rigid(rng) for _ in range(len(R))])
    Gt = np.stack([Rt @ G for Rt, G in zip(R, Gs)])               # G_t G_s^-1 = R
    Rel = Gt @ np.linalg.inv(Gs)
    T = np.einsum("nj,jab->nab", W, Rel)
    want = np.einsum("nab,nb->na", T[:, :3, :3], X[:1].repeat(len(W), 0)) + T[:, :3, 3]
    got = lbs(X[:1].repeat(len(W), 0), W, Rel)
    assert np.abs(got - want).max() < 1e-12
    Ms, Mt = np.einsum("nj,jab->nab", W, Gs), np.einsum("nj,jab->nab", W, Gt)
    Xh = np.concatenate([X[:1].repeat(len(W), 0), np.ones((len(W), 1))], 1)
    unpose = np.einsum("nab,nb->na", Mt @ np.linalg.inv(Ms), Xh)[:, :3]
    assert np.abs(unpose - got).max() > 1e-3                         # the two maps differ where weights blend
    one = np.zeros_like(W)
    one[:, 1] = 1.0                                                  # a single joint: both maps agree
    Ms1, Mt1 = np.einsum("nj,jab->nab", one, Gs), np.einsum("nj,jab->nab", one, Gt)
    u1 = np.einsum("nab,nb->na", Mt1 @ np.linalg.inv(Ms1), Xh)[:, :3]
    assert np.abs(u1 - lbs(X[:1].repeat(len(W), 0), one, Rel)).max() < 1e-9


@pytest.mark.parametrize("fn", [lbs, dqs])
def test_source_pose_identity_and_global_rigid_equivariance(fn):
    rng = np.random.default_rng(1)
    V, F, W, R, X = toy(rng)
    I = np.tile(np.eye(4), (len(R), 1, 1))
    Wx = np.tile(W[:1], (len(X), 1))
    assert np.abs(fn(X, Wx, I) - X).max() < 1e-9
    Rg = rigid(rng, 1.0)
    Rp = Rg @ R @ np.linalg.inv(Rg)                                   # the same motion seen from a rotated, shifted world
    Xp = X @ Rg[:3, :3].T + Rg[:3, 3]
    out, out_p = fn(X, Wx, R), fn(Xp, Wx, Rp)
    assert np.abs(out_p - (out @ Rg[:3, :3].T + Rg[:3, 3])).max() < 1e-9


@pytest.mark.parametrize("joints", [1, 3])
def test_rigid_single_motion_transport_exact(joints):
    """Every joint moves by the same rigid motion: lbs, dqs and both anchored rules reproduce it for any offset."""
    rng = np.random.default_rng(2)
    V, F, W, _, X = toy(rng, joints)
    T = rigid(rng, 0.5)
    R = np.tile(T, (joints, 1, 1))
    Vt = V @ T[:3, :3].T + T[:3, 3]
    want = X @ T[:3, :3].T + T[:3, 3]
    src, tgt = make_body(V, F), make_body(Vt, F)
    info = toy_anchor(V, F, X)
    assert np.abs(lbs(X, np.tile(W[:1], (len(X), 1)), R) - want).max() < 1e-9
    assert np.abs(dqs(X, np.tile(W[:1], (len(X), 1)), R) - want).max() < 1e-9
    assert np.abs(anchored(X, info, src, tgt, W, R) - want).max() < 1e-9
    nrm = vertex_normals(V, F)
    Xn = V + 0.01 * nrm                                                # a purely normal offset: the normal rule is exact too
    info_n = toy_anchor(V, F, Xn)
    assert np.abs(anchored_normal(Xn, info_n, src, tgt, W, R) - (Xn @ T[:3, :3].T + T[:3, 3])).max() < 5e-4


def test_global_rigid_equivariance_of_transport():
    rng = np.random.default_rng(3)
    V, F, W, R, X = toy(rng)
    Vt = lbs(V, W, R)
    src, tgt = make_body(V, F), make_body(Vt, F)
    Rg = rigid(rng, 1.0)
    Rp = Rg @ R @ np.linalg.inv(Rg)
    g = lambda P: P @ Rg[:3, :3].T + Rg[:3, 3]
    src2, tgt2 = make_body(g(V), F), make_body(g(Vt), F)
    info, info2 = toy_anchor(V, F, X), toy_anchor(g(V), F, g(X))
    assert np.abs(anchored(g(X), info2, src2, tgt2, W, Rp) - g(anchored(X, info, src, tgt, W, R))).max() < 1e-9
    assert np.abs(anchored_normal(g(X), info2, src2, tgt2, W, Rp) - g(anchored_normal(X, info, src, tgt, W, R))).max() < 1e-9


def test_anchor_frame_is_a_proper_rotation_and_independent_of_vertex_order():
    rng = np.random.default_rng(4)
    V, F, W, R, X = toy(rng)
    for r in R:                                                        # moderate rotations (quaternions within one face agree)
        r[:3, :3] = Rotation.from_rotvec(0.4 * rng.standard_normal(3)).as_matrix()
    Vt = lbs(V, W, R)
    info = toy_anchor(V, F, X)
    src, tgt = make_body(V, F), make_body(Vt, F)
    _, _, Q = anchor_frame(info, src, tgt, W, R)
    assert np.abs(Q @ Q.transpose(0, 2, 1) - np.eye(3)).max() < 1e-9 and np.allclose(np.linalg.det(Q), 1.0)
    F2 = F[:, [1, 2, 0]]                                               # roll each triangle: a different reference vertex
    info2 = dict(info, bary=info["bary"][:, [1, 2, 0]])
    _, _, Q2 = anchor_frame(info2, make_body(V, F2), make_body(Vt, F2), W, R)
    assert np.abs(Q - Q2).max() < 1e-9


def test_min_rotation_near_opposite_is_a_rotation():
    a = np.array([[0, 0, 1.0], [0, 0, 1.0], [1.0, 0, 0]])
    b = np.array([[0, 0, -1.0], [1e-4, 0, -1.0], [0.6, 0.8, 0]])
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    M = _min_rotation(a, b)
    assert np.isfinite(M).all()
    assert np.abs(M @ M.transpose(0, 2, 1) - np.eye(3)).max() < 1e-6
    assert np.abs(np.einsum("nab,nb->na", M[2:], a[2:]) - b[2:]).max() < 1e-9


def test_anchor_blend_in_unit_interval():
    rng = np.random.default_rng(5)
    V, F, W, R, X = toy(rng)
    d = rng.uniform(0, 0.2, len(V))
    a = anchor_blend(V, F, d)
    assert a.min() >= 0.0 and a.max() <= 1.0 + 1e-12


# ------------------------------------------------------------------------------------------- diagnostics
def _toy_collision():
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.1)
    V, F = np.asarray(m.vertices), np.asarray(m.faces)
    Y = V * 1.0 + 0.0
    body = SimpleNamespace(verts=torch.as_tensor(V * 0.0 + (V * 1.0)), faces=F)
    Yc = (V * 1.02)                                                    # cloth 2 mm outside a radius 0.1 sphere...
    Yc[: len(Yc) // 4] *= 0.9                                          # ...with a quarter pushed 1 cm inside
    return Yc, F, body, np.full(len(V), np.inf)


def test_refinement_diag_is_neutral_and_reports_convention():
    Y, F, body, margin = _toy_collision()
    y0 = resolve_penetration(Y, F, body, margin, iters=20, eps=0.002)
    dg = {}
    y1 = resolve_penetration(Y, F, body, margin, iters=20, eps=0.002, diag=dg)
    assert np.array_equal(y0, y1)
    assert dg["stop"] in ("converged", "cap") and dg["iters_run"] == len(dg["trace"])
    assert dg["floor"].max() <= 0.002 + 1e-12
    assert dg["trace"][0]["free"] > 0 and dg["trace"][0]["r_max"] > 0.005
    if dg["stop"] == "converged":
        from repose.geometry import signed_distance
        s = signed_distance(y1, body.verts, F)[0]
        free = ~dg["stuck"]
        assert (s[free] >= dg["floor"][free] - 2e-5).all()


def test_cloth_solve_diag_is_neutral():
    from repose.physics import Cloth, solve
    Y, F, body, margin = _toy_collision()
    X = Y.copy()
    cloth = Cloth(X, F)
    alpha = np.full(len(X), 0.5)
    floor = np.minimum(margin, 0.002)
    a = solve(cloth, Y, alpha, body, floor, iters=4)
    dg = {}
    b = solve(cloth, Y, alpha, body, floor, iters=4, log=dg)
    assert np.array_equal(a, b)
    assert len(dg["rounds"]) == 4 and np.isfinite(dg["strain_max"]) and dg["k_att_max"] >= dg["k_att_min"]


# ---------------------------------------------------------------------------------- SMPL-X, whole pipeline
pytestmark_model = pytest.mark.skipif(not has_model, reason="SMPL-X model files not found (set SMPLX_DIR)")


def _pose(arm=0.0, elbow=0.0):
    pose = torch.zeros(55, 3)
    pose[16, 2], pose[17, 2] = -0.6, 0.6
    pose[18, 1] = elbow
    pose[16, 1] = arm
    return pose


@pytest.fixture(scope="module")
def model():
    return B.load_model(MODEL_DIR)


@pytest.fixture(scope="module")
def smplx_pair(model):
    betas = torch.zeros(10)
    src = B.forward(model, betas, _pose(), transl=[0.1, 0.2, 0.3])
    tgt = B.forward(model, betas, _pose(elbow=-1.2), transl=[0.1, 0.2, 0.3])
    V = src.verts.numpy().astype(np.float64)
    X = V + 0.01 * vertex_normals(V, src.faces)
    return src, tgt, model.lbs_weights.numpy(), X, src.faces


@pytestmark_model
def test_smplx_single_joint_motion_is_rigid_on_the_forearm_and_hand(smplx_pair):
    src, tgt, Wb, X, F = smplx_pair
    R = (tgt.G.double() @ torch.linalg.inv(src.G.double())).numpy()
    sub = [18, 20] + list(range(25, 40))                               # left elbow joint, wrist, left-hand finger joints
    v = np.flatnonzero(Wb[:, sub].sum(1) > 1 - 1e-6)
    assert len(v) > 200
    want = X[v] @ R[18, :3, :3].T + R[18, :3, 3]
    assert np.abs(lbs(X[v], Wb[v], R) - want).max() < 1e-5
    assert np.abs(dqs(X[v], Wb[v], R) - want).max() < 1e-5


@pytestmark_model
def test_smplx_source_pose_identity_through_the_pipeline(smplx_pair):
    src, _, Wb, X, F = smplx_pair
    tgt = B.BodyState(src.verts.clone(), src.joints.clone(), src.G.clone(), src.faces, src.pose_offsets)
    for name in ("full",):
        cfg = replace(PRESETS[name], max_edge=0.0, phys=False)
        Y, F2, info = repose(X, F, src, tgt, Wb, cfg)
        assert np.abs(Y - info["X"]).max() < 1e-5, name


@pytestmark_model
def test_smplx_global_rigid_equivariance_through_the_pipeline(smplx_pair):
    src, tgt, Wb, X, F = smplx_pair
    rng = np.random.default_rng(6)
    Tg = rigid(rng, 0.5)
    Tt = torch.as_tensor(Tg, dtype=torch.float32)
    Rg = Tt[:3, :3]

    def move(b):
        return B.BodyState(b.verts @ Rg.T + Tt[:3, 3], b.joints @ Rg.T + Tt[:3, 3], Tt @ b.G, b.faces, b.pose_offsets @ Rg.T)
    cfg = replace(PRESETS["full"], max_edge=0.0, phys=False)
    Y, _, info = repose(X, F, src, tgt, Wb, cfg)
    Y2, _, info2 = repose(X @ Tg[:3, :3].T + Tg[:3, 3], F, move(src), move(tgt), Wb, cfg)
    assert np.abs(Y2 - (Y @ Tg[:3, :3].T + Tg[:3, 3])).max() < 5e-4

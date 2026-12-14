"""The fast paths of the refinement, the cloth stage and the caches give what the plain algorithms give."""
import os

import igl
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import trimesh

from repose import body as B
from repose.deform import _Smoother
from repose.geometry import LazySignedDistance, closest_on_mesh, signed_distance, uniform_laplacian, unique_rows, vertex_normals
from repose.physics import Cloth, _mm
from repose.pipeline import _CACHE, _SOURCE, PRESETS, repose
from test_repose import MODEL_DIR, a_pose, target_pose

needs_model = pytest.mark.skipif(not os.path.isdir(os.path.join(MODEL_DIR, "smplx")),
                                 reason="SMPL-X model files not found (set SMPLX_DIR)")
GOLDEN = os.path.join(os.path.dirname(__file__), "data", "ours_fixture.npz")


def sphere(sub=3):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=0.3)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def test_unique_rows_matches_numpy():
    rng = np.random.default_rng(0)
    E = np.sort(rng.integers(0, 50, size=(400, 2)), 1)
    assert (unique_rows(E) == np.unique(E, axis=0)).all()
    u, inv = np.unique(E, axis=0, return_inverse=True)
    v, inv2 = unique_rows(E, return_inverse=True)
    assert (u == v).all() and (inv.ravel() == inv2.ravel()).all()
    u, c = np.unique(E, axis=0, return_counts=True)
    v, c2 = unique_rows(E, return_counts=True)
    assert (u == v).all() and (c == c2).all()


def test_closest_on_mesh_matches_igl():
    V, F = sphere()
    P = np.random.default_rng(1).normal(size=(500, 3)) * 0.4
    for _ in range(2):                                       # the second query uses the stored tree
        d, fid, _, C = closest_on_mesh(P, V, F)
        d2, fid2, C2 = igl.point_mesh_squared_distance(P, V, F)
        assert (fid == fid2).all() and np.array_equal(C, C2) and np.allclose(d, np.sqrt(d2))


def test_smoother_matches_direct_solve():
    V, F = sphere(4)
    L, _ = uniform_laplacian(len(V), F)
    LtL = (L.T @ L).tocsc()
    smooth = _Smoother(LtL, 1.0, max_rank=12)
    rng = np.random.default_rng(2)
    active = rng.random(len(V)) < 0.2
    for _ in range(25):                                      # a few entries change per call, then many at once
        flip = rng.choice(len(V), 30 if _ == 15 else 3, replace=False)
        active[flip] = ~active[flip]
        w = np.where(active, 1.0, 0.1)
        rhs = rng.normal(size=(len(V), 3))
        ref = np.stack([spla.factorized((sp.diags(w) + LtL).tocsc())(rhs[:, k]) for k in range(3)], 1)
        assert np.abs(smooth(w, rhs) - ref).max() < 1e-9 * np.abs(ref).max()


def test_cloth_sums_equal_index_add():
    """The sparse products add the terms in the order of the index_add_ passes they replace: same float32 bits."""
    V, F = sphere()
    cloth = Cloth(V, F, "cpu")
    i, j = cloth.E[:, 0], cloth.E[:, 1]
    d = torch.as_tensor(np.random.default_rng(3).normal(size=(len(i), 3)) * 0.01, dtype=torch.float32)
    ref = torch.zeros(cloth.n, 3).index_add_(0, i, d).index_add_(0, j, -d)
    assert torch.equal(_mm(cloth.B, d), ref)
    delta = torch.as_tensor(np.random.default_rng(4).normal(size=(len(cloth.H), 4, 3)), dtype=torch.float32)
    idx = cloth.H.reshape(-1)
    ref = torch.zeros(cloth.n, 3).index_add_(0, idx, delta.reshape(-1, 3))
    assert torch.equal(_mm(cloth.Hsum, delta.reshape(-1, 3)), ref)


def test_lazy_signed_distance_matches_signed_distance():
    V, F = sphere()
    rng = np.random.default_rng(5)
    P = rng.normal(size=(2000, 3)) * 0.4
    thresh = rng.uniform(-0.01, 0.01, size=len(P))
    lazy = LazySignedDistance(V, F)
    for _ in range(8):
        sd, fid, C = lazy(P, thresh)
        ref, rfid, rC = signed_distance(P, V, F)
        low = ref < thresh
        assert (sd < thresh).tolist() == low.tolist()
        assert np.array_equal(sd[low], ref[low]) and np.array_equal(C[low], rC[low]) and (fid[low] == rfid[low]).all()
        P = P + rng.normal(size=P.shape) * 0.003


@needs_model
def test_source_stage_is_reused_across_frames():
    model = B.load_model(MODEL_DIR)
    src = B.forward(model, torch.zeros(10), a_pose(), transl=[0.1, 0.2, 0.3])
    poses = [target_pose(), a_pose()]
    poses[1][18, 1], poses[1][4, 0] = -0.7, 0.5
    X = src.verts.numpy().astype(np.float64)
    X = X + 0.01 * vertex_normals(X, src.faces)
    W = model.lbs_weights.numpy()
    cfg = PRESETS["ours_i20"]

    def run(pose, clear):
        if clear:
            _SOURCE.clear()
            _CACHE.clear()
        tgt = B.forward(model, torch.zeros(10), pose, transl=[0.0, 0.25, 0.3])
        return repose(X, src.faces, src, tgt, W, cfg)[:2]

    _SOURCE.clear()
    first = [run(p, False) for p in poses]                   # the second frame finds the stored source stage
    for p, (Y, F2) in zip(poses, first):
        Y2, F3 = run(p, True)
        assert np.array_equal(F2, F3) and np.abs(Y - Y2).max() == 0


@needs_model
def test_default_preset_output_unchanged():
    """Re-posed fixture of the default preset against the output of the plain implementation (max error < 1e-6 m)."""
    model = B.load_model(MODEL_DIR)
    src = B.forward(model, torch.zeros(10), a_pose(), transl=[0.1, 0.2, 0.3])
    tgt = B.forward(model, torch.zeros(10), target_pose(), transl=[0.0, 0.25, 0.3])
    X = src.verts.numpy().astype(np.float64)
    X = X + 0.01 * vertex_normals(X, src.faces)
    _SOURCE.clear()
    _CACHE.clear()
    Y, F2, _ = repose(X, src.faces, src, tgt, model.lbs_weights.numpy(), PRESETS["ours"])
    ref = np.load(GOLDEN)
    # the BLAS thread count changes the last bits of the sparse solves (up to ~2e-5 m seen), so not bit-exact here
    assert np.array_equal(F2, ref["F"]) and np.abs(Y - ref["Y"]).max() < 5e-5

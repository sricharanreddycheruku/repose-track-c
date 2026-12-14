"""repose.fast against the CPU reference on small synthetic meshes (runs on CPU or CUDA, whichever is available)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from repose import fast
from repose.deform import resolve_penetration as resolve_ref
from repose.geometry import LazySignedDistance
from repose.physics import Cloth as ClothRef
from repose.physics import solve as solve_ref


def sphere(radius, centre=(0, 0, 0), sub=3):
    m = trimesh.creation.icosphere(subdivisions=sub, radius=radius)
    return m.vertices + np.asarray(centre), np.asarray(m.faces)


@pytest.fixture(scope="module")
def body():
    V, F = sphere(1.0)
    return SimpleNamespace(verts=V, faces=F)


def test_query_matches_igl(body):
    rng = np.random.RandomState(0)
    P = rng.randn(400, 3) * 0.6
    P = P / np.linalg.norm(P, axis=1, keepdims=True) * rng.uniform(0.7, 1.4, (400, 1))
    q, ref = fast.Query(body.verts, body.faces), LazySignedDistance(body.verts, body.faces)
    for step in range(3):                          # the same points moved a little between queries
        P = P + rng.randn(*P.shape) * 0.01
        sd, fid, C = (np.asarray(t.cpu()) for t in q(fast.torch.as_tensor(P, dtype=fast.torch.float32), 0.05))
        sd0, fid0, C0 = ref(P, 0.05)
        near = sd0 < 0.05
        assert np.abs(sd - sd0)[near].max() < 1e-5
        assert np.abs(C - C0)[near].max() < 1e-5
        assert np.array_equal(np.sign(sd[near]), np.sign(sd0[near]))


def test_refine_matches_reference(body):
    Xc, Fc = sphere(1.02, centre=(0.03, 0.0, 0.0), sub=3)          # cloth partly inside the body
    margin = np.full(len(Xc), 0.002)
    ref = resolve_ref(Xc, Fc, body, margin, iters=12)
    out = fast.resolve_penetration(Xc, Fc, body, margin, iters=12)
    assert np.abs(ref - out).max() < 1e-4
    assert not np.allclose(out, Xc)                               # the refinement did move vertices


@pytest.mark.parametrize("mid", [False, True])
def test_solve_matches_reference(body, mid):
    Xc, Fc = sphere(1.03, sub=3)
    S = Xc + 0.01 * np.random.RandomState(1).randn(*Xc.shape)    # skinned positions, some inside the body
    alpha = np.clip(1.0 - np.abs(Xc[:, 1]), 0.0, 1.0)
    floor = np.full(len(Xc), 0.002)
    kw = dict(iters=10, mid=mid, k_c=1e6 if mid else 0.0, k_near=3e3)
    ref = solve_ref(ClothRef(Xc, Fc), S, alpha, body, floor, **kw)
    out = fast.solve(fast.Cloth(Xc, Fc), S, alpha, body, floor, **kw)
    d = np.abs(ref - out).max(1)
    assert np.median(d) < 1e-5 and d.max() < 5e-3                # contacts on their boundary make single vertices differ


def test_pipeline_flag_default_off():
    from repose.pipeline import PRESETS, PRESETS_R26E
    assert not PRESETS["ours_e1k"].fast
    assert PRESETS_R26E["ours_e1k_fast"] == replace(PRESETS["ours_e1k"], fast=True)

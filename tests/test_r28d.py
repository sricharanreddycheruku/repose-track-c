"""Decoupled body: anatomical skeleton plus a non-negative normal proxy layer (pipeline.py, R28D)."""
import os
from dataclasses import asdict

import numpy as np
import pytest
import torch

from repose.geometry import vertex_normals
from repose.pipeline import PRESETS, PRESETS_R28D, Config, proxy_body, proxy_layer, repose
from test_repose import MODEL_DIR, bodies, clothed, model  # noqa: F401  (shared fixtures)

needs_model = pytest.mark.skipif(not os.path.isdir(os.path.join(MODEL_DIR, "smplx")),
                                 reason="SMPL-X model files not found (set SMPLX_DIR)")


def test_flag_off_by_default():
    assert Config().body_proxy is False
    e, p = asdict(PRESETS["ours_e1k"]), asdict(PRESETS_R28D["ours_r28_proxy"])
    assert {k for k in e if e[k] != p[k]} == {"body_proxy"}


@needs_model
def test_layer_grows_to_enclosing_surface(bodies):
    src, _ = bodies
    V = src.verts.numpy().astype(np.float64)
    S = V + 0.02 * vertex_normals(V, src.faces)
    h = proxy_layer(V, src.faces, S, src.faces)
    used = np.unique(src.faces)
    assert h.min() >= 0 and h.max() <= 0.10
    assert abs(np.median(h[used]) - 0.02) < 0.003
    assert abs(np.median(proxy_layer(V, src.faces, S, src.faces, gap=0.005)[used]) - 0.015) < 0.003
    assert np.allclose(proxy_layer(V, src.faces, S, src.faces, h_max=0.01)[used].max(), 0.01)
    inner = V - 0.02 * vertex_normals(V, src.faces)          # a surface inside the body adds nothing
    assert np.median(proxy_layer(V, src.faces, inner, src.faces)[used]) == 0


@needs_model
def test_proxy_keeps_skeleton(bodies):
    src, _ = bodies
    h = np.full(len(src.verts), 0.01)
    p = proxy_body(src, h)
    assert torch.equal(p.joints, src.joints) and torch.equal(p.G, src.G) and p.faces is src.faces
    V = src.verts.numpy().astype(np.float64)
    assert np.allclose(p.verts.numpy(), V + 0.01 * vertex_normals(V, src.faces), atol=1e-6)
    assert torch.equal(proxy_body(src, np.zeros(len(V))).verts, src.verts)


@needs_model
def test_zero_layer_is_the_default(bodies, clothed, model):
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Y0, F0, _ = repose(X, F, src, tgt, W, PRESETS["ours_e1k"])
    Y1, F1, _ = repose(X, F, src, tgt, W, PRESETS_R28D["ours_r28_proxy"], proxy_h=np.zeros(len(src.verts)))
    assert np.array_equal(F0, F1) and np.abs(Y0 - Y1).max() < 1e-6


@needs_model
def test_layer_takes_the_surface_roles(bodies, clothed, model):
    """With a layer the cloth is re-posed as with the proxy surfaces as bodies; the skeleton stays the body's."""
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    h = np.full(len(src.verts), 0.008)
    Y1, _, i1 = repose(X, F, src, tgt, W, PRESETS_R28D["ours_r28_proxy"], proxy_h=h)
    Y2, _, i2 = repose(X, F, proxy_body(src, h), proxy_body(tgt, h), W, PRESETS["ours_e1k"])
    Y0, _, i0 = repose(X, F, src, tgt, W, PRESETS["ours_e1k"])
    assert np.abs(Y1 - Y2).max() < 1e-6
    assert np.median(i1["dist"]) < np.median(i0["dist"]) - 0.005     # the cloth is nearer the proxy than the body

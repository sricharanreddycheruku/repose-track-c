"""Contact topology as a minimum s-t vertex cut: safety, optimality, no leakage, fallback (repose/contact_cut.py)."""
import itertools
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from scipy.sparse.csgraph import connected_components

from repose import body as B
from repose.contact_cut import (RULES, adjacency, geodesic_test, joint_parts, leaks, min_vertex_cut, part_info,
                                 skin_cut, zone_cut)
from repose.deform import dqs
from repose.pipeline import PRESETS, PRESETS_R27B, PRESETS_R28B, repose
from repose.skinning import gated_weights, inpaint, rest_vertices, skin
from test_contact import fused, long_edges, model, needs_model, shell  # noqa: F401  (shared fixtures and shells)


def plate(nx=11, ny=7, h=0.01):
    """Triangulated grid in the xy plane; vertex (i, j) has index i * ny + j."""
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    X = np.stack([i.ravel() * h, j.ravel() * h, np.zeros(i.size)], 1)
    q = (i[:-1, :-1] * ny + j[:-1, :-1]).ravel()
    F = np.concatenate([np.stack([q, q + ny, q + ny + 1], 1), np.stack([q, q + ny + 1, q + 1], 1)])
    return X, F


def contact(X, zone, d_a=0.01, d_b=0.015, rest_gap=0.10, rest_out=0.10):
    """Synthetic two-part data: part 0 on the left half, part 1 on the right; inside ``zone`` both parts are at
    d_a / d_b with an accidental contact (2 cm apart posed, ``rest_gap`` at rest), elsewhere 6 cm away, 2 cm apart
    posed and ``rest_out`` apart at rest (0.10: accidental, like a skirt panel; 0.03: an anatomical junction)."""
    n = len(X)
    D = np.full((n, 2), 0.06)
    D[zone] = [d_a, d_b]
    P, R = np.zeros((n, 2, 3)), np.zeros((n, 2, 3))
    P[:, 1, 0] = 0.02
    R[:, 1, 0] = np.where(zone, rest_gap, rest_out)
    return {"group": (X[:, 0] > 0.045).astype(np.int64), "D": D, "P": P, "R": R}


def test_counterexample_is_not_cut():
    # the reviewer's counterexample: 12 / 12.5 cm from the two parts, accidental, within 2 cm of each other
    X, F = plate()
    band = (X[:, 0] > 0.025) & (X[:, 0] < 0.065)
    zone, cut, _, recs = zone_cut(X, F, contact(X, band, 0.12, 0.125))
    assert not zone.any() and not cut.any() and not recs
    # 4 cm: inside the 5 cm gate, beyond tau_near
    assert not zone_cut(X, F, contact(X, band, 0.04, 0.045))[0].any()
    # close to both but no further apart at rest: a natural joint, no zone
    assert not zone_cut(X, F, contact(X, band, rest_gap=0.03))[0].any()


def test_bridge_is_cut_minimally_and_safely():
    X, F = plate()
    band = (X[:, 0] > 0.025) & (X[:, 0] < 0.065)          # columns 3..6: the only link between the halves
    zone, cut, _, recs = zone_cut(X, F, contact(X, band))
    assert [r["outcome"] for r in recs] == ["cut"]
    gone = cut[F].any(1)
    assert gone.any() and zone[F[gone]].any(1).all()      # C2.1: every deleted face has a zone corner
    assert cut.sum() == 7                                 # as short as one column (all columns tie)
    _, lab = connected_components(adjacency(F[~gone], len(X)), directed=False)
    assert lab[0] != lab[len(X) - 1]
    assert leaks(F[~gone], recs, len(X), np.zeros(len(X), bool)) == 0


def test_cut_is_the_global_minimum():
    # C2.2 against brute force on a small zone with a narrow neck
    X, F = plate(nx=7, ny=5)
    A = adjacency(F, len(X))
    K = np.array([i * 5 + j for i in (2, 3, 4) for j in range(5) if not (i == 3 and j in (0, 4))])
    N = np.setdiff1d(A[K].indices, K)
    S, T = N[X[N, 0] < 0.025], N[X[N, 0] > 0.035]
    rng = np.random.default_rng(0)
    cap = rng.integers(1, 20, len(K))
    C = min_vertex_cut(A, K, N, S, T, cap)[0]
    best = np.inf
    for r in range(len(K) + 1):
        for sub in itertools.combinations(range(len(K)), r):
            keep = np.setdiff1d(np.r_[K, N], K[list(sub)])
            _, lab = connected_components(A[keep][:, keep], directed=False)
            if not np.intersect1d(lab[np.isin(keep, S)], lab[np.isin(keep, T)]).size:
                best = min(best, cap[list(sub)].sum())
    assert C is not None and cap[C].sum() == best


def test_joined_outside_zone_is_kept():
    # the two parts also meet outside the zone by shell spanning the accidental contact (a skirt panel):
    # infinite cut, topology kept
    X, F = plate()
    part = (X[:, 0] > 0.025) & (X[:, 0] < 0.065) & (X[:, 1] > 0.025)
    zone, cut, _, recs = zone_cut(X, F, contact(X, part))
    assert zone.any() and not cut.any() and [r["outcome"] for r in recs] == ["joined"]


def test_band_ending_at_a_joint_is_cut():
    # same band, but outside it the parts meet at an anatomical junction (close at rest too): the band is a false
    # bridge and is cut up to the junction; only zone vertices go, and no link through the zone is left
    X, F = plate()
    part = (X[:, 0] > 0.025) & (X[:, 0] < 0.065) & (X[:, 1] > 0.025)
    zone, cut, _, recs = zone_cut(X, F, contact(X, part, rest_out=0.03))
    assert [r["outcome"] for r in recs] == ["cut"] and cut.any() and (zone | ~cut).all()
    gone = cut[F].any(1)
    assert zone[F[gone]].any(1).all() and leaks(F[~gone], recs, len(X), np.zeros(len(X), bool)) == 0


R28 = ("mincut_geo", "mincut_geob", "mincut_geo20", "mincut_geo20w")


def geo_contact(X, zone, d_a=0.01, d_b=0.015, far=True):
    """``contact`` with the geodesic test: accidental inside ``zone`` when ``far`` (the two body points are far apart
    along the rest body), never outside it."""
    p = contact(X, zone, d_a, d_b)
    p["geo"] = lambda a, b, idx: np.full(len(idx), far) & zone[idx]
    return p


@pytest.mark.parametrize("rule", R28)
def test_geodesic_zone_counterexample_and_joint(rule):
    o = RULES[rule]
    X, F = plate()
    band = (X[:, 0] > 0.025) & (X[:, 0] < 0.065)
    # 12 / 12.5 cm from the two parts: outside both the 5 and the 10 cm bound, nothing is cut
    zone, cut, _, recs = zone_cut(X, F, geo_contact(X, band, 0.12, 0.125), o["tau_near"], links=o.get("links", True),
                                  band=True)
    assert not zone.any() and not cut.any() and not recs
    # close to both, but the body points are near along the rest body (a natural joint): no zone
    assert not zone_cut(X, F, geo_contact(X, band, far=False), o["tau_near"], band=True)[0].any()


@pytest.mark.parametrize("links", [True, False])
def test_band_is_removed_without_leakage(links):
    # a finite cut removes the whole bridge band (faces touching both parts with a corner in the zone component);
    # every removed face has a zone corner and the two sides stay apart
    X, F = plate()
    band = (X[:, 0] > 0.025) & (X[:, 0] < 0.065)
    zone, cut, _, recs = zone_cut(X, F, geo_contact(X, band), 0.05, links=links, band=True)
    assert [r["outcome"] for r in recs] == ["cut"]
    gone = cut[F].any(1)
    gone[recs[0]["band"]] = True
    g = (X[:, 0] > 0.045)[F]
    crossing = g.any(1) & ~g.all(1) & zone[F].any(1)
    assert crossing.any() and gone[crossing].all() and zone[F[gone]].any(1).all()
    _, lab = connected_components(adjacency(F[~gone], len(X)), directed=False)
    assert lab[0] != lab[len(X) - 1]
    assert leaks(F[~gone], recs, len(X), np.zeros(len(X), bool)) == 0


def test_no_links_cuts_a_panel_joined_outside_the_zone():
    # without rim links the decision rests on the zone alone: the skirt-like plate of
    # test_joined_outside_zone_is_kept is cut (with links it is kept)
    X, F = plate()
    part = (X[:, 0] > 0.025) & (X[:, 0] < 0.065) & (X[:, 1] > 0.025)
    p = contact(X, part)
    p["geo"] = lambda a, b, idx: np.ones(len(idx), bool)
    assert [r["outcome"] for r in zone_cut(X, F, p, 0.05, links=True)[3]] == ["joined"]
    assert [r["outcome"] for r in zone_cut(X, F, p, 0.05, links=False)[3]] == ["cut"]


def test_no_leakage_on_two_components():
    # C2.3: after the cut, each side's rows are convex combinations of its own seeds only
    X, F = plate()
    band = (X[:, 0] > 0.025) & (X[:, 0] < 0.065)
    zone, cut, _, _ = zone_cut(X, F, contact(X, band))
    F2 = F[~cut[F].any(1)]
    known = (X[:, 0] < 0.005) | (X[:, 0] > 0.095)
    W0 = np.zeros((len(X), 3))
    W0[X[:, 0] < 0.05, 0] = 1.0
    W0[X[:, 0] > 0.05, 1] = 1.0
    W0[~known] = [0.0, 0.0, 1.0]                            # fallback rows: must not appear where a seed exists
    W = inpaint(X, F2, W0, known, fallback=W0, nonneg=True)
    used = np.zeros(len(X), bool)
    used[F2.ravel()] = True
    _, lab = connected_components(adjacency(F2, len(X)), directed=False)
    left, right = used & (lab == lab[0]), used & (lab == lab[len(X) - 1])
    assert left.sum() + right.sum() == used.sum() and left.sum() > 20 and right.sum() > 20
    assert np.allclose(W[left], [1, 0, 0]) and np.allclose(W[right], [0, 1, 0])
    # on the uncut plate the right seeds do reach the left side
    W = inpaint(X, F, W0, known, fallback=W0, nonneg=True)
    assert W[left & ~known, 1].max() > 0.1


def test_unseeded_component_falls_back():
    X, F = plate()
    X2, F2 = np.r_[X, X + [0, 0, 1.0]], np.r_[F, F + len(X)]   # a second copy with no known vertex
    known = np.r_[np.ones(len(X), bool), np.zeros(len(X), bool)]
    W0 = np.tile([[1.0, 0.0]], (len(X2), 1))
    fallback = np.tile([[0.25, 0.75]], (len(X2), 1))
    W = inpaint(X2, F2, W0, known, fallback=fallback, nonneg=True)
    assert np.allclose(W[len(X):], [0.25, 0.75]) and np.allclose(W[:len(X)], [1, 0])


def test_r27b_presets_off_by_default():
    base = asdict(PRESETS["ours"])
    assert not any(k in PRESETS for k in PRESETS_R27B)
    diff = {k: {n: v for n, v in asdict(c).items() if v != base[n]} for k, c in PRESETS_R27B.items()}
    assert diff == {"ours_r27_cut": {"contact_rule": "mincut"}, "ours_r27_cut9": {"contact_rule": "mincut9"}}
    assert not any(k in PRESETS for k in PRESETS_R28B)
    assert {k: c.contact_rule for k, c in PRESETS_R28B.items()} == {f"ours_r28_{r[7:]}": r for r in R28}
    assert all(asdict(replace(c, contact_rule="r19")) == base for c in PRESETS_R28B.values())


# ------------------------------------------------------------------------ shells on a real body
@needs_model
def test_part_info_matches_gate(model, fused):
    src, _, (X, F) = fused
    Wb = model.lbs_weights.numpy()
    Vr = rest_vertices(src, Wb)
    _, _, info = gated_weights(X, F, src.verts.numpy(), src.faces, Wb, Vr)
    p = part_info(X, F, src.verts.numpy(), src.faces, Wb, Vr, joint_parts(5))
    assert (p["group"] == info["group"]).all() and np.allclose(p["D"], info["dgrp"])
    p9 = part_info(X, F, src.verts.numpy(), src.faces, Wb, Vr, joint_parts(9))
    assert p9["D"].shape[1] == 9 and len(np.unique(p9["group"])) > 5


@needs_model
@pytest.mark.parametrize("rule", ("mincut", "mincut9") + R28)
def test_hand_hip_is_cut(model, fused, rule):
    """Hands fused to the hips: finite cuts there, only zone vertices removed, no leakage, valid rows, and fewer
    long edges than without contact handling once the arms are raised."""
    src, tgt, (X, F) = fused
    Wb = model.lbs_weights.numpy()
    X2, F2, W, info = skin_cut(X, F, src, Wb, **RULES[rule])
    assert info["zone_outcomes"]["cut"] > 0 and info["deleted_outside_zone"] == 0 and info["leaks"] == 0
    assert W.min() >= -1e-9 and np.abs(W.sum(1) - 1).max() < 1e-6
    J = src.joints.numpy()
    cut = X[info["cut_verts"]]
    near_hand = np.minimum(np.linalg.norm(cut - J[20], axis=1), np.linalg.norm(cut - J[21], axis=1)) < 0.15
    assert near_hand.any()
    R = B.relative_transforms(src, tgt)
    _, _, W0, _ = skin(X, F, src, Wb, contact=False)
    n_none = long_edges(dqs(X, W0, R), F, X)
    n_cut = long_edges(dqs(X2, W, R), F2, X2)
    assert n_cut < n_none


@needs_model
def test_geodesic_test_on_the_body(model):
    # hand vs hip: far along the rest body; two points of the upper arm against the torso at the shoulder: near
    src = B.forward(model, torch.zeros(10), torch.zeros(55, 3))
    Wb = model.lbs_weights.numpy()
    Vr = rest_vertices(src, Wb)
    J = src.joints.numpy()
    R = np.zeros((2, 2, 3))
    R[0] = [J[20], J[1]]                                  # left wrist, left hip
    R[1] = [J[16] + [0, -0.05, 0], J[16] + [-0.06, -0.06, 0]]   # below the left shoulder: arm and torso side
    acc = geodesic_test(Vr, np.asarray(src.faces, np.int64), R, 0.30)(0, 1, np.arange(2))
    assert acc.tolist() == [True, False]


@needs_model
@pytest.mark.parametrize("rule", ("mincut", "mincut_geo", "mincut_geob", "mincut_geo20", "mincut_geo20w"))
def test_skirt_is_kept(model, rule):
    """The skirt shell of test_contact: no panel face is deleted (the panel lies outside the zone)."""
    import test_contact as tc
    pose = torch.zeros(55, 3)
    pose[16, 2], pose[17, 2] = -0.6, 0.6
    pose[1, 2], pose[2, 2] = -0.12, 0.12
    src = B.forward(model, torch.zeros(10), pose)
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

    X, F = tc.shell(src, skirt)
    Wb = model.lbs_weights.numpy()

    def wall(faces):
        m = X[faces].mean(1)
        return (np.abs(skirt(m)) < 0.01) & (m[:, 1] > J[4, 1] + 0.14) & (m[:, 1] < J[0, 1] - 0.02)
    _, _, W, info = skin_cut(X, F, src, Wb, **RULES[rule])
    if rule == "mincut_geo20w":
        # the 10 cm bound reaches the skirt wall between the thighs: wall faces go (this rule cannot claim the skirt)
        assert wall(info["bridge"]).any() and info["deleted_outside_zone"] == 0
        return
    assert wall(F).sum() > 1000 and not wall(info["bridge"]).any() and info["deleted_outside_zone"] == 0
    assert W.min() >= -1e-9 and np.abs(W.sum(1) - 1).max() < 1e-6


@needs_model
def test_pipeline_uses_mincut(model, fused):
    """skin(rule="mincut") is the min-cut rule, and the full pipeline runs with it (fewer long edges than without
    contact handling after raising the arms)."""
    src, tgt, (X, F) = fused
    Wb = model.lbs_weights.numpy()
    a, b = skin(X, F, src, Wb, rule="mincut"), skin_cut(X, F, src, Wb)
    assert np.array_equal(a[1], b[1]) and np.allclose(a[2], b[2])
    base = PRESETS["full"]
    Y, F2, info = repose(X, F, src, tgt, Wb, replace(base, contact_rule="mincut"))
    Y0, F0, info0 = repose(X, F, src, tgt, Wb, replace(base, contact=False))
    assert info["n_bridge"] > 0 and long_edges(Y, F2, info["X"]) < long_edges(Y0, F0, info0["X"])

import os
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from repose import body as B
from repose.deform import dqs, lbs
from repose.geometry import vertex_normals
from repose.metrics import penetration_rate
from repose.pipeline import HEAD_JOINTS, PRESETS, repose
from repose.skinning import knn_weights, skin

MODEL_DIR = os.environ.get("SMPLX_DIR", os.path.expanduser("~/3dcv/ECON/data/smpl_related/models"))
pytestmark = pytest.mark.skipif(not os.path.isdir(os.path.join(MODEL_DIR, "smplx")),
                                reason="SMPL-X model files not found (set SMPLX_DIR)")


@pytest.fixture(scope="module")
def model():
    return B.load_model(MODEL_DIR)


def a_pose():
    pose = torch.zeros(55, 3)
    pose[16, 2], pose[17, 2] = -0.6, 0.6     # shoulders down a little, arms stay free
    pose[1, 2], pose[2, 2] = 0.1, -0.1
    return pose


def target_pose():
    pose = a_pose()
    pose[18, 1], pose[19, 1] = -1.2, 1.2     # bend elbows
    pose[4, 0], pose[5, 0] = 0.9, 0.4        # bend knees
    pose[0, 1] = 0.5                         # turn
    return pose


@pytest.fixture(scope="module")
def bodies(model):
    betas = torch.zeros(10)
    src = B.forward(model, betas, a_pose(), transl=[0.1, 0.2, 0.3], scale=1.0)
    tgt = B.forward(model, betas, target_pose(), transl=[0.0, 0.25, 0.3], scale=1.0)
    return src, tgt


@pytest.fixture(scope="module")
def clothed(bodies):
    src, _ = bodies
    V = src.verts.numpy().astype(np.float64)
    return V + 0.01 * vertex_normals(V, src.faces), src.faces


def test_forward_matches_smplx(model):
    pose = target_pose()
    out = model(global_orient=pose[None, 0], body_pose=pose[None, 1:22],
                jaw_pose=pose[None, 22], leye_pose=pose[None, 23], reye_pose=pose[None, 24],
                left_hand_pose=pose[None, 25:40].reshape(1, -1),
                right_hand_pose=pose[None, 40:55].reshape(1, -1))
    mine = B.forward(model, torch.zeros(10), pose)
    assert torch.allclose(out.vertices[0], mine.verts, atol=1e-5)
    assert torch.allclose(out.joints[0, :55], mine.joints, atol=1e-5)


@pytest.mark.parametrize("method", ["knn", "nearest", "ours"])
def test_weights_on_simplex(bodies, clothed, model, method):
    src, _ = bodies
    X, F = clothed
    _, _, W, _ = skin(X, F, src, model.lbs_weights.numpy(), method=method)
    assert W.min() >= 0
    assert np.allclose(W.sum(1), 1.0, atol=1e-6)


@pytest.mark.parametrize("preset", [k for k, c in PRESETS.items() if c.keep_source and not k.startswith("loo_")])
def test_identity_repose_is_exact(bodies, clothed, model, preset):
    src, _ = bodies
    X, F = clothed
    Y, F2, info = repose(X, F, src, src, model.lbs_weights.numpy(), PRESETS[preset])
    assert np.abs(Y - info["X"]).max() < 1e-5


def test_dqs_equals_lbs_for_single_bone():
    rng = np.random.default_rng(0)
    from scipy.spatial.transform import Rotation
    R = np.tile(np.eye(4), (55, 1, 1))
    R[7, :3, :3] = Rotation.from_rotvec([0.3, -0.8, 0.5]).as_matrix()
    R[7, :3, 3] = [0.1, -0.2, 0.05]
    X = rng.normal(size=(200, 3))
    W = np.zeros((200, 55))
    W[:, 7] = 1
    assert np.allclose(lbs(X, W, R), dqs(X, W, R), atol=1e-9)


def test_dqs_preserves_rigid_distances_under_blend():
    from scipy.spatial.transform import Rotation
    R = np.tile(np.eye(4), (55, 1, 1))
    R[1, :3, :3] = Rotation.from_rotvec([0, 0, 2.5]).as_matrix()
    X = np.array([[0.05, 0.0, 0.0], [-0.05, 0.0, 0.0]])
    W = np.zeros((2, 55))
    W[:, 0], W[:, 1] = 0.5, 0.5
    d_lbs = np.linalg.norm(np.diff(lbs(X, W, R), axis=0))
    d_dqs = np.linalg.norm(np.diff(dqs(X, W, R), axis=0))
    assert abs(d_dqs - 0.1) < 1e-9 and d_lbs < 0.05          # LBS collapses, DQS does not


def test_penetration_rate_known_cases(bodies, clothed):
    import trimesh
    src, _ = bodies
    X, F = clothed
    sph = trimesh.creation.icosphere(subdivisions=3, radius=0.03)
    pelvis = src.joints[0].numpy()
    assert penetration_rate(sph.vertices + pelvis + [0, 0, 1.0], sph.faces, src) == 0.0
    assert penetration_rate(sph.vertices + pelvis, sph.faces, src) == 1.0
    # inflated body: only the eyeballs (inside the head) and touching fingers remain inside
    assert penetration_rate(X, F, src) < 0.02


def test_repose_tracks_body(bodies, clothed, model):
    """An inflated body re-posed with our method stays ~1 cm off the target body."""
    from repose.geometry import signed_distance
    src, tgt = bodies
    X, F = clothed
    Y, F2, _ = repose(X, F, src, tgt, model.lbs_weights.numpy(), PRESETS["full"])
    s = signed_distance(Y, tgt.verts, tgt.faces)[0]
    assert np.median(np.abs(s - 0.01)) < 0.003
    # no new penetration beyond what the source already has (eyeballs sit inside the head)
    assert penetration_rate(Y, F2, tgt) < penetration_rate(X, F, src) + 0.002


def test_knn_matches_body_weights_on_body(bodies, model):
    src, _ = bodies
    W = knn_weights(src.verts.numpy(), src.verts.numpy(), model.lbs_weights.numpy(), k=1)
    assert np.allclose(W, model.lbs_weights.numpy(), atol=1e-6)


def test_contact_cut_separates_arms(model):
    """A shell fused at the armpits: raising the arms must not stretch faces between arm and torso."""
    import trimesh
    from skimage.measure import marching_cubes
    from repose.geometry import signed_distance, uniform_laplacian
    down = torch.zeros(55, 3)
    down[16, 2], down[17, 2] = -1.25, 1.25
    down[1, 2], down[2, 2] = 0.05, -0.05
    up = down.clone()
    up[16, 2], up[17, 2] = 0.2, -0.2
    src, tgt = B.forward(model, torch.zeros(10), down), B.forward(model, torch.zeros(10), up)
    V = src.verts.numpy().astype(np.float64)
    h, lo, hi = 0.01, V.min(0) - 0.05, V.max(0) + 0.05
    g = [np.arange(lo[i], hi[i], h) for i in range(3)]
    P = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    d = signed_distance(P, V, src.faces)[0].reshape([len(x) for x in g])
    v, f, _, _ = marching_cubes(d, level=0.015, spacing=(h, h, h))
    mesh = max(trimesh.Trimesh(v + lo, f[:, ::-1]).split(only_watertight=False), key=lambda c: len(c.faces))
    X, F = mesh.vertices, np.asarray(mesh.faces)
    if mesh.volume < 0:
        F = F[:, ::-1].copy()

    def long_edges(preset):
        Y, F2, info = repose(X, F, src, tgt, model.lbs_weights.numpy(), PRESETS[preset])
        _, E = uniform_laplacian(len(Y), F2)
        r = np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1) / np.linalg.norm(info["X"][E[:, 0]] - info["X"][E[:, 1]], axis=1)
        return (r > 5).sum(), trimesh.Trimesh(Y, F2, process=False).is_watertight

    assert long_edges("dqs_inpaint")[0] > 100
    n, watertight = long_edges("full")
    assert n < 10 and watertight
    # caps split to the input edge length: more cap vertices, per-vertex arrays consistent, still closed
    W = model.lbs_weights.numpy()
    _, _, coarse = repose(X, F, src, tgt, W, PRESETS["full"])
    Y, F2, fine = repose(X, F, src, tgt, W, replace(PRESETS["full"], cap_edge=0.02))
    assert fine["patch"].sum() > coarse["patch"].sum() > 0
    assert len(fine["patch"]) == len(fine["group"]) == len(fine["dist"]) == len(fine["weights"]) == len(Y)
    assert trimesh.Trimesh(Y, F2, process=False).is_watertight


def test_closest_on_mesh_single_point(bodies):
    """One query point gives the same answer as the same point inside a batch."""
    from repose.geometry import closest_on_mesh
    src, _ = bodies
    V, F = src.verts.numpy().astype(np.float64), src.faces
    Q = V[[10, 5000]] + 0.02
    batch = closest_on_mesh(Q, V, F)
    single = closest_on_mesh(Q[1:], V, F)
    for a, b in zip(batch, single):
        assert np.allclose(a[1:], b)


def test_subdivide_keeps_surface():
    """Midpoint splits keep area, volume and closedness, bound edge length and report parents."""
    import trimesh
    from repose.geometry import subdivide
    m = trimesh.creation.icosphere(subdivisions=1)
    V0 = m.vertices * [3.0, 1.0, 1.0]
    V, F, par = subdivide(V0, m.faces, 0.3)
    out = trimesh.Trimesh(V, F, process=False)
    assert out.is_watertight and out.is_winding_consistent
    assert np.isclose(out.area, trimesh.Trimesh(V0, m.faces).area)
    assert np.isclose(out.volume, trimesh.Trimesh(V0, m.faces).volume)
    assert np.linalg.norm(V[F] - V[F[:, [1, 2, 0]]], axis=2).max() <= 0.3
    assert np.allclose(V[len(V0):], 0.5 * (V[par[:, 0]] + V[par[:, 1]]))


# ------------------------------------------------------------------ physics stage
def test_hinges_and_dihedral():
    import trimesh
    from repose.physics import dihedral, hinges
    m = trimesh.creation.icosphere(subdivisions=2)
    H = hinges(np.asarray(m.faces))
    assert len(H) == len(m.edges_unique)                      # closed manifold: every edge is a hinge
    V = torch.tensor(m.vertices, dtype=torch.float32)
    th = dihedral(V[torch.as_tensor(H)])
    Rz = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert torch.allclose(th, dihedral((V @ Rz.T + 0.3)[torch.as_tensor(H)]), atol=1e-4)   # rigid invariance
    flat = torch.tensor([[[0.0, 1, 0], [0, 0, 0], [1, 0, 0], [0, -1, 0]]])
    assert abs(float(dihedral(flat))) < 1e-6 or abs(abs(float(dihedral(flat))) - np.pi) < 1e-6


def test_phys_restores_edge_lengths():
    """With no body nearby, the solve removes most of the stretch imposed on the skinned positions."""
    import trimesh
    from repose.physics import Cloth, solve
    m = trimesh.creation.icosphere(subdivisions=3, radius=0.3)
    X, F = m.vertices + [0, 5.0, 0], np.asarray(m.faces)
    rng = np.random.default_rng(1)
    S = X + 0.01 * rng.normal(size=X.shape)
    body = type("B", (), {"verts": np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1.0]]), "faces": np.array([[0, 1, 2]])})()

    def stretch(Y):
        e = F[:, [0, 1]]
        return np.abs(np.linalg.norm(Y[e[:, 0]] - Y[e[:, 1]], axis=1) / np.linalg.norm(X[e[:, 0]] - X[e[:, 1]], axis=1) - 1).mean()

    Y = solve(Cloth(X, F, "cpu"), S, np.zeros(len(X)), body, np.zeros(len(X)), iters=150, collide=False, gravity=False)
    assert stretch(Y) < 0.5 * stretch(S)


def test_phys_collision_pushes_out(bodies, clothed):
    from repose.geometry import signed_distance
    from repose.physics import Cloth, solve
    src, _ = bodies
    X, F = clothed
    n = vertex_normals(X, F)
    S = X.copy()
    patch = np.where(np.linalg.norm(X - X[3000], axis=1) < 0.08)[0]
    S[patch] -= 0.017 * n[patch]                              # 0.7 cm inside the body
    assert signed_distance(S[patch], src.verts, src.faces)[0].min() < -0.005
    Y = solve(Cloth(X, F, "cpu"), S, np.ones(len(X)), src, np.full(len(X), 0.002), iters=60)
    assert signed_distance(Y[patch], src.verts, src.faces)[0].min() > 0.0


def test_phys_warm_start_and_state(bodies, clothed, model):
    src, tgt = bodies
    X, F = clothed
    Y, F2, info = repose(X, F, src, tgt, model.lbs_weights.numpy(), PRESETS["full_phys"])
    assert info["state"]["Y"].shape == Y.shape and np.isfinite(Y).all()
    Y2, _, _ = repose(X, F, src, tgt, model.lbs_weights.numpy(), PRESETS["full_phys"], prev=info["state"])
    assert np.abs(Y2 - Y).max() < 0.02


def test_phys_temporal(bodies, clothed, model):
    """Without a previous frame the inertia term is off; with one it pulls toward the prediction."""
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Y0, _, info0 = repose(X, F, src, tgt, W, PRESETS["ours_i40"])
    Y1, _, info1 = repose(X, F, src, tgt, W, PRESETS["ours_t1"])
    assert np.abs(Y0 - Y1).max() < 1e-4                         # scatter-add order only
    prev = dict(info0["state"], Y=info0["state"]["Y"] + 0.01)      # shifted previous frame
    pred = info0["state"]["pre"] + 0.01
    Ya, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_i40"], prev=prev)
    Yb, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_t1"], prev=prev)
    assert np.isfinite(Yb).all()
    assert np.linalg.norm(Yb - pred, axis=1).mean() < np.linalg.norm(Ya - pred, axis=1).mean()


def test_phys_temporal_skin_flag(bodies, clothed, model):
    """The skinned-offset flag changes nothing without a previous frame, and with it off the state
    of an older run (no "base") gives the same frame as the current one."""
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Y0, _, info0 = repose(X, F, src, tgt, W, PRESETS["ours_i40"])
    Ys, _, infos = repose(X, F, src, tgt, W, PRESETS["ours_s3"])
    assert np.abs(Y0 - Ys).max() < 1e-4
    st = dict(info0["state"], Y=info0["state"]["Y"] + 0.01)
    old = {k: v for k, v in st.items() if k != "base"}
    Ya, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_t1"], prev=st)
    Yb, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_t1"], prev=old)
    assert np.abs(Ya - Yb).max() < 1e-5
    Yc, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_s3"], prev=dict(infos["state"], Y=infos["state"]["Y"] + 0.01))
    assert np.isfinite(Yc).all()


def test_phys_temporal_anchor_flag(bodies, clothed, model):
    """The anchored-frame prediction changes nothing without a previous frame; on a repeated frame
    it carries the previous cloth unchanged, so the solve moves toward it."""
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Y0, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_i40"])
    Ya, _, info = repose(X, F, src, tgt, W, PRESETS["ours_ab3"])
    assert np.abs(Y0 - Ya).max() < 1e-4
    prev = dict(info["state"], Y=info["state"]["Y"] + 0.01)
    Y1, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_ab3"], prev=prev)
    assert np.isfinite(Y1).all()
    d = lambda Y: np.linalg.norm(Y - prev["Y"], axis=1).mean()
    assert d(Y1) < d(Ya)


def test_phys_temporal_near_flag(bodies, clothed, model):
    """The near-body inertia changes nothing without a previous frame; with one it pulls the anchored
    cloth closer to the carried previous cloth than the uniform inertia does."""
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Ya, _, info = repose(X, F, src, tgt, W, PRESETS["ours_ab3_f5"])
    Yn, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_ab3_f5_n10"])
    assert np.abs(Ya - Yn).max() < 1e-4  # float32 noise, metres
    prev = dict(info["state"], Y=info["state"]["Y"] + 0.01)
    Y1, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_ab3_f5"], prev=prev)
    Y2, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_ab3_f5_n10"], prev=prev)
    assert np.isfinite(Y2).all()
    near = info["alpha"] > 0.5
    d = lambda Y: np.linalg.norm(Y[near] - prev["Y"][near], axis=1).mean()
    assert d(Y2) < d(Y1)


def test_smooth_input(bodies, clothed, model):
    """Input smoothing leaves the caller's mesh untouched and lowers the source's roughness."""
    from repose.geometry import uniform_laplacian
    src, tgt = bodies
    X, F = clothed
    X = np.asarray(X, np.float64) + 0.002 * np.random.default_rng(0).standard_normal(np.shape(X))
    X0 = X.copy()
    W = model.lbs_weights.numpy()
    _, F1, i1 = repose(X, F, src, tgt, W, PRESETS["ours_i40"])
    Y2, F2, i2 = repose(X, F, src, tgt, W, PRESETS["ours_sm"])
    assert np.array_equal(X, X0) and np.isfinite(Y2).all()

    def rough(V, Fv):
        L, _ = uniform_laplacian(len(V), Fv)
        return np.linalg.norm(L @ V, axis=1).mean()
    assert rough(i2["X"], F2) < rough(i1["X"], F1)


def test_phys_not_worse_than_full(bodies, clothed, model):
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    from repose.metrics import edge_stretch
    Yf, Ff, inf = repose(X, F, src, tgt, W, PRESETS["full"])
    Yp, Fp, inp = repose(X, F, src, tgt, W, PRESETS["full_phys"])
    assert edge_stretch(inp["X"], Yp, Fp) <= edge_stretch(inf["X"], Yf, Ff) + 0.05
    assert penetration_rate(Yp, Fp, tgt) <= penetration_rate(Yf, Ff, tgt) + 0.002


# ------------------------------------------------------------------ held objects
def test_held_object_binds_to_hand(bodies, clothed, model):
    from repose.skinning import HANDS, find_held, hold_weights
    src, _ = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    hand = np.where(W[:, HANDS[20]].sum(1) > 0.5)[0]
    h0 = hand[np.argmin(X[hand, 0])]                          # outermost point of the left hand
    u = np.array([-1.0, 0, 0])
    d = np.linalg.norm(X - X[h0], axis=1)
    Xs = X.copy()
    Xs[d < 0.09] += u * 0.3 * (1 - d[d < 0.09, None] / 0.09)  # a spike held at the hand
    from repose.geometry import closest_on_mesh
    info = {"dist": closest_on_mesh(Xs, src.verts, src.faces)[0]}
    held = find_held(Xs, F, info, src.verts, W, r_hand=0.08, min_verts=50)
    assert len(held) == 1 and held[0][1] == 20
    mem = held[0][0]
    assert mem[h0] and mem.sum() >= 50
    W2, beta = hold_weights(W, F, held, rings=3)
    assert np.allclose(W2.sum(1), 1) and (beta >= 0).all() and (beta <= 1).all()
    assert np.allclose(W2[mem][:, 20], 1.0) and np.allclose(W2[beta == 0], W[beta == 0])


def test_find_held_negative_without_object(bodies, clothed, model):
    """No object on the plain mesh, and a short, wide bulge at the hand (a mitten) is not one either."""
    from repose.geometry import closest_on_mesh
    from repose.skinning import HANDS, find_held
    src, _ = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    info = {"dist": closest_on_mesh(X, src.verts, src.faces)[0]}
    assert find_held(X, F, info, src.verts, W, r_hand=0.08, min_verts=5) == []
    hand = np.where(W[:, HANDS[20]].sum(1) > 0.5)[0]
    h0 = hand[np.argmin(X[hand, 0])]
    d = np.linalg.norm(X - X[h0], axis=1)
    Xs = X.copy()
    Xs[d < 0.15] += np.array([-1.0, 0, 0]) * 0.08 * (1 - d[d < 0.15, None] / 0.15)
    info = {"dist": closest_on_mesh(Xs, src.verts, src.faces)[0]}
    assert len(find_held(Xs, F, info, src.verts, W, r_hand=0.08, min_verts=5, min_reach=0.0, min_elong=0.0)) == 1
    assert find_held(Xs, F, info, src.verts, W, r_hand=0.08, min_verts=5, min_reach=0.0) == []
    assert find_held(Xs, F, info, src.verts, W, r_hand=0.08, min_verts=5, min_elong=0.0) == []
    assert find_held(Xs, F, info, src.verts, W, r_hand=0.08, min_verts=5) == []


def test_replace_hands_swaps_mitten(bodies, clothed, model):
    """An inflated hand blob is replaced by the body's hand; the rest of the surface is kept."""
    from repose.geometry import closest_on_mesh
    from repose.skinning import HANDS, replace_hands
    src, _ = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    V = src.verts.numpy().astype(np.float64)
    hand = W[:, sum(HANDS.values(), [])].sum(1) > 0.5
    Xm = X.copy()
    Xm[hand] += 0.03 * vertex_normals(X, F)[hand]
    Y, G = replace_hands(Xm, F, V, src.faces, W, src.joints)
    assert G.min() >= 0 and G.max() < len(Y)
    assert closest_on_mesh(Xm[hand], V, src.faces)[0].max() > 0.03
    assert closest_on_mesh(Y, V, src.faces)[0].max() < 0.02
    assert np.abs(Y[:, None] - V[hand][::50][None]).sum(2).min(0).max() < 1e-9
    assert len(Y) > 0.8 * len(X)


def test_replace_parts_hands_equal_replace_hands_and_feet_swap_blobs(bodies, model):
    from repose.geometry import closest_on_mesh
    from repose.skinning import PARTS_FEET, PARTS_HANDS, replace_hands, replace_parts
    src, _ = bodies
    W = model.lbs_weights.numpy()
    V = src.verts.numpy().astype(np.float64)
    F = np.asarray(src.faces, np.int64)
    A = replace_hands(V, F, V, F, W, src.joints)
    B = replace_parts(V, F, V, F, W, src.joints, PARTS_HANDS)
    assert np.array_equal(A[0], B[0]) and np.array_equal(A[1], B[1])
    foot = W[:, [7, 8, 10, 11]].sum(1) > 0.5
    Xm = V + 0.03 * vertex_normals(V, F) * foot[:, None]
    Y, G = replace_parts(Xm, F, V, F, W, src.joints, PARTS_FEET)
    assert G.min() >= 0 and G.max() < len(Y)
    assert closest_on_mesh(Xm[foot], V, F)[0].max() > 0.03
    assert closest_on_mesh(Y, V, F)[0].max() < 0.02       # the inflated feet are gone, the cut edge sits on the ankle
    assert np.abs(Y[:, None] - V[foot][::40][None]).sum(2).min(0).max() < 1e-9
    assert len(Y) > 0.8 * len(V)


def test_round16_variants_off_by_default():
    e = asdict(PRESETS["ours_e1k"])
    assert not e["body_feet"] and not any(c.body_feet for k, c in PRESETS.items() if k not in ("ours_e1kp", "ours_e1kps"))
    for k, f in {"ours_e1kp": {"body_feet"}, "ours_e1ks": {"sigma"}, "ours_e1kps": {"body_feet", "sigma"}}.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != e[n]} == f
    assert PRESETS["ours"] is PRESETS["ours_e1k"]


def test_rigid_preset_matches_full_without_held_object(bodies, clothed, model):
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Y1, _, i1 = repose(X, F, src, tgt, W, PRESETS["full"])
    Y2, _, i2 = repose(X, F, src, tgt, W, PRESETS["full_rigid"])
    assert i2["hold"] is None and np.abs(Y1 - Y2).max() < 1e-9


def test_clear_head_leaves_head_untouched(bodies, model):
    src, _ = bodies
    W = model.lbs_weights.numpy()
    V = src.verts.numpy().astype(np.float64)
    head = np.isin(W.argmax(1), HEAD_JOINTS)
    X = V + np.where(head, -0.005, 0.01)[:, None] * vertex_normals(V, src.faces)
    moved = {}
    for p in ("full_clear", "full_clear_head"):
        Y, _, info = repose(X, src.faces, src, src, W, PRESETS[p])
        h = np.isin(info["weights"].argmax(1), HEAD_JOINTS)
        moved[p] = np.percentile(np.linalg.norm(Y - info["X"], axis=1)[h], 95)
    assert moved["full_clear_head"] < 1e-4 and moved["full_clear"] > 3e-3


def test_canonical_far_path_identity(bodies, clothed, model):
    """Through the canonical pose and back to the same pose is the identity; a new pose moves it."""
    from repose.pipeline import canonical
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    from repose.skinning import skin
    Xs, _, Ws, info = skin(X, F, src, W)
    assert np.abs(canonical(Xs, Ws, dict(info), src, src) - Xs).max() < 1e-5
    assert np.abs(canonical(Xs, Ws, dict(info), src, tgt) - Xs).max() > 1e-2


def test_region_errors_zero_on_same_surface():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
    from eval_4ddress_oracle import region_errors
    rng = np.random.default_rng(0)
    V = rng.uniform(-0.5, 0.5, (4000, 3))
    L = rng.integers(0, 6, len(V)).astype(float)
    J = rng.uniform(-0.5, 0.5, (22, 3))
    same = region_errors(V, L, J, V, L, J)
    assert set(same) >= {"cd_skin", "cd_outer", "cd_band0"} and max(same.values()) == 0.0
    moved = region_errors(V + [0.002, 0, 0], L, J, V, L, J)
    assert all(0 < v <= 0.2 + 1e-9 for v in moved.values())


def _toy_fit_run(**kw):
    from repose import bodyfit as BF
    torch.manual_seed(0)
    H = 512
    rows = torch.linspace(-1, 1, H)
    calls = []

    def smpl_forward(betas, pose, orient):
        v = torch.stack([betas[:, :3] + pose[:, 0, :, 0] + orient[:, 0, :, 1]] * 4, 1)
        return v, None, v

    def render_normal(verts, faces):
        img = torch.tanh(rows.view(1, 1, H, 1) * verts[:, :1, :1].unsqueeze(-1) * 4).expand(1, 3, H, H)
        return img, img.flip(-1)

    def get_masks():
        m = (render_normal(state["v"], None)[0][:, 0] > 0).float()
        return m, m

    class Net:
        def netG(self, t):
            calls.append(1)
            return t["T_normal_F"].detach() * 0.5, t["T_normal_B"].detach() * 0.5

    state = {}
    real = smpl_forward

    def tracked(*a):
        out = real(*a)
        state["v"] = out[0]
        return out

    data = {"img_mask": (rows.view(1, H, 1) > 0).float().expand(1, H, H), "smpl_faces": None,
            "img_icon": torch.zeros(1, 3, H, H), "landmark": torch.rand(1, 4, 3)}
    eye6 = torch.tensor([1.0, 0, 0, 0, 1, 0])
    fit = BF.Fit(eye6.view(1, 1, 6), eye6.repeat(1, 2, 1), torch.zeros(1, 10), torch.zeros(1, 1, 3),
                 torch.ones(1, 1, 1))
    from pytorch3d.transforms import rotation_6d_to_matrix
    _, _, h = BF.run(data, fit, tracked, render_normal, get_masks, Net(), torch.tensor([[0, 0], [1, 1]]),
                     [0, 1, 2, 3], rotation_6d_to_matrix, steps=30, device="cpu", **kw)
    return fit.betas.detach().clone(), h, len(calls)


def test_bodyfit_normal_every_and_early_stop():
    b0, h0, n0 = _toy_fit_run()
    b1, h1, n1 = _toy_fit_run(normal_every=1, timer={})
    assert torch.equal(b0, b1) and h0 == h1 and n0 == n1 == 30
    _, _, n5 = _toy_fit_run(normal_every=5)
    assert n5 == 6
    _, h_es, _ = _toy_fit_run(early_stop=0.5)
    assert 10 < len(h_es) < 30


def test_fast_raster_sets_binning():
    """fast_raster keeps the renderer's settings except the binning, for both raster types."""
    from types import SimpleNamespace
    from repose.bodyfit import fast_raster

    class Render:
        def init_renderer(self, camera, type="mesh", bg="gray"):
            st = SimpleNamespace(bin_size=-1, faces_per_pixel=30 if type != "mask" else 50)
            setattr(self, "silhouetteRas" if type == "mask" else "meshRas", SimpleNamespace(raster_settings=st))

    r = fast_raster(Render())
    for t, k, fpp in (("rgb", "meshRas", 30), ("mask", "silhouetteRas", 50)):
        r.init_renderer(None, t)
        st = getattr(r, k).raster_settings
        assert st.bin_size is None and st.faces_per_pixel == fpp


def test_presets_positional_fields():
    # presets are written positionally (weights, contact, blend, anchor, refine)
    assert not PRESETS["lbs_knn"].anchor and not PRESETS["lbs_knn"].refine
    assert PRESETS["anchor"].anchor and not PRESETS["anchor"].refine
    assert [k for k, c in PRESETS.items() if c.canon] == ["ours_canon"]


def test_round5_input_surface_variants_on_the_20_iteration_base():
    base = asdict(PRESETS["ours_i20"])   # the base these variants were tested against
    assert not base["body_hands"] and base["smooth_input"] == 0
    for k in ("ours_bhsm", "ours_bhsm3", "ours_bhsm5"):
        diff = {f for f, v in asdict(PRESETS[k]).items() if v != base[f]}
        assert diff == {"body_hands", "smooth_input"}
    on = [k for k, c in PRESETS.items() if (c.body_hands or c.smooth_input) and c.refine_iters == 20 and not c.phys_mid]
    assert sorted(on) == ["ours_bh", "ours_bhsm", "ours_bhsm3", "ours_bhsm5", "ours_sm"]


def test_clearance_variants_off_by_default():
    base = asdict(PRESETS["ours_i20"])   # the base these variants were tested against
    assert base["refine_eps"] == base["phys_margin"] == 0.002 and base["max_edge"] == 0.02
    assert base["lam"] == 1.0 and base["refine_iters"] == 20
    assert PRESETS["ours"] == PRESETS["ours_e1k"] and PRESETS["ours_i40"].refine_iters == 40
    fields = {"ours_m3": {"refine_eps", "phys_margin"}, "ours_m4": {"refine_eps", "phys_margin"},
              "ours_m6": {"refine_eps", "phys_margin"}, "ours_m8": {"refine_eps", "phys_margin"},
              "ours_m4e1": {"refine_eps", "phys_margin", "max_edge"}, "ours_m6e1": {"refine_eps", "phys_margin", "max_edge"},
              "ours_lam03": {"lam"}, "ours_lam3": {"lam"}, "ours_i40": {"refine_iters"}}
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f
    assert PRESETS["ours_m4"].refine_eps == PRESETS["ours_m4"].phys_margin == 0.004
    seq = asdict(PRESETS["ours_ab3_f5"])
    for k in ("ours_ab3_f5_m4", "ours_ab3_f5_m6"):
        assert {n for n, v in asdict(PRESETS[k]).items() if v != seq[n]} == {"refine_eps", "phys_margin"}
    assert [k for k, c in PRESETS.items() if c.refine_eps != 0.002] == ["ours_m3", "ours_m4", "ours_m6", "ours_m8", "ours_m4e1",
                                                                       "ours_m6e1", "ours_ab3_f5_m4", "ours_ab3_f5_m6"]


def test_refine_eps_sets_clearance():
    # a vertex inside a sphere is pushed out to the requested clearance
    from repose.deform import resolve_penetration
    import trimesh
    ball = trimesh.creation.icosphere(subdivisions=3, radius=0.2)
    body = type("B", (), {"verts": ball.vertices, "faces": ball.faces})()
    Yv = trimesh.creation.icosphere(subdivisions=2, radius=0.195)
    for eps in (0.002, 0.006):
        Y = resolve_penetration(Yv.vertices, Yv.faces, body, np.full(len(Yv.vertices), np.inf), eps=eps)
        assert np.linalg.norm(Y, axis=1).min() > 0.2 + eps - 0.001


def test_cap_and_mid_variants_off_by_default():
    base = asdict(PRESETS["ours_i20"])   # the base these variants were tested against
    assert base["cap_edge"] == 0.0 and not base["phys_mid"]
    fields = {"ours_cap": {"cap_edge"}, "ours_mid": {"phys_mid"}, "ours_cap_mid": {"cap_edge", "phys_mid"}}
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f
    assert [k for k, c in PRESETS.items() if (c.cap_edge or c.phys_mid) and not c.phys_contact] == list(fields) + ["ours_d1"]


def test_cloth_mid_keeps_edge_midpoints_outside():
    # a coarse shell around a sphere: its vertices are clear but its edges cut chords into the body
    import trimesh
    from repose.geometry import signed_distance
    from repose.physics import Cloth, solve
    ball = trimesh.creation.icosphere(subdivisions=4, radius=0.2)
    body = type("B", (), {"verts": ball.vertices, "faces": ball.faces})()
    shell = trimesh.creation.icosphere(subdivisions=1, radius=0.2025)
    X, F = shell.vertices, shell.faces
    E = shell.edges_unique

    def mids(Y):
        return signed_distance(0.5 * (Y[E[:, 0]] + Y[E[:, 1]]), ball.vertices, ball.faces)[0]

    floor = np.full(len(X), 0.002)
    out = {m: solve(Cloth(X, F, "cpu"), X, np.ones(len(X)), body, floor, mid=m, gravity=False) for m in (False, True)}
    assert mids(out[False]).min() < -0.001 and mids(out[True]).min() > 0.001
    l0 = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    l1 = np.linalg.norm(out[True][E[:, 0]] - out[True][E[:, 1]], axis=1)
    assert np.abs(l1 / l0 - 1).mean() < 0.06


def test_contact_variants_off_by_default():
    base = asdict(PRESETS["ours_i20"])   # the base these variants were tested against
    assert base["phys_contact"] == 0.0 and base["phys_mid_floor"] >= 1.0
    fields = {"ours_pmid": {"phys_mid", "phys_contact"}, "ours_pmid0": {"phys_mid", "phys_contact", "phys_mid_floor"},
              "ours_pmid_i30": {"phys_mid", "phys_contact", "phys_iters"}}
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f
    assert [k for k, c in PRESETS.items() if c.phys_contact or c.phys_mid_floor < 1.0] == \
        ["ours"] + list(fields) + ["ours_c1", "ours_c2", "ours_c3", "ours_d2", "ours_d3", "ours_e1", "ours_e1k", "ours_e1kh", "ours_e1kt", "ours_e1kf",
                          "ours_e1kp", "ours_e1ks", "ours_e1kps"] + [k for k in LOO if k != "loo_mid"] + ["ours_e1kx", "ours_e1kxb", "ours_e1kb"]


def test_cloth_contact_keeps_midpoints_outside_with_less_stretch():
    # same coarse shell as above: with the contacts in the global step the lift is spread over the
    # shell, so the midpoints stay outside with less stretch than with projections alone
    import trimesh
    from repose.geometry import signed_distance
    from repose.physics import Cloth, solve
    ball = trimesh.creation.icosphere(subdivisions=4, radius=0.2)
    body = type("B", (), {"verts": ball.vertices, "faces": ball.faces})()
    shell = trimesh.creation.icosphere(subdivisions=1, radius=0.2025)
    X, F = shell.vertices, shell.faces
    E = shell.edges_unique
    l0 = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    floor = np.full(len(X), 0.002)
    out = {k: solve(Cloth(X, F, "cpu"), X, np.ones(len(X)), body, floor, mid=True, gravity=False, k_c=k)
           for k in (0.0, 1e6)}
    stretch = {k: np.abs(np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1) / l0 - 1).mean() for k, Y in out.items()}
    sd = signed_distance(0.5 * (out[1e6][E[:, 0]] + out[1e6][E[:, 1]]), ball.vertices, ball.faces)[0]
    assert sd.min() > 0.001
    assert stretch[1e6] < stretch[0.0]


def test_cloth_variants_off_by_default():
    base = asdict(PRESETS["ours_i40"])
    assert base["refine_iters"] == 40 and base["clear_head"] and base["phys_iters"] == 15
    c1 = {"phys_mid", "phys_contact", "phys_iters"}
    fields = {"ours_c1": c1, "ours_c2": c1 | {"phys_mid_floor"}, "ours_c3": c1 | {"clear_head"}}
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f
    assert PRESETS["ours_c1"].phys_contact == 1e6 and PRESETS["ours_c1"].phys_iters == 30
    assert PRESETS["ours_c2"].phys_mid_floor == 0.0 and not PRESETS["ours_c3"].clear_head


def test_local_variants_off_by_default():
    base = asdict(PRESETS["ours_i40"])
    assert base["phys_local"] == 0.0
    fields = {"ours_d1": {"phys_mid"}, "ours_d2": {"phys_mid", "phys_contact", "phys_local"},
              "ours_d3": {"phys_mid", "phys_contact", "phys_iters", "phys_local"}}
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f
    assert [k for k, c in PRESETS.items() if c.phys_local] == ["ours_d2", "ours_d3"]


def test_phys_local_keeps_default_solve_away_from_body(bodies, clothed, model):
    """phys_local: the default cloth solve where it is clear of the body by 2 r, the variant's solve within r."""
    from dataclasses import replace
    from repose.geometry import signed_distance
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Y0, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_i40"])
    Yc, _, _ = repose(X, F, src, tgt, W, PRESETS["ours_c1"])
    Yl, _, _ = repose(X, F, src, tgt, W, replace(PRESETS["ours_c1"], phys_local=0.005))
    sd = signed_distance(Y0, tgt.verts, tgt.faces)[0]
    far, near = sd > 0.0105, sd < 0.0045
    assert far.any() and near.any()
    assert np.abs(Yl[far] - Y0[far]).max() < 2e-3                # scatter-add order only
    assert np.abs(Yl[near] - Yc[near]).max() < 2e-3              # scatter-add order only
    assert np.abs(Yc[near] - Y0[near]).max() > 1e-3

@pytest.mark.parametrize("joint", [15, 12, 25, 47])
def test_penetration_cloth_drops_head_and_hand_faces(joint):
    # a shell whose upper half dips 1 cm into a ball and whose lower half is clear: the upper half is
    # skinned to the head / neck / a hand, so on the cloth almost nothing penetrates
    import trimesh
    from repose.metrics import cloth_faces, cloth_vertices, penetration_cloth
    ball = trimesh.creation.icosphere(subdivisions=4, radius=0.2)
    body = type("B", (), {"verts": ball.vertices, "faces": ball.faces})()
    S = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    up = S.vertices[:, 2] > 0
    V = S.vertices * np.where(up, 0.19, 0.21)[:, None]
    W = np.zeros((len(V), 55))
    W[up, joint], W[~up, 3] = 1.0, 1.0
    cloth = cloth_faces(S.faces, W)
    assert 0.3 < cloth.mean() < 0.7
    assert penetration_rate(V, S.faces, body) > 0.4
    assert penetration_cloth(V, S.faces, body, cloth) < 0.05
    assert (cloth_vertices(W) == ~up).all()            # the dipping half is head / neck / hand, not cloth
    W[up, joint], W[up, 3] = 0.0, 1.0           # the same shell skinned to the torso: all of it is cloth
    assert cloth_faces(S.faces, W).all()
    assert cloth_vertices(W).all()
    assert penetration_cloth(V, S.faces, body, cloth_faces(S.faces, W)) == pytest.approx(
        penetration_rate(V, S.faces, body))


def test_penetration_cloth_drops_buried_samples():
    # the body intersects itself (a small ball half inside a big one); a shell around the small ball
    # penetrates in part, and where the closest body surface is buried in the big ball no cloth
    # placement can clear it, so those samples leave both counts
    import trimesh
    from repose.metrics import penetration_cloth, penetration_split
    a = trimesh.creation.icosphere(subdivisions=4, radius=0.2)
    b = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    body = type("B", (), {"verts": np.vstack([a.vertices, b.vertices + [0.2, 0, 0]]),
                          "faces": np.vstack([a.faces, b.faces + len(a.vertices)])})()
    S = trimesh.creation.icosphere(subdivisions=3, radius=0.09)
    V = S.vertices + [0.24, 0, 0]
    pen, buried = penetration_split(V, S.faces, body)
    assert 0.1 < buried < pen < 0.95
    m2 = penetration_cloth(V, S.faces, body, np.ones(len(S.faces), bool))
    assert m2 == pytest.approx((pen - buried) / (1 - buried)) and m2 < pen - 0.05


def test_smooth_keep_head_leaves_head_as_reconstructed(bodies, clothed, model):
    """smooth_keep_head: the input smoothing moves the body but not the head; the mask ramps off over a few rings."""
    from repose.geometry import humphrey_smooth
    from repose.pipeline import head_mask
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    used = np.unique(F)
    m = head_mask(X, F, src.verts, W)
    head = np.isin(W.argmax(1), HEAD_JOINTS)              # clothed vertex i lies over body vertex i
    assert (m[head] == 1).all() and (m[~head] < 1).any() and ((m > 0) & (m < 1)).any()
    cfg = replace(PRESETS["ours_i40"], smooth_input=3, smooth_keep_head=True, max_edge=0, contact=False)
    _, _, info = repose(X, F, src, tgt, W, cfg)
    Xs, plain = info["X"][:len(X)], humphrey_smooth(X, F, 3)
    keep, free = np.intersect1d(np.flatnonzero(head), used), np.intersect1d(np.flatnonzero(m == 0), used)
    assert np.abs(Xs[keep] - X[keep]).max() < 1e-12
    assert np.allclose(Xs[free], plain[free]) and np.abs(plain[free] - X[free]).max() > 1e-4


def test_input_surface_variants_off_by_default():
    base = asdict(PRESETS["ours_i40"])
    assert base["smooth_input"] == 0 and not base["body_hands"]
    c1 = {"phys_mid", "phys_contact", "phys_iters"}
    fields = {"ours_e1": c1 | {"body_hands", "smooth_input"}, "ours_e2": {"body_hands", "smooth_input"}}
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f
        assert PRESETS[k].smooth_input == 3
    keep = {"ours_e1k": c1 | {"body_hands", "smooth_input", "smooth_keep_head"}, "ours_e1kh": c1 | {"smooth_input", "smooth_keep_head"}}
    for k, f in keep.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f
    assert [k for k, c in PRESETS.items() if c.smooth_keep_head] == ["ours", "ours_e1k", "ours_e1kh", "ours_e1kt", "ours_e1kf", "ours_e1kp", "ours_e1ks", "ours_e1kps"] + LOO + ["ours_e1kx", "ours_e1kxb", "ours_e1kb"]


LOO = ["loo_knn", "loo_contact", "loo_anchor", "loo_refine", "loo_clear", "loo_cloth", "loo_mid", "loo_i20", "loo_hands", "loo_smooth"]


def test_leave_one_out_changes_one_component():
    base = asdict(PRESETS["ours"])
    for k in LOO:
        diff = {n for n, v in asdict(PRESETS[k]).items() if v != base[n]}
        if k == "loo_mid":
            assert diff == {"phys_mid", "phys_contact", "phys_iters"}
        else:
            assert len(diff) == 1, (k, diff)


def _tube(radius, sides=8, levels=5, height=0.2):
    th = 2 * np.pi * np.arange(sides) / sides
    z = np.linspace(-height / 2, height / 2, levels)
    V = np.array([[radius * np.cos(t), radius * np.sin(t), h] for h in z for t in th])
    F = []
    for l in range(levels - 1):
        for s in range(sides):
            a, b = l * sides + s, l * sides + (s + 1) % sides
            F += [[a, b, b + sides], [a, b + sides, a + sides]]
    return V, np.array(F)


def test_repair_lifts_face_interiors_over_a_cylinder():
    # a coarse tube whose vertices are clear of a cylinder but whose faces cut chords into it
    import trimesh
    from repose.geometry import face_normals
    from repose.metrics import penetration_rate
    from repose.repair import repair
    cyl = trimesh.creation.cylinder(radius=0.1, height=1.0, sections=96)
    body = type("B", (), {"verts": cyl.vertices, "faces": cyl.faces})()
    V, F = _tube(0.1025)
    assert penetration_rate(V, F, body) > 0.5
    Y, st = repair(V, F, body, eps=0.002)
    assert st["before"] > 0 and st["after"] < st["before"] / 4
    assert penetration_rate(Y, F, body) < 0.01
    ang = np.degrees(np.arccos(np.clip((face_normals(V, F) * face_normals(Y, F)).sum(1), -1, 1)))
    assert ang.max() < 10.0 and np.linalg.norm(Y - V, axis=1).max() < 0.02
    Y0, _ = repair(V, F, body, eps=0.002, stretch=0.0)         # without the edge term the lift is a pure translation of the faces
    ang0 = np.degrees(np.arccos(np.clip((face_normals(V, F) * face_normals(Y0, F)).sum(1), -1, 1)))
    assert ang0.max() < 1.0


def test_repair_keeps_clean_faces_and_pinned_ring():
    import trimesh
    from repose.repair import repair
    cyl = trimesh.creation.cylinder(radius=0.1, height=1.0, sections=96)
    body = type("B", (), {"verts": cyl.vertices, "faces": cyl.faces})()
    V, F = _tube(0.1025, sides=16, levels=7)
    V = V.copy()
    V[:, :2] *= np.where(np.arange(len(V)) % 16 < 3, 0.99, 1.3)[:, None]     # a few dipping faces; the rest far from the body
    Y, st = repair(V, F, body, eps=0.002)
    far = (np.arange(len(V)) % 16 >= 6) & (np.arange(len(V)) % 16 <= 12)
    assert np.abs(Y[far] - V[far]).max() < 1e-9
    assert st["after"] <= st["before"]


def test_repair_variants_off_by_default():
    base = asdict(PRESETS["ours_i40"])
    assert not base["phys_tri"]
    assert {n for n, v in asdict(PRESETS["ours_tri"]).items() if v != base[n]} == {"phys_tri"}
    assert [k for k, c in PRESETS.items() if c.phys_tri] == ["ours_tri", "ours_e1kt"]
    e = asdict(PRESETS["ours_e1k"])
    assert {n for n, v in asdict(PRESETS["ours_e1kt"]).items() if v != e[n]} == {"phys_tri"}
    assert PRESETS["ours"] is PRESETS["ours_e1k"] and not PRESETS["ours"].phys_tri


def test_face_shift_off_by_default():
    e = asdict(PRESETS["ours_e1k"])
    assert not e["phys_face"] and not any(c.phys_face for k, c in PRESETS.items() if k != "ours_e1kf")
    assert {n for n, v in asdict(PRESETS["ours_e1kf"]).items() if v != e[n]} == {"phys_face"}


def test_face_weight_taper_is_continuous(bodies, model):
    from repose.face import face_weight, smoothstep
    s = np.linspace(-1, 2, 301)
    y = smoothstep(s, 0.3, 0.7)
    assert y.min() == 0 and y.max() == 1 and (np.diff(y) >= 0).all() and np.abs(np.diff(y)).max() < 0.04
    src, _ = bodies
    V, F = src.verts.numpy().astype(np.float64), src.faces
    w = face_weight(V, F, src, model.lbs_weights.numpy(), (0.0, 0.0, 1.0))
    assert w.min() >= 0 and w.max() <= 1 and w.max() > 0.99
    ctr = V[w > 0.5].mean(0)
    assert ctr[1] > V[:, 1].mean() + 0.25 and ctr[2] > V[:, 2].mean() + 0.03   # the patch is on the front of the head, above the shoulders
    e = np.asarray(F)[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    assert np.abs(w[e[:, 0]] - w[e[:, 1]]).max() < 0.5             # no step across an edge
    assert w[np.isin(model.lbs_weights.numpy().argmax(1), [1, 2, 4, 5, 7, 8])].max() < 1e-6    # legs untouched


def _ball_patch(depth):
    import trimesh
    from types import SimpleNamespace
    body = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    X = np.asarray(body.vertices) * (1 - depth / 0.1)             # a skin surface buried by `depth`
    return SimpleNamespace(verts=np.asarray(body.vertices), faces=np.asarray(body.faces)), X, np.asarray(body.faces)


@pytest.mark.parametrize("depth, lo, hi", [(0.0, 0.0, 0.0), (-0.002, 0.0, 0.0), (0.0015, 0.0013, 0.0035), (0.02, 0.003, 0.003)])
def test_face_shift_t_within_bounds(depth, lo, hi):
    from repose.face import face_shift
    body, X, F = _ball_patch(depth)
    w = np.clip((X[:, 2] / 0.1 - 0.2) / 0.3, 0, 1)                  # front cap, tapering to 0
    f = np.array([0.0, 0.0, 1.0])
    t, info = face_shift(X, F, w, f, body, t_max=0.003)
    assert 0.0 <= t <= 0.003 and lo - 1e-9 <= t <= hi + 1e-9
    assert info["J"] <= info["J0"] + 1e-18


def test_face_shift_flag_off_is_identical_and_moves_only_the_face(bodies, clothed, model):
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    base = PRESETS["ours_e1k"]
    Y0, F0, _ = repose(X, F, src, tgt, W, base)
    Y1, F1, i1 = repose(X, F, src, tgt, W, replace(PRESETS["ours_e1kf"], phys_face=False))
    assert "face" not in i1 and np.array_equal(F0, F1) and np.abs(Y0 - Y1).max() < 1e-3      # the solve itself varies by ~0.4 mm between runs
    Y2, F2, i2 = repose(X, F, src, tgt, W, replace(PRESETS["ours_e1kf"], phys_face_cam=(0.0, 0.0, 1.0)))
    d = np.linalg.norm(Y2 - Y1, axis=1)
    assert 0.0 <= i2["face"]["t"] <= 0.003 and d.max() <= 0.003 + 1e-3
    legs = np.isin(i2["weights"].argmax(1), [1, 2, 4, 5, 7, 8, 10, 11])
    assert d[legs].max() < 1e-3


def test_round18_variants_off_by_default():
    from repose.pipeline import Config
    assert not Config().collide_exterior and not Config().clear_head_back
    base = asdict(PRESETS["ours_e1k"])
    for k, f in {"ours_e1kx": {"collide_exterior"}, "ours_e1kxb": {"collide_exterior", "clear_head_back"},
                 "ours_e1kb": {"clear_head_back"}}.items():
        assert {n for n, v in asdict(PRESETS[k]).items() if v != base[n]} == f


def _two_balls():
    import trimesh
    from types import SimpleNamespace
    a = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    b = a.copy()
    b.apply_translation([0.12, 0.0, 0.0])                         # overlaps a between x = 0.02 and x = 0.1
    V = np.concatenate([a.vertices, b.vertices])
    F = np.concatenate([a.faces, b.faces + len(a.vertices)])
    return SimpleNamespace(verts=V, faces=F)


def test_exterior_faces_leave_out_the_buried_part():
    from repose.geometry import exterior_faces, signed_distance
    body = _two_balls()
    on = exterior_faces(body.verts, body.faces)
    c = body.verts[body.faces].mean(1)
    buried = np.linalg.norm(c[:len(body.faces) // 2] - [0.12, 0, 0], axis=1) < 0.098
    assert not np.isin(np.flatnonzero(buried), on).any() and 0.6 * len(body.faces) < len(on) < len(body.faces)
    p = np.array([[0.06, 0.0, 0.0]])                              # inside both balls, 4 cm from either buried wall
    s_all = signed_distance(p, body.verts, body.faces)[0][0]
    s_out = signed_distance(p, body.verts, body.faces, on)[0][0]
    assert -0.045 < s_all < -0.035 and s_out < -0.07              # the way out of the union is through the outer surface


def test_exterior_refinement_clears_a_patch_inside_two_parts():
    import trimesh
    from repose.deform import resolve_penetration
    from repose.geometry import signed_distance
    body = _two_balls()
    patch = trimesh.creation.icosphere(subdivisions=2, radius=0.01)
    Y = np.asarray(patch.vertices) + [0.06, 0.0, 0.04]               # a small closed patch inside both balls
    F = np.asarray(patch.faces)
    margin = np.full(len(Y), np.inf)
    Y1 = resolve_penetration(Y, F, body, margin, iters=40, exterior=True)
    assert signed_distance(Y1, body.verts, body.faces)[0].min() > 0.0005          # outside the union
    Y0 = resolve_penetration(Y, F, body, margin, iters=40)
    assert signed_distance(Y0, body.verts, body.faces)[0].min() < 0.0


def test_round19_candidates_off_by_default():
    from repose.pipeline import Config, PRESETS_R19
    assert Config().avatar_parts == () and Config().sleeve_keep == 0.0 and not Config().face_stretch
    assert not any(c.face_stretch for c in PRESETS.values())
    assert PRESETS["ours"] is PRESETS["ours_e1k"]
    assert not set(PRESETS_R19) & set(PRESETS)
    assert not any(c.avatar_parts or c.sleeve_keep for c in PRESETS.values())
    e = asdict(PRESETS["ours_e1k"])
    fields = {"ours_r19_thigh": {"avatar_parts"}, "ours_r19_avb": {"avatar_parts"}, "ours_r19_sleeve": {"sleeve_keep"},
              "ours_r19_face": {"face_stretch"},
              "ours_r19_g1": {"smooth_input"}, "ours_r19_g2": {"smooth_input"}, "ours_r19_g3": {"refine_eps", "phys_margin"},
              "ours_r19_g4": {"sigma"}, "ours_r19_g5": {"phys_near"}, "ours_r19_g6": {"phys_bend"}, "ours_r19_g7": {"lam"},
              "ours_r19_g8": {"refine_iters"}}
    assert set(fields) == set(PRESETS_R19)
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS_R19[k]).items() if v != e[n]} == f


def test_avatar_surface_moves_tight_cloth_only(bodies, clothed, model):
    from repose.econ_io import avatar_surface
    from repose.pipeline import TORSO_THIGHS
    from scipy.spatial import cKDTree
    src, _ = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    N = vertex_normals(X, F)
    lab = W.argmax(1)[cKDTree(src.verts.numpy()).query(X)[1]]
    thigh, head = np.isin(lab, [1, 2]), np.isin(lab, HEAD_JOINTS)
    Y, w = avatar_surface(X, F, X + 0.005 * N, F, src, W, TORSO_THIGHS)
    d = np.linalg.norm(Y - X, axis=1)
    assert np.median(d[thigh]) > 0.0045 and d.max() < 0.0051
    assert d[head].max() < 1e-12 and w.min() >= 0 and w.max() <= 1
    Y, w = avatar_surface(X, F, X + [1.0, 0.0, 0.0], F, src, W, TORSO_THIGHS)   # out of reach: kept
    assert np.abs(Y - X).max() < 1e-12


def test_avatar_parts_needs_the_avatar_surface(bodies, clothed, model):
    from repose.pipeline import PRESETS_R19
    src, tgt = bodies
    X, F = clothed
    with pytest.raises(ValueError):
        repose(X, F, src, tgt, model.lbs_weights.numpy(), PRESETS_R19["ours_r19_thigh"])


def test_sleeve_keep_holds_the_taper_off_the_wrist(bodies, clothed, model):
    from repose.geometry import closest_on_mesh
    from repose.skinning import replace_hands
    src, _ = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    V = src.verts.numpy().astype(np.float64)
    Y0, G0 = replace_hands(X, F, V, src.faces, W, src.joints)
    Y1, G1 = replace_hands(X, F, V, src.faces, W, src.joints, sleeve=0.0)
    assert np.array_equal(Y0, Y1) and np.array_equal(G0, G1)
    Y2, G2 = replace_hands(X, F, V, src.faces, W, src.joints, sleeve=0.004)
    assert np.array_equal(G0, G2)
    moved = np.linalg.norm(Y2 - Y0, axis=1) > 1e-9
    assert moved.sum() > 10
    d0, d2 = closest_on_mesh(Y0[moved], V, src.faces)[0], closest_on_mesh(Y2[moved], V, src.faces)[0]
    assert (d2 > d0).all() and (d2 - d0).max() < 0.004


def test_limit_stretch_on_a_stretched_patch():
    from repose.face import limit_stretch
    n = 9
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) * 0.005
    X = np.c_[g, np.zeros(len(g))]
    q = np.arange(n * n).reshape(n, n)
    a, b, c, d = q[:-1, :-1].ravel(), q[1:, :-1].ravel(), q[1:, 1:].ravel(), q[:-1, 1:].ravel()
    F = np.concatenate([np.c_[a, d, c], np.c_[a, c, b]])          # normals along -z, towards the camera
    Y = X.copy()
    Y[:, 0] += 0.3 * np.clip(g[:, 0] - 0.02, 0.0, 0.005)              # one column of cells stretched 1.3x
    Y[:, 2] = 0.002 * np.sin(g[:, 0] * 50)
    Y2, moved = limit_stretch(X, Y, F, np.ones(len(X)), np.eye(4), (0.0, 0.0, -1.0), cap=0.002)
    edge = np.zeros(len(X), bool)
    edge[np.r_[q[0], q[-1], q[:, 0], q[:, -1]]] = True
    assert moved.sum() == (~edge).sum() and np.array_equal(Y2[edge], Y[edge])
    assert np.array_equal(Y2[:, 2], Y[:, 2])                         # depth kept
    assert np.linalg.norm(Y2 - Y, axis=1).max() <= 0.002 + 1e-12
    T = F[~edge[F].any(1)]                                            # triangles off the pinned border

    def stretch(V):                                                   # worst and mean log-stretch
        Es = np.stack([X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]], 2)[:, :2]
        Et = np.stack([V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]], 2)[:, :2]
        s = np.linalg.svd(Et @ np.linalg.inv(Es), compute_uv=False)
        return s[:, 0].max(), np.abs(np.log(s)).max(1).mean()
    (w0, m0), (w1, m1) = stretch(Y), stretch(Y2)
    assert w0 > 1.29 and w1 < w0 - 0.1 and m1 < m0


def test_r22_presets_change_only_their_fields():
    from repose.pipeline import Config, PRESETS_R22
    e = asdict(PRESETS["ours_e1k"])
    assert PRESETS["ours"] == PRESETS["ours_e1k"]
    assert not Config().avatar_prov and Config().phys_slip == 0.0 and Config().inpaint_order == 1
    fields = {"ours_r22_prov": {"avatar_prov"}, "ours_r22_slip": {"phys_slip"}, "ours_r22_bih": {"inpaint_order"},
              "ours_r22_prov_slip": {"avatar_prov", "phys_slip"}, "ours_r22_cal": {"offset_cal"}}
    assert set(fields) == set(PRESETS_R22)
    for k, f in fields.items():
        assert {n for n, v in asdict(PRESETS_R22[k]).items() if v != e[n]} == f


def test_view_visible_hides_the_middle_layer():
    from repose.geometry import view_visible
    g = np.stack(np.meshgrid(np.arange(11), np.arange(11), indexing="ij"), -1).reshape(-1, 2) * 0.01
    q = (np.arange(10)[:, None] * 11 + np.arange(10)[None]).ravel()
    tri = np.concatenate([np.stack([q, q + 11, q + 1], 1), np.stack([q + 1, q + 11, q + 12], 1)])
    V = np.concatenate([np.c_[g, np.full(len(g), z)] for z in (0.0, 0.05, 0.1)])
    F = np.concatenate([tri + k * len(g) for k in range(3)])
    vis = view_visible(V, F).reshape(3, -1)
    assert vis[0].all() and vis[2].all() and not vis[1].any()


def test_avatar_surface_mask_replaces_the_part_mask(bodies, clothed, model):
    from repose.econ_io import avatar_surface
    src, _ = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    N = vertex_normals(X, F)
    Y, w = avatar_surface(X, F, X + 0.005 * N, F, src, W, (), mask=np.zeros(len(X)))
    assert np.abs(Y - X).max() < 1e-12
    Y, w = avatar_surface(X, F, X + 0.005 * N, F, src, W, (), mask=np.ones(len(X)))
    d = np.linalg.norm(Y - X, axis=1)
    assert np.median(d) > 0.0045 and d.max() < 0.0051


def test_filled_mask_marks_sides_near_the_body(bodies, clothed):
    from repose.pipeline import filled_mask
    src, _ = bodies
    X, F = clothed
    m = filled_mask(X, F, src.verts.numpy(), src.faces)
    nz = np.abs(vertex_normals(X, F)[:, 2])
    assert set(np.unique(m)) <= {0.0, 1.0}
    assert m[nz < 0.2].mean() > 0.9 and 0.05 < m.mean() < 0.95
    assert not filled_mask(X + [0.0, 0.0, 1.0], F, src.verts.numpy(), src.faces).any()   # far from the body


def test_prov_preset_needs_the_avatar_and_keeps_an_identical_surface(bodies, clothed, model):
    from repose.pipeline import PRESETS_R22
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    with pytest.raises(ValueError):
        repose(X, F, src, tgt, W, PRESETS_R22["ours_r22_prov"])
    Y0, F0, _ = repose(X, F, src, tgt, W, PRESETS["ours"])
    Y1, F1, _ = repose(X, F, src, tgt, W, PRESETS_R22["ours_r22_prov"], avatar=(X.copy(), np.array(F)))
    assert np.array_equal(F0, F1) and np.abs(Y1 - Y0).max() < 1e-6


def test_slip_off_is_the_default_and_on_stays_close(bodies, clothed, model):
    from repose.pipeline import PRESETS_R22
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    Y0, F0, _ = repose(X, F, src, tgt, W, PRESETS["ours"])
    Y1, F1, _ = repose(X, F, src, tgt, W, replace(PRESETS["ours"], phys_slip=0.0))
    assert np.array_equal(Y0, Y1)
    Y2, F2, _ = repose(X, F, src, tgt, W, PRESETS_R22["ours_r22_slip"])
    d = np.linalg.norm(Y2 - Y0, axis=1)
    assert np.isfinite(Y2).all() and d.max() > 1e-5 and d.max() < 0.03


def test_biharmonic_inpaint_stays_on_the_simplex(bodies, clothed, model):
    from repose.skinning import inpaint
    X, F = clothed
    W = model.lbs_weights.numpy().astype(np.float64)
    known = np.ones(len(X), bool)
    known[np.abs(X[:, 1] - np.median(X[:, 1])) < 0.1] = False
    W2 = inpaint(X, F, W, known, fallback=W, order=2)
    assert np.allclose(W2[known], W[known] / W[known].sum(1, keepdims=True))
    assert (W2 >= 0).all() and np.allclose(W2.sum(1), 1.0)
    assert np.abs(W2 - inpaint(X, F, W, known, fallback=W)).max() > 1e-4


def test_offset_cal_parents_and_angles(model, bodies):
    from repose.calib import PARENTS, joint_angles
    assert np.array_equal(PARENTS, model.parents.numpy()[:55])
    src, tgt = bodies
    ang = joint_angles(src, tgt)
    assert ang.shape == (55,) and ang[18] > 40 and ang[16] < 1e-3 and np.isfinite(ang).all()


def test_offset_cal_off_is_default_and_on_moves_loose_vertices_inward(bodies, clothed, model):
    from repose.calib import load, offset_cal
    from repose.pipeline import PRESETS_R22
    src, tgt = bodies
    X, F = clothed
    W = model.lbs_weights.numpy()
    assert PRESETS["ours_e1k"].offset_cal is False and PRESETS_R22["ours_r22_cal"].offset_cal is True
    Y0, F0, _ = repose(X, F, src, tgt, W, PRESETS["ours_e1k"])
    Y1, F1, _ = repose(X, F, src, tgt, W, replace(PRESETS["ours_e1k"], offset_cal=False))
    assert np.array_equal(Y0, Y1)
    cal = load()
    assert cal["parts"] and all(c["b0"] < 0 for c in cal["parts"].values())
    Y = np.asarray(tgt.verts, dtype=np.float64) + 0.02
    alpha = np.full(len(Y), 0.3)
    Z = offset_cal(Y, W, alpha, src, tgt, cal)
    d = np.linalg.norm(Z - Y, axis=1)
    assert 0.002 < d.max() < 0.012
    assert np.array_equal(offset_cal(Y, W, np.ones(len(Y)), src, tgt, cal), Y)
    Y2, F2, _ = repose(X, F, src, tgt, W, PRESETS_R22["ours_r22_cal"])
    assert np.isfinite(Y2).all() and np.array_equal(F0, F2) and np.abs(Y2 - Y0).max() > 1e-5

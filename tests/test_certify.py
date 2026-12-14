"""Certified-clearance solve: covering radius, surface certificate (Lemma 1), feasibility invariant (Lemma 2), identity, release."""
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import trimesh

from repose import certify as C
from repose.geometry import signed_distance
from repose.metrics import sample_surface


def cylinder(r=0.1, h=0.6):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=128)
    return SimpleNamespace(verts=np.asarray(m.vertices, float), faces=np.asarray(m.faces, np.int64))


def sleeve(radius, nt=64, nz=30, h=0.3):
    """Open cylindrical shell around the z axis, radius(theta, z) a function or a number; edges about 1 cm."""
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    z = np.linspace(-h / 2, h / 2, nz)
    T, Z = np.meshgrid(th, z, indexing="ij")
    R = radius(T, Z) if callable(radius) else np.full(T.shape, float(radius))
    V = np.stack([R * np.cos(T), R * np.sin(T), Z], -1).reshape(-1, 3)
    idx = np.arange(nt * nz).reshape(nt, nz)
    F = []
    for i in range(nt):
        j = (i + 1) % nt
        for k in range(nz - 1):
            a, b, c, d = idx[i, k], idx[j, k], idx[j, k + 1], idx[i, k + 1]
            F += [[a, b, c], [a, c, d]]
    return V, np.asarray(F, np.int64)


def phi(P, body):
    return signed_distance(P, body.verts, body.faces)[0]


def test_covering_radius_and_grid():
    rng = np.random.default_rng(0)
    T = rng.normal(size=(300, 3, 3))
    T[:100, 2] = T[:100, 0] + 0.97 * (T[:100, 1] - T[:100, 0]) + 0.01 * rng.normal(size=(100, 3))   # obtuse slivers
    cov = C.covering_radius(T)
    u = rng.dirichlet(np.ones(3), 3000)
    worst = []
    for t, c in zip(T, cov):
        P = u @ t
        worst.append(np.linalg.norm(P[:, None] - t[None], axis=2).min(1).max())
        for m in (2, 3, 5):
            Q = np.r_[t, C.grid(m) @ t]
            assert np.linalg.norm(P[:, None] - Q[None], axis=2).min(1).max() <= c / m + 1e-12
    worst = np.asarray(worst)
    assert (worst <= cov + 1e-12).all()
    for t, c in zip(T, cov):                            # the bound is attained: circumcentre (acute) or longest-edge midpoint
        a, b = t[1] - t[0], t[2] - t[0]
        n = np.cross(a, b)
        cc = t[0] + (np.dot(a, a) * np.cross(b, n) + np.dot(b, b) * np.cross(n, a)) / (2 * np.dot(n, n))
        lam = np.linalg.solve(np.c_[a, b, n], cc - t[0])[:2]
        if lam.min() >= 0 and lam.sum() <= 1:
            w = [cc]
        else:                                           # on the longest edge, equidistant to one end and the third corner
            k = max(range(3), key=lambda i: np.linalg.norm(t[(i + 1) % 3] - t[(i + 2) % 3]))
            O, P, Q = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            ts = np.linspace(0, 1, 200001)[:, None]
            E = P + ts * (Q - P)
            w = [E[np.abs(np.linalg.norm(E - P, axis=1) - np.linalg.norm(E - O, axis=1)).argmin()],
                 E[np.abs(np.linalg.norm(E - Q, axis=1) - np.linalg.norm(E - O, axis=1)).argmin()]]
        w = max(w, key=lambda q: np.linalg.norm(t - q, axis=1).min())
        assert np.isclose(np.linalg.norm(t - w, axis=1).min(), c, rtol=1e-4)
    assert len(C.grid(1)) == 0 and len(C.grid(3)) == 7


def test_lemma1_random_faces_near_cylinder():
    body = cylinder()
    rng = np.random.default_rng(1)
    n = 400
    th, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(-0.2, 0.2, n)
    r = 0.1 + rng.uniform(-0.01, 0.02, n)
    c = np.stack([r * np.cos(th), r * np.sin(th), z], 1)
    T = c[:, None] + rng.uniform(-0.012, 0.012, (n, 3, 3))
    cov = C.covering_radius(T)
    m = np.maximum(np.ceil(cov / C.H_T), 1).astype(int)
    u = rng.dirichlet(np.ones(3), 400)
    for t, cv, mm in zip(T, cov, m):
        probes = np.r_[t, C.grid(int(mm)) @ t]
        lb = phi(probes, body).min() - cv / mm
        assert phi(u @ t, body).min() >= lb - 1e-9
        assert cv / mm <= C.H_T + 1e-12


def _dented(T, Z):
    return 0.1 - 0.006 * np.clip(np.cos(3 * T) * np.cos(np.pi * Z / 0.3 * 2), 0, None) + 0.0015


def test_solve_certifies_and_keeps_probes_feasible():
    body = cylinder()
    X, F = sleeve(0.104)
    S, _ = sleeve(_dented)
    assert (phi(S, body) < -0.002).any()                 # the start penetrates
    log = {}
    floor = np.full(len(X), C.EPS)
    Y, cert = C.solve(X, F, S, np.ones(len(X)), body, floor, iters=80, log=log)
    assert cert["holds"] and cert["released_faces"] == 0
    assert min(log["slack_trace"]) > 0                    # every probe strictly feasible at every iterate (Lemma 2)
    assert min(log["lb_trace"]) >= C.EPS - C.H_T - 1e-9  # Lemma 1 certificate at every iterate
    assert cert["stop"] == "tol"
    P = sample_surface(Y, F, 100000)
    assert phi(P, body).min() >= C.EPS - C.H_T - 1e-9    # independent check of the certificate on the whole surface
    assert phi(Y, body).min() >= C.EPS - 1e-9
    assert cert["lb_min"] >= C.EPS - C.H_T - 1e-9


def test_stretched_target_converges_with_certificate_at_every_iterate():
    """The target stretches the sleeve along the body by 30%: faces grow while their grids are fixed, the solve still stops by
    tolerance and the Lemma 1 bound holds at every iterate."""
    body = cylinder(h=1.2)
    X, F = sleeve(0.1035)
    log = {}
    Y, cert = C.solve(X, F, X * [1, 1, 1.3], np.ones(len(X)), body, np.full(len(X), C.EPS), y0=X, iters=80, log=log)
    assert cert["stop"] == "tol" and cert["holds"]
    assert min(log["slack_trace"]) > 0 and min(log["lb_trace"]) >= C.EPS - C.H_T - 1e-9
    assert phi(sample_surface(Y, F, 100000), body).min() >= C.EPS - C.H_T - 1e-9


def test_identity_at_the_source_pose():
    body = cylinder()
    X, F = sleeve(0.11)
    rng = np.random.default_rng(2)
    Y, cert = C.solve(X, F, X, rng.uniform(0, 1, len(X)), body, np.full(len(X), C.EPS))
    assert np.array_equal(Y, X)
    assert cert["stop"] == "tol" and cert["iters"] == 0 and cert["phase1_steps"] == 0 and cert["holds"]


def test_buried_probes_are_released_and_counted():
    a = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    V = np.r_[a.vertices, a.vertices + [0.12, 0, 0]]
    Fb = np.r_[a.faces, a.faces + len(a.vertices)].astype(np.int64)
    body = SimpleNamespace(verts=V, faces=Fb)                     # two overlapping parts, as an arm inside the torso
    g = np.linspace(-0.01, 0.01, 5)
    Yg, Zg = np.meshgrid(g, g, indexing="ij")
    X = np.stack([np.full(Yg.size, 0.06), Yg.ravel(), Zg.ravel()], 1)
    F = []
    for i in range(4):
        for k in range(4):
            q = [i * 5 + k, (i + 1) * 5 + k, (i + 1) * 5 + k + 1, i * 5 + k + 1]
            F += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    F = np.asarray(F, np.int64)
    Y, cert = C.solve(X, F, X, np.ones(len(X)), body, np.full(len(X), C.EPS), iters=10)
    assert cert["released_buried"] > 0 and cert["released_faces"] > 0
    assert cert["released"].sum() == cert["released_faces"]


def test_faces_near_body_openings_are_excluded():
    m = trimesh.creation.icosphere(subdivisions=4, radius=0.1)
    keep = m.vertices[m.faces].mean(1)[:, 2] < 0.095                 # an opening at the top
    body = SimpleNamespace(verts=np.asarray(m.vertices), faces=np.asarray(m.faces[keep], np.int64))
    g = np.linspace(-0.04, 0.04, 9)
    Xg, Yg = np.meshgrid(g, g, indexing="ij")
    X = np.stack([Xg.ravel(), Yg.ravel(), np.full(Xg.size, 0.105)], 1)                # a patch over the opening
    F = np.asarray([[i * 9 + k, (i + 1) * 9 + k, (i + 1) * 9 + k + 1] for i in range(8) for k in range(8)]
                   + [[i * 9 + k, (i + 1) * 9 + k + 1, i * 9 + k + 1] for i in range(8) for k in range(8)], np.int64)
    Y, cert = C.solve(X, F, X, np.ones(len(X)), body, np.full(len(X), C.EPS), iters=5)
    assert cert["excluded_eye_faces"] > 0
    assert cert["excluded"].sum() >= cert["excluded_eye_faces"]


def test_presets_off_by_default():
    from repose.pipeline import PRESETS, PRESETS_R27A, Config
    assert Config().phys_cert == "" and PRESETS["ours"].phys_cert == ""
    e = asdict(PRESETS["ours_e1k"])
    for name, cfg in PRESETS_R27A.items():
        diff = {k for k, v in asdict(cfg).items() if e[k] != v}
        assert diff == ({"phys_cert", "phys_cert_iters"} if name == "ours_r27_certf" else {"phys_cert"}), name
    assert PRESETS_R27A["ours_r27_certf"].phys_cert == "polish" and PRESETS_R27A["ours_r27_certf"].phys_cert_iters == 0


def test_post_pass_phase1_and_certificate_only():
    """ours_r27_certf: no barrier iterations; phase I lifts the penetrating start and the certificate is evaluated."""
    body = cylinder()
    X, F = sleeve(0.104)
    S, _ = sleeve(_dented)
    floor = np.full(len(X), C.EPS)
    Y, cert = C.solve(X, F, S, np.ones(len(X)), body, floor, y0=S, iters=0)
    assert cert["stop"] == "post" and cert["iters"] == 0 and cert["phase1_steps"] > 0
    assert cert["holds"] and cert["released_faces"] == 0
    assert phi(sample_surface(Y, F, 100000), body).min() >= C.EPS - C.H_T - 1e-9
    Z, _ = sleeve(0.11)                                      # a clear start is returned unchanged
    Y2, cert2 = C.solve(X, F, Z, np.ones(len(X)), body, floor, y0=Z, iters=0)
    assert np.array_equal(Y2, Z) and cert2["phase1_steps"] == 0 and cert2["holds"]


def test_bending_smooth_through_a_collapsing_triangle():
    import torch
    P0 = np.array([[0.005, 0.004, 0.002], [0, 0, 0], [0.01, 0, 0], [0.004, -0.008, 0.003]])
    v = np.zeros((4, 3))
    v[0] = [0.001, -0.008, -0.004]                           # the wing p0 passes through the hinge edge at t = 0.5
    th0 = torch.as_tensor([0.3], dtype=torch.float64)

    def f(t):
        P = torch.as_tensor((P0 + t * v)[None]).requires_grad_(True)
        if not C.bend_live(P.detach().numpy())[0]:
            return 0.0, 0.0
        e = C.bend_energy(P, th0).sum()
        g, = torch.autograd.grad(e, P)
        return float(e), float((g[0].numpy() * v).sum())
    for t in np.linspace(0, 1, 401):
        e, de = f(t)
        assert abs((f(t + 1e-7)[0] - f(t - 1e-7)[0]) / 2e-7 - de) < 1e-6
        assert abs(f(t + 1e-4)[0] - 2 * e + f(t - 1e-4)[0]) / 1e-8 < 1e4     # wrap(theta - theta0)^2 reaches 2.6e8 here
    assert f(0)[0] > 0 and f(0.5)[0] == 0


def test_solve_with_a_collapsed_triangle_in_the_target():
    body = cylinder()
    X, F = sleeve(0.11)
    S = X.copy()
    a, b, c = F[100]
    S[b] = (S[a] + S[c]) / 2                                 # one triangle flattened onto its edge: its hinges have no bending
    from repose.physics import hinges
    assert not C.bend_live(S[hinges(F)]).all()
    Y, cert = C.solve(X, F, S, np.ones(len(X)), body, np.full(len(X), C.EPS), y0=S, iters=80)
    assert cert["stop"] == "tol" and cert["holds"]


def test_closest_point_on_triangles():
    rng = np.random.default_rng(3)
    T = rng.normal(size=(500, 3, 3))
    P = rng.normal(size=(500, 3)) * 2
    Q = C.closest_on_triangles(P, T[:, 0], T[:, 1], T[:, 2])
    u = rng.dirichlet(np.ones(3), 4000)
    for t, p, q in zip(T, P, Q):
        dense = np.linalg.norm(u @ t - p, axis=1).min()
        assert np.linalg.norm(q - p) <= dense + 1e-12
        assert np.linalg.norm(q - p) >= dense - 0.05 * np.linalg.norm(t[1] - t[0])

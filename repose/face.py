"""Coherent translation of the re-posed facial surface (Y' = Y + w t f), after the cloth solve.

The front facial patch (lips and jaw included) is defined once in source space: a vertex belongs to it when its
nearest body vertex carries head weight and the body surface there faces the source camera. The weight w is the head
weight times a smooth step of the normal's agreement with the camera direction, so it is 1 over the face and falls to 0
over the temples, the scalp and under the chin; two neighbour averages make it continuous across the mesh. f is the
source camera direction carried to the target pose by the head rotation. One scalar t in [0, t_max] moves the whole
patch: the smallest t that, up to ``tol`` of the achievable reduction, minimises the area-weighted squared negative
signed distance of the patch's surface samples to the target body.
"""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .geometry import as_np, signed_distance, uniform_laplacian, vertex_normals

FACE_JOINTS = [15, 22, 23, 24]      # SMPL-X head, jaw, eyes


def smoothstep(x, a, b):
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def face_weight(X, F, body_src, W_body, cam, lo=0.3, hi=0.7, rings=2):
    """Weight in [0, 1] per vertex of X: head weight of the nearest body vertex times smoothstep(n . cam, lo, hi)."""
    Vb, Fb = as_np(body_src.verts), np.asarray(body_src.faces)
    cam = np.asarray(cam, dtype=np.float64)
    cam = cam / np.linalg.norm(cam)
    j = cKDTree(Vb).query(as_np(X))[1]
    head = as_np(W_body)[:, FACE_JOINTS].sum(1)
    w = head[j] * smoothstep(vertex_normals(Vb, Fb)[j] @ cam, lo, hi)
    L, _ = uniform_laplacian(len(X), F)
    A = sp.diags(1.0 / L.diagonal().clip(1)) @ (sp.diags(L.diagonal()) - L)
    for _ in range(rings):
        w = A @ w
    return np.clip(w, 0.0, 1.0)


def shift_penalty(P, w, f, t, body):
    """sum_i w_i min(0, sd(P_i + t w_i f))^2 over the samples P (uniform in area, so the sum is area weighted)."""
    sd = signed_distance(P + t * w[:, None] * f, as_np(body.verts), body.faces)[0]
    return float(np.sum(w * np.minimum(sd, 0.0) ** 2))


def face_shift(Y, F, w, f, body, t_max=0.003, steps=13, n=60000, tol=0.01, w_min=0.02):
    """Return (t, info): the smallest t in [0, t_max] whose penalty is within ``tol`` of the achievable reduction."""
    from .metrics import surface_samples
    Y = as_np(Y)
    F = np.asarray(F)
    f = np.asarray(f, dtype=np.float64)
    f = f / np.linalg.norm(f)
    fid, u, v = surface_samples(Y, F, n)
    tri = Y[F[fid]]
    P = tri[:, 0] + u[:, None] * (tri[:, 1] - tri[:, 0]) + v[:, None] * (tri[:, 2] - tri[:, 0])
    wp = np.stack([1 - u - v, u, v], 1)
    wp = (wp * w[F[fid]]).sum(1)
    keep = wp > w_min
    ts = np.linspace(0.0, t_max, steps)
    if not keep.any():
        return 0.0, {"t": 0.0, "J0": 0.0, "J": 0.0, "probes": 0}
    P, wp = P[keep], wp[keep]
    J = np.array([shift_penalty(P, wp, f, t, body) for t in ts]) / len(keep)
    best = J.min()
    if J[0] <= 1e-10:                       # already clear to within 0.01 mm rms
        return 0.0, {"t": 0.0, "J0": float(J[0]), "J": float(J[0]), "Jmin": float(best), "probes": int(keep.sum())}
    ok = np.flatnonzero(J <= best + tol * (J[0] - best) + 1e-18)
    k = int(ok[0])
    return float(ts[k]), {"t": float(ts[k]), "J0": float(J[0]), "J": float(J[k]), "Jmin": float(best), "probes": int(keep.sum())}


def limit_stretch(X, Y, F, w, T, cam, lo=0.9, hi=1.1, cap=0.002, mu=1e-3, w_min=0.5, front=0.3):
    """Limit the in-image stretch of the visible face after re-posing; return the new Y and the moved vertices.

    T (4x4) maps the target pose into the source head frame (G_s[15] G_t[15]^-1). There both surfaces are projected
    along the camera direction ``cam``. Facial triangles (all corners w > w_min) that face the camera in the source
    (normal . cam > front) each get the 2D map J from projected source edges to projected target edges; its singular
    values are clamped to [lo, hi] and the clamped map gives the desired target edges. The patch's 2D positions are
    refit to those edges by area-weighted least squares with a small pull (mu) to the current positions, the patch
    boundary held fixed. Moves are capped at ``cap`` and lie in the image plane only, so the depth is kept.
    """
    X, Y, F = np.asarray(X, np.float64), np.asarray(Y, np.float64), np.asarray(F)
    cam = np.asarray(cam, dtype=np.float64)
    cam = cam / np.linalg.norm(cam)
    a = np.cross(cam, [0.0, 1.0, 0.0] if abs(cam[1]) < 0.9 else [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    P2 = np.stack([a, np.cross(cam, a)])                       # rows: the image-plane axes
    Yb = Y @ T[:3, :3].T + T[:3, 3]
    xs, yt = X @ P2.T, Yb @ P2.T
    from .geometry import face_normals
    sel = (np.asarray(w)[F] > w_min).all(1) & (face_normals(X, F) @ cam > front)
    tri = F[sel]
    Es = np.stack([xs[tri[:, 1]] - xs[tri[:, 0]], xs[tri[:, 2]] - xs[tri[:, 0]]], 2)
    area = 0.5 * np.abs(np.linalg.det(Es))
    ok = area > 1e-10
    tri, Es, area = tri[ok], Es[ok], area[ok]
    if not len(tri):
        return Y, np.zeros(len(Y), bool)
    Et = np.stack([yt[tri[:, 1]] - yt[tri[:, 0]], yt[tri[:, 2]] - yt[tri[:, 0]]], 2)
    U, s, Vt = np.linalg.svd(Et @ np.linalg.inv(Es))
    J = U @ (np.clip(s, lo, hi)[:, :, None] * Vt)
    E = np.concatenate([tri[:, [0, 1]], tri[:, [0, 2]], tri[:, [1, 2]]])
    src = xs[E[:, 1]] - xs[E[:, 0]]
    want = np.einsum("nab,nb->na", np.tile(J, (3, 1, 1)), src)
    aw = np.tile(area, 3)
    # the patch boundary (edges of a single selected triangle) stays where it is
    key = np.sort(E, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    pin = np.zeros(len(Y), bool)
    pin[E[cnt[inv] == 1].ravel()] = True
    used = np.unique(tri)
    free = used[~pin[used]]
    if not len(free):
        return Y, np.zeros(len(Y), bool)
    idx = np.full(len(Y), -1)
    idx[free] = np.arange(len(free))
    n, m = len(free), len(E)
    i0, i1 = idx[E[:, 0]], idx[E[:, 1]]
    rows = np.concatenate([np.arange(m)[i1 >= 0], np.arange(m)[i0 >= 0]])
    cols = np.concatenate([i1[i1 >= 0], i0[i0 >= 0]])
    vals = np.concatenate([np.ones((i1 >= 0).sum()), -np.ones((i0 >= 0).sum())])
    D = sp.csr_matrix((vals, (rows, cols)), shape=(m, n))
    fixed = np.where((i1 < 0)[:, None], yt[E[:, 1]], 0) - np.where((i0 < 0)[:, None], yt[E[:, 0]], 0)
    Wd = sp.diags(aw)
    reg = mu * aw.mean()
    A = (D.T @ Wd @ D + reg * sp.eye(n)).tocsc()
    rhs = D.T @ (aw[:, None] * (want - fixed)) + reg * yt[free]
    from scipy.sparse.linalg import splu
    p = splu(A).solve(rhs)
    d = p - yt[free]
    nrm = np.linalg.norm(d, axis=1, keepdims=True)
    d = d * np.minimum(1.0, cap / np.maximum(nrm, 1e-12))
    Yb = Yb.copy()
    Yb[free] += d @ P2
    Ti = np.linalg.inv(T)
    out = Y.copy()
    out[free] = Yb[free] @ Ti[:3, :3].T + Ti[:3, 3]
    moved = np.zeros(len(Y), bool)
    moved[free] = True
    return out, moved

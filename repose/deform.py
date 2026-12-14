"""Moving a clothed mesh from the source pose to a target pose."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial.transform import Rotation

from .geometry import (LazySignedDistance, as_np, closest_on_mesh, exterior_faces, face_normals, uniform_laplacian,
                       vertex_normals)


# --------------------------------------------------------------------------- skinning
def lbs(X, W, R):
    """Linear blend skinning with relative joint transforms R (J, 4, 4)."""
    X, W, R = as_np(X), as_np(W), as_np(R)
    T = np.einsum("nj,jab->nab", W, R)
    return np.einsum("nab,nb->na", T[:, :3, :3], X) + T[:, :3, 3]


def _split_similarity(R):
    """Split (J,4,4) similarity transforms into uniform scale, rotation, translation."""
    M = R[:, :3, :3]
    s = np.cbrt(np.linalg.det(M))[:, None, None]
    return s, M / s, R[:, :3, 3]


def _dq_from_rt(rot, t):
    q = Rotation.from_matrix(rot).as_quat()[:, [3, 0, 1, 2]]  # (w, x, y, z)
    tq = np.concatenate([np.zeros((len(t), 1)), t], 1)
    return q, 0.5 * _qmul(tq, q)


def _qmul(a, b):
    w1, x1, y1, z1 = a.T
    w2, x2, y2, z2 = b.T
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], 1)


def dqs_rotations(W, R):
    """Per-vertex rigid transform from dual quaternion blending (Kavan et al. 2007).

    Returns rotation (N,3,3), translation (N,3) and the shared uniform scale.
    """
    W, R = as_np(W), as_np(R)
    s, rot, t = _split_similarity(R)
    scale = float(np.median(s))
    qr, qd = _dq_from_rt(rot, t / scale)
    pivot = qr[W.argmax(1)]                               # antipodality fix
    sign = np.sign(np.einsum("nk,jk->nj", pivot, qr))
    sign[sign == 0] = 1
    br = np.einsum("nj,nj,jk->nk", W, sign, qr)
    bd = np.einsum("nj,nj,jk->nk", W, sign, qd)
    norm = np.linalg.norm(br, axis=1, keepdims=True).clip(1e-12)
    br, bd = br / norm, bd / norm
    rot_v = Rotation.from_quat(br[:, [1, 2, 3, 0]]).as_matrix()
    conj = br * np.array([1, -1, -1, -1])
    trans = 2.0 * _qmul(bd, conj)[:, 1:]
    return rot_v, trans, scale


def dqs(X, W, R):
    rot_v, trans, scale = dqs_rotations(W, R)
    return scale * (np.einsum("nab,nb->na", rot_v, as_np(X)) + trans)


# ------------------------------------------------------------------ anchored transport
def _min_rotation(a, b):
    """Smallest rotation taking unit vectors a to b, batched."""
    v = np.cross(a, b)
    c = (a * b).sum(1)
    vx = np.zeros((len(a), 3, 3))
    vx[:, 0, 1], vx[:, 0, 2], vx[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    vx -= vx.transpose(0, 2, 1)
    k = (1.0 / (1.0 + c).clip(1e-6))[:, None, None]
    out = np.eye(3)[None] + vx + vx @ vx * k
    flip = c < -1.0 + 1e-3                  # nearly opposite: the axis is undefined, no correction is applied
    out[flip] = np.eye(3)
    return out


def body_vertex_rotations(body_src, body_tgt, W_body, R):
    """Rotation of each body vertex: DQS twist, then corrected to match the target normal."""
    rot_v, _, _ = dqs_rotations(W_body, R)
    n_s = vertex_normals(body_src.verts, body_src.faces)
    n_t = vertex_normals(body_tgt.verts, body_tgt.faces)
    n_rot = np.einsum("nab,nb->na", rot_v, n_s)
    return _min_rotation(n_rot, n_t) @ rot_v


def anchored(X, info, body_src, body_tgt, W_body, R):
    """x' = p_t + Q (x - p_s), p the anchor on the body, Q blended body-vertex rotation (times scale)."""
    p_s, p_t, Q = anchor_frame(info, body_src, body_tgt, W_body, R)
    return p_t + np.einsum("nab,nb->na", Q, as_np(X) - p_s)


def anchor_frame(info, body_src, body_tgt, W_body, R):
    """Anchor points on the source and target body and the scaled rotation Q between them."""
    F_b = body_src.faces
    tri = F_b[info["fid"]]
    bary = info["bary"]
    p_s = np.einsum("nk,nka->na", bary, as_np(body_src.verts)[tri])
    p_t = np.einsum("nk,nka->na", bary, as_np(body_tgt.verts)[tri])
    Qv = body_vertex_rotations(body_src, body_tgt, W_body, R)
    q = Rotation.from_matrix(Qv).as_quat()
    qk = q[tri]                                            # (N,3,4)
    ref = qk[:, :1]
    qk = qk * np.sign((qk * ref).sum(-1, keepdims=True) + 1e-12)
    qb = (bary[..., None] * qk).sum(1)
    Q = Rotation.from_quat(qb / np.linalg.norm(qb, axis=1, keepdims=True)).as_matrix()
    _, _, scale = dqs_rotations(W_body[:1], R)
    return p_s, p_t, scale * Q


def anchored_normal(X, info, body_src, body_tgt, W_body, R):
    """Normal-offset transport y = p_t + s h n_t, h = (x - p_s) . n_s, n the unit interpolated body normals."""
    tri = body_src.faces[info["fid"]]
    bary = info["bary"]
    V_s, V_t = as_np(body_src.verts), as_np(body_tgt.verts)
    p_s = np.einsum("nk,nka->na", bary, V_s[tri])
    p_t = np.einsum("nk,nka->na", bary, V_t[tri])
    n_s = np.einsum("nk,nka->na", bary, vertex_normals(V_s, body_src.faces)[tri])
    n_t = np.einsum("nk,nka->na", bary, vertex_normals(V_t, body_tgt.faces)[tri])
    n_s /= np.linalg.norm(n_s, axis=1, keepdims=True).clip(1e-12)
    n_t /= np.linalg.norm(n_t, axis=1, keepdims=True).clip(1e-12)
    h = ((as_np(X) - p_s) * n_s).sum(1)
    _, _, scale = dqs_rotations(W_body[:1], R)
    return p_t + scale * h[:, None] * n_t


def anchor_diagnostics(X, info, body_src, body_tgt, W_body, R):
    """Per-vertex quantities of the anchored rule: face-interior anchors, offset direction, rotation angles.

    Returns a dict of arrays: ``interior`` (all barycentrics above 1e-3), ``tang`` (|o - (o.n)n|, m), ``h`` (o.n, m),
    ``par`` / ``par_face`` (angle between o and the interpolated / the face normal axis, rad), ``psi`` (angle between Q n_s and n_t at the anchor, rad),
    ``corr`` (angle of the normal correction at the three anchor vertices, max, rad), ``qnorm`` (norm of the blended
    quaternion before normalisation) and ``opposite`` (a vertex of the anchor face has R n_s . n_t < -1 + 1e-3).
    """
    X = as_np(X)
    tri = body_src.faces[info["fid"]]
    bary = info["bary"]
    V_s = as_np(body_src.verts)
    p_s, p_t, Q = anchor_frame(info, body_src, body_tgt, W_body, R)
    n_v = vertex_normals(V_s, body_src.faces)
    n_s = np.einsum("nk,nka->na", bary, n_v[tri])
    n_s /= np.linalg.norm(n_s, axis=1, keepdims=True).clip(1e-12)
    n_t = np.einsum("nk,nka->na", bary, vertex_normals(as_np(body_tgt.verts), body_tgt.faces)[tri])
    n_t /= np.linalg.norm(n_t, axis=1, keepdims=True).clip(1e-12)
    o = X - p_s
    h = (o * n_s).sum(1)
    tang = np.linalg.norm(o - h[:, None] * n_s, axis=1)
    cos_par = np.abs(h) / np.linalg.norm(o, axis=1).clip(1e-12)
    n_f = face_normals(V_s, body_src.faces)[info["fid"]]
    cos_face = np.abs((o * n_f).sum(1)) / np.linalg.norm(o, axis=1).clip(1e-12)
    rot_v, _, _ = dqs_rotations(W_body, R)
    nt_v = vertex_normals(as_np(body_tgt.verts), body_tgt.faces)
    c_v = (np.einsum("nab,nb->na", rot_v, n_v) * nt_v).sum(1)
    scale = dqs_rotations(W_body[:1], R)[2]
    Qn = Q / scale
    psi = np.arccos(np.clip((np.einsum("nab,nb->na", Qn, n_s) * n_t).sum(1), -1, 1))
    q = Rotation.from_matrix(body_vertex_rotations(body_src, body_tgt, W_body, R)).as_quat()[tri]
    qk = q * np.sign((q * q[:, :1]).sum(-1, keepdims=True) + 1e-12)
    return dict(interior=bary.min(1) > 1e-3, tang=tang, h=h, par=np.arccos(np.clip(cos_par, -1, 1)), par_face=np.arccos(np.clip(cos_face, -1, 1)), psi=psi,
                corr=np.arccos(np.clip(c_v[tri], -1, 1)).max(1), qnorm=np.linalg.norm((bary[..., None] * qk).sum(1), axis=1),
                opposite=(c_v[tri] < -1.0 + 1e-3).any(1))


def anchor_blend(X, F, dist, sigma=0.03, smooth_iters=10):
    """Weight in [0,1] of the anchored path: 1 on the body, decaying with distance."""
    a = np.exp(-(dist / sigma) ** 2)
    L, _ = uniform_laplacian(len(X), F)
    deg = L.diagonal().clip(1)
    A = sp.diags(1.0 / deg) @ (sp.diags(L.diagonal()) - L)
    for _ in range(smooth_iters):
        a = 0.5 * a + 0.5 * (A @ a)
    return a


# ------------------------------------------------------------------ penetration refinement
class _Smoother:
    """Solves (diag(w) + lam LtL) x = b for a diagonal w that changes between calls.

    The matrix is factorised at some earlier w0. Only a few entries of w differ from w0, so the
    solution follows from the Woodbury identity with the columns of the inverse at those entries
    (computed once and kept). The matrix is factorised again once too many entries have changed or
    the residual of a solve is not small.
    """

    def __init__(self, LtL, lam, max_rank=100, tol=1e-9):
        self.LtL, self.lam, self.max_rank, self.tol = LtL.tocsr(), lam, max_rank, tol
        self.lu = None

    def _factor(self, w):
        self.w0 = w.copy()
        self.pos = {}                                  # entry -> row of Z holding its column of the inverse
        self.Z = np.empty((2 * self.max_rank, len(w)))
        self.lu = spla.splu((sp.diags(w) + self.lam * self.LtL).tocsc(), permc_spec="MMD_AT_PLUS_A",
                            diag_pivot_thresh=0.0, options={"SymmetricMode": True})

    def __call__(self, w, rhs):
        if self.lu is not None:
            K = np.flatnonzero(w != self.w0)
            if len(K) > self.max_rank or len(self.pos) + len(K) > len(self.Z):
                self.lu = None
        if self.lu is None:
            self._factor(w)
            return self.lu.solve(rhs)
        y0 = self.lu.solve(rhs)
        if len(K) == 0:
            return y0
        new = [k for k in K if k not in self.pos]
        if new:
            E = np.zeros((len(w), len(new)))
            E[new, np.arange(len(new))] = 1.0
            rows = np.arange(len(self.pos), len(self.pos) + len(new))
            self.Z[rows] = self.lu.solve(E).T
            self.pos.update(zip(new, rows))
        rows = np.array([self.pos[k] for k in K])
        c = np.linalg.solve(np.diag(1.0 / (w[K] - self.w0[K])) + self.Z[rows][:, K], y0[K])
        coef = np.zeros((len(self.pos), rhs.shape[1]))
        coef[rows] = c
        x = y0 - self.Z[:len(self.pos)].T @ coef
        r = rhs - (w[:, None] * x + self.lam * (self.LtL @ x))
        if np.abs(r).max() > self.tol * max(np.abs(rhs).max(), 1e-300):
            self._factor(w)
            return self.lu.solve(rhs)
        return x


def resolve_penetration(Y, F, body_tgt, margin, lam=1.0, iters=20, eps=0.002, mu=0.1, max_push=0.03, exterior=False, diag=None):
    """Push vertices out of the target body with a smooth displacement field.

    Minimises sum_{i in C} ||y_i - t_i||^2 + mu sum_{i not in C} ||y_i - y0_i||^2
    + lam ||L (Y - Y0)||^2. C collects every vertex that has been deeper than allowed in
    any iteration: current violators get t_i = y_i + r_i n_i (r_i the missing depth along
    the body normal), earlier ones keep their current position, so the smooth field cannot
    pull them back in. A vertex may not end deeper than it was in the source pose
    (``margin``), and vertices that were outside keep at least eps clearance. A vertex that
    moves more than ``max_push`` beyond its initial missing depth is caught where the target
    body intersects itself (an arm inside the torso); it is released to its posed position, as pushing it
    out of one part drives it and its neighbours into the other. With ``exterior`` the depth and the push
    are measured to the outer surface of the body only (``exterior_faces``), so a vertex inside two
    overlapping parts is pushed out of both.

    Convention: phi is the signed distance to the body (positive outside); vertex i must satisfy
    phi(y_i) >= c_i with c_i = min(margin_i, eps), so ``eps`` is a clearance outside the surface. The residual is
    r_i = max(c_i - phi(y_i), 0). The loop stops when no free vertex has r_i > 1e-5 or after ``iters`` solves.
    With ``diag`` (a dict) it is filled with the per-iteration trace, the stop reason and the final state
    (nothing else changes).
    """
    Y0 = as_np(Y).copy()
    Yc = Y0.copy()
    L, _ = uniform_laplacian(len(Y0), F)
    LtL = (L.T @ L).tocsc()
    smooth = _Smoother(LtL, lam)
    floor = np.minimum(margin, eps)
    V_b, F_b = as_np(body_tgt.verts), body_tgt.faces
    vn_b = vertex_normals(V_b, F_b)
    on = exterior_faces(V_b, F_b) if exterior else None
    F_on = F_b if on is None else F_b[on]
    active = np.zeros(len(Y0), bool)
    stuck = np.zeros(len(Y0), bool)
    target = Y0.copy()
    sdist = LazySignedDistance(V_b, F_b, on)
    budget = None
    trace = []
    stop = "cap"
    for _ in range(iters):
        s, fid, _ = sdist(Yc, floor - 1e-5)
        if budget is None:
            budget = (floor - s).clip(0) + max_push
        stuck |= np.linalg.norm(Yc - Y0, axis=1) > budget
        active &= ~stuck
        target[stuck] = Y0[stuck]
        viol = (s < floor - 1e-5) & ~stuck
        if diag is not None:
            r = (floor - s).clip(0)
            trace.append(dict(free=int(viol.sum()), stuck=int(stuck.sum()), r_max=float(r[viol].max()) if viol.any() else 0.0))
        if not viol.any():
            stop = "converged"
            break
        _, _, bary, _ = closest_on_mesh(Yc[viol], V_b, F_on)
        n = np.einsum("nk,nka->na", bary, vn_b[F_b[fid[viol]]])
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
        held = active & ~viol
        target[held] = Yc[held]
        target[viol] = Yc[viol] + (floor[viol] - s[viol])[:, None] * n
        active |= viol
        w = np.where(active, 1.0, mu)
        rhs = w[:, None] * target + lam * (LtL @ Y0)
        Yp = Yc
        Yc = smooth(w, rhs)
        if diag is not None:
            trace[-1]["move_max"] = float(np.linalg.norm(Yc - Yp, axis=1).max())
    if diag is not None:
        diag.update(trace=trace, stop=stop, iters_run=len(trace), stuck=stuck.copy(), active=active.copy(), floor=floor.copy(),
                    eps=eps, max_push=max_push, Y0=Y0)
    return Yc

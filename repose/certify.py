"""Certified-clearance cloth solve: the cloth energy of physics.solve under clearance constraints on surface probes.

    min_Y  E(Y) = sum_e k_s/2 (|y_i - y_j| - l_ij)^2 + sum_h k_b g_h (1 - cos(theta_h - theta_h^0)) + sum_i k_i/2 |y_i - t_i|^2
    s.t.   phi(p) >= c_p  for every probe p

phi is the signed distance to the target body (positive outside, sign by winding number). Every vertex is a probe; a face whose
corners come within cov(T) + BAND of their floor also gets the barycentric grid of resolution m = ceil(cov(T) / H_T), so every
point of the face lies within H_T of a probe. Where phi is 1-Lipschitz (everywhere but a band around the body's eye openings),
feasible probes bound phi on the whole face: phi(x) >= min_p phi(p) - cov(T) / m (the certificate). Phase I lifts infeasible
probes by Levenberg-Marquardt steps in the cloth metric; phase II minimises E plus a clamped log barrier with steps capped so no
probe can cross its floor (conservative advancement on a static obstacle) and Armijo backtracking. Probes that cannot be cleared
(their closest body point is buried in another body part, or phase I fails) are released and counted.

The bending term is k_b/2 (theta - theta^0)^2 to fourth order, but smooth everywhere: 1 - cos has no kink at |theta - theta^0| = pi,
and the gate g_h fades a hinge out while its lower current triangle drops from HMIN to HMIN / 2 over the hinge edge, where theta
itself is singular (its gradient grows as 1 / height). E is then twice continuously differentiable, so Armijo steps cannot shrink
to nothing at a nonzero gradient. The certificate does not depend on E.
"""
import time

import numpy as np
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree

from .geometry import as_np, face_normals, signed_distance, unique_rows
from .physics import G, dihedral, hinges

EPS = 0.002          # clearance on cloth (m), the cloth stage's phys_margin
H_T = 0.004          # covering radius of the probes (m): certificate phi >= EPS - H_T = -2 mm
BAND = 0.005         # faces within cov + BAND of their floor get grid probes (m)
RHO = 0.010          # phi is 1-Lipschitz outside this band around the body's boundary (eye openings) (m)
DHAT = 0.001         # barrier support (m)
KAPPA = 2e4          # barrier stiffness
KAPPA1 = 1e6         # phase I constraint weight (about the stretch stiffness of a vertex: a well conditioned system)
PHASE1 = 12          # phase I steps
ETA = 0.1            # step keeps at least ETA of every probe's slack
SLIDE = 0.005        # a probe may move this far per step even when its slack is smaller (endpoint checked) (m)
ARMIJO = 1e-4
TOL = 1e-4           # stop when no vertex moves more than this in the quasi-Newton step (m)
BURIED = 0.003       # a closest body point this far along the body normal still inside: buried (as the metrics)
HMIN = 0.001         # hinges with a rest triangle lower than this over the hinge edge are left out of the bending term, and a
                     # hinge fades out as its current one drops from HMIN to HMIN / 2 (m)
RES = 0.8            # a new grid covers its face to RES * H_T, so it stays valid while the face stretches by 1 / RES


def covering_radius(T):
    """Largest distance from a point of triangle T (n, 3, 3) to its nearest corner. Acute: the circumradius. Otherwise the
    farthest point lies on the longest edge PQ where it is as far from P (or Q) as from the third corner O: max of
    |O - P|^2 / (2 (O - P).u) and |O - Q|^2 / (2 (Q - O).u), u the unit direction from P to Q (both at most |PQ| / 2)."""
    T = np.asarray(T, dtype=np.float64)
    l2 = np.stack([((T[:, 1] - T[:, 2]) ** 2).sum(1), ((T[:, 2] - T[:, 0]) ** 2).sum(1), ((T[:, 0] - T[:, 1]) ** 2).sum(1)], 1)
    k = l2.argmax(1)                                   # corner opposite the longest edge
    r = np.arange(len(T))
    O, P, Q = T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]
    lmax = np.sqrt(l2[r, k])
    u = (Q - P) / np.maximum(lmax, 1e-300)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        s0 = np.nan_to_num(((O - P) ** 2).sum(1) / (2 * ((O - P) * u).sum(1)))
        s1 = np.nan_to_num(((O - Q) ** 2).sum(1) / (2 * ((Q - O) * u).sum(1)))
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    acute = l2[r, k] < l2.sum(1) - l2[r, k]
    R = np.sqrt(l2).prod(1) / np.maximum(4 * area, 1e-300)
    return np.where(acute, R, np.clip(np.maximum(s0, s1), 0, lmax / 2))


_GRID = {}


def grid(m):
    """Barycentric grid points of resolution m without the three corners, (k, 3)."""
    if m not in _GRID:
        g = [(i, j, m - i - j) for i in range(m + 1) for j in range(m + 1 - i)]
        _GRID[m] = np.array([b for b in g if max(b) < m], dtype=np.float64).reshape(-1, 3) / m
    return _GRID[m]


def closest_on_triangles(P, A, B, C):
    """Closest point of triangle (A, B, C) to P, row-wise (Ericson, Real-Time Collision Detection 5.1.5)."""
    ab, ac, ap = B - A, C - A, P - A
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = P - B
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = P - C
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) > 1e-300, va + vb + vc, 1e-300)
    out = A + (vb / den)[:, None] * ab + (vc / den)[:, None] * ac                       # interior
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = np.nan_to_num(d1 / (d1 - d3))
        t_ac = np.nan_to_num(d2 / (d2 - d6))
        t_bc = np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    out[m] = A[m] + t_ab[m, None] * ab[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    out[m] = A[m] + t_ac[m, None] * ac[m]
    m = (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    out[m] = B[m] + t_bc[m, None] * (C[m] - B[m])
    m = (d6 >= 0) & (d5 <= d6)
    out[m] = C[m]
    m = (d3 >= 0) & (d4 <= d3)
    out[m] = B[m]
    m = (d1 <= 0) & (d2 <= 0)
    out[m] = A[m]
    return out


class Body:
    """Signed distance to the target body, its gradient, the buried test and the boundary (eye openings) of the skin."""

    def __init__(self, body):
        self.V, self.F = as_np(body.verts), np.ascontiguousarray(body.faces, dtype=np.int64)
        self.fn = face_normals(self.V, self.F)
        E = np.sort(np.concatenate([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), 1)
        E, cnt = unique_rows(E, return_counts=True)
        E = E[cnt == 1]
        pts = [self.V[a] + np.linspace(0, 1, max(int(np.linalg.norm(self.V[a] - self.V[b]) / 1e-3), 1) + 1)[:, None]
               * (self.V[b] - self.V[a]) for a, b in E]
        self.rim = cKDTree(np.concatenate(pts)) if pts else None

    def __call__(self, P):
        """phi, unit gradient n (the direction from the closest body point, or the body face normal on the surface)."""
        if len(P) == 0:
            return np.zeros(0), np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 3))
        s, fid, C = signed_distance(P, self.V, self.F)
        n = np.sign(s)[:, None] * (P - C)
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-9
        n[ok] /= ln[ok, None]
        n[~ok] = self.fn[fid[~ok]]
        return s, n, fid, C

    def pairs(self, P, reach):
        """All (point, body face) pairs with distance below reach[k]: point index, distance, unit direction from the face."""
        if not hasattr(self, "ctree"):
            ctr = self.V[self.F].mean(1)
            self.ctree = cKDTree(ctr)
            self.crad = float(np.linalg.norm(self.V[self.F] - ctr[:, None], axis=2).max())
        if len(P) == 0:
            return np.zeros(0, np.int64), np.zeros(0), np.zeros((0, 3))
        lists = self.ctree.query_ball_point(P, reach + self.crad)
        k = np.repeat(np.arange(len(P)), [len(x) for x in lists])
        f = np.concatenate([np.asarray(x, np.int64) for x in lists]) if len(k) else np.zeros(0, np.int64)
        T = self.V[self.F[f]]
        Q = closest_on_triangles(P[k], T[:, 0], T[:, 1], T[:, 2])
        v = P[k] - Q
        dist = np.linalg.norm(v, axis=1)
        keep = dist < reach[k]
        v, dist = v[keep], dist[keep]
        return k[keep], dist, v / np.maximum(dist, 1e-12)[:, None]

    def buried(self, fid, C):
        return signed_distance(C + BURIED * self.fn[fid], self.V, self.F)[0] < 0

    def rim_dist(self, P):
        return self.rim.query(P)[0] if self.rim is not None else np.full(len(P), np.inf)


class Probes:
    """Probe set at positions y: vertex probes (ids) and grid probes (face, barycentrics), as one sparse map J from vertices."""

    def __init__(self, y, F, nv, vid, gface, gbary, c):
        self.vid, self.gface, self.gbary, self.c = vid, gface, gbary, c
        rows = np.r_[np.arange(len(vid)), np.repeat(np.arange(len(gface)) + len(vid), 3)]
        cols = np.r_[vid, F[gface].ravel()]
        self.J = sp.csr_matrix((np.r_[np.ones(len(vid)), gbary.ravel()], (rows, cols)), shape=(len(vid) + len(gface), nv))
        self.JT = self.J.T.tocsr()
        self.P = self.J @ y


def _heights(P):
    """Heights of the two wing triangles over the hinge edge, P of shape (H, 4, 3) (numpy in, numpy out; torch in, torch out)."""
    if not torch.is_tensor(P):
        return tuple(h.numpy() for h in _heights(torch.as_tensor(P)))
    e = P[:, 2] - P[:, 1]
    el = e.norm(dim=-1).clamp_min(1e-12)
    return (torch.cross(e, P[:, 0] - P[:, 1], dim=-1).norm(dim=-1) / el,
            torch.cross(e, P[:, 3] - P[:, 1], dim=-1).norm(dim=-1) / el)


def bend_live(P):
    """Hinges whose gate is not zero: both current wing triangles higher than HMIN / 2."""
    h1, h2 = _heights(P)
    return (h1 > HMIN / 2) & (h2 > HMIN / 2)


def bend_energy(P, th0):
    """Per-hinge bending energy g (1 - cos(theta - theta^0)) without k_b, P (H, 4, 3) torch. g = s(2 h_1 / HMIN - 1) s(2 h_2 / HMIN - 1)
    with the quintic smoothstep s (s, s', s'' vanish at 0, s = 1 from 1 on); evaluate only on bend_live hinges, elsewhere it is 0."""
    def s(u):
        u = u.clamp(0, 1)
        return u ** 3 * (10 - 15 * u + 6 * u ** 2)
    h1, h2 = _heights(P)
    return s(2 * h1 / HMIN - 1) * s(2 * h2 / HMIN - 1) * (1 - torch.cos(dihedral(P) - th0))


def _energy_setup(X, F):
    X, F = as_np(X), np.asarray(F, dtype=np.int64)
    E = unique_rows(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1))
    l0 = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)
    H = hinges(F)
    th0 = dihedral(torch.as_tensor(X[H])).numpy() if len(H) else np.zeros(0)
    P = X[H]
    e = np.linalg.norm(P[:, 2] - P[:, 1], axis=1).clip(1e-12)
    h = np.minimum(np.linalg.norm(np.cross(P[:, 2] - P[:, 1], P[:, 0] - P[:, 1]), axis=1),
                   np.linalg.norm(np.cross(P[:, 2] - P[:, 1], P[:, 3] - P[:, 1]), axis=1)) / e
    good = np.isfinite(th0) & (h >= HMIN)
    return E, l0, H[good], th0[good], int((~good).sum())


def solve(X, F, S, alpha, body, floor, R=None, y0=None, iters=60, k_s=2e4, k_b=2.0, k_near=3e3, sag=0.02, gravity=True,
          gated=True, log=None):
    """Certified solve. X rest mesh, S skinned/refined target-pose positions (attachment), alpha anchoring weights, ``floor`` the
    per-vertex clearance c_i (as physics.solve), R per-vertex skinning rotations for the gravity delta, y0 the start (default S).
    Returns (Y, cert): cert holds the stop reason, iteration counts, released and excluded sets and the per-face lower bound
    LB_f of phi over the face (m), evaluated on the final probes at the final positions.
    """
    t0 = time.perf_counter()
    F = np.asarray(F, dtype=np.int64)
    S = as_np(S)
    nv = len(S)
    y = S.copy() if y0 is None else as_np(y0).copy()
    c_v = np.clip(as_np(floor), -1.0, EPS)
    c_f = c_v[F].min(1)
    k_far = G / sag
    a = np.asarray(alpha, dtype=np.float64) * np.ones(nv)
    k_att = k_far + (k_near - k_far) * a if gated else np.full(nv, k_near)
    tgt = S.copy()
    if gravity:
        down = np.array([0.0, -1.0, 0.0])
        Rd = down if R is None else np.einsum("nab,b->na", as_np(R), down)
        tgt = S + (G / k_att)[:, None] * (down - Rd)
    E, l0, H, th0, n_hinge_off = _energy_setup(X, F)
    Hn = torch.as_tensor(H)
    th0_t = torch.as_tensor(th0)
    ar = np.arange(len(E))
    inc = sp.csr_matrix((np.r_[np.ones(len(E)), -np.ones(len(E))], (np.r_[E[:, 0], E[:, 1]], np.r_[ar, ar])), shape=(nv, len(E)))
    A = (k_s * (inc @ inc.T) + sp.diags(k_att)).tocsr()
    A_diag = A.diagonal()

    def energy(y, grad=False):
        d = y[E[:, 0]] - y[E[:, 1]]
        ln = np.linalg.norm(d, axis=1)
        e = 0.5 * k_s * ((ln - l0) ** 2).sum() + 0.5 * (k_att * ((y - tgt) ** 2).sum(1)).sum()
        g = None
        if grad:
            f = (k_s * (ln - l0) / np.maximum(ln, 1e-12))[:, None] * d
            g = inc @ f + k_att[:, None] * (y - tgt)
        if k_b > 0 and len(H):
            live = bend_live(y[H])
            P = torch.as_tensor(y[H[live]]).requires_grad_(grad)
            eb = k_b * bend_energy(P, th0_t[live]).sum()
            e += float(eb)
            if grad and live.any():
                gp, = torch.autograd.grad(eb, P)
                np.add.at(g, H[live].ravel(), gp.numpy().reshape(-1, 3))
        return (e, g) if grad else e

    tb = Body(body)
    tri = y[F]
    lmax = np.sqrt(np.max([((tri[:, k] - tri[:, (k + 1) % 3]) ** 2).sum(1) for k in range(3)], 0))
    eye_f = (tb.rim_dist(y)[F].min(1) < RHO + lmax + BAND)                 # faces that may come near the eye openings
    eye_v = np.zeros(nv, bool)
    eye_v[F[eye_f].ravel()] = True
    eye_f = eye_v[F].any(1)                                                # and every face touching their vertices
    src_f = c_f < EPS - 1e-12                                              # kept source depth (head)
    rel_v = np.zeros(nv, bool)
    rel_f = np.zeros(len(F), bool)
    vlist = np.flatnonzero(~eye_v)
    m_keep = np.zeros(len(F), int)                 # grid resolution per face, 0 until the face first enters the band

    def build(y, refine=None):
        """Probe set at y; returns (probes, phi, n, fid, C). Faces entering the band get a grid; a face keeps its grid
        afterwards and is re-gridded only where ``refine`` is set (a bool mask over faces)."""
        phi_v, n_v, fid_v, C_v = tb(y[vlist])
        full = np.full(nv, np.inf)
        full[vlist] = phi_v
        cov = covering_radius(y[F])
        on = ~(eye_f | src_f | rel_f) & ((full[F] - c_f[:, None]).min(1) < cov + BAND)
        need = np.ceil(cov / (RES * H_T)).astype(int)
        mf = m_keep.copy()
        new = on & (mf == 0)
        mf[new] = need[new]
        if refine is not None:
            r = refine & ~(eye_f | src_f | rel_f)
            mf[r] = np.maximum(mf[r], need[r])
        mf[eye_f | src_f | rel_f] = 0
        fids = np.flatnonzero(mf > 1)
        m = mf[fids]
        gf, gb = [], []
        for k in np.unique(m[m > 1]):
            g = grid(int(k))
            f = fids[m == k]
            gf.append(np.repeat(f, len(g)))
            gb.append(np.tile(g, (len(f), 1)))
        gface = np.concatenate(gf) if gf else np.zeros(0, np.int64)
        gbary = np.concatenate(gb) if gb else np.zeros((0, 3))
        keep_v = ~rel_v[vlist]
        pr = Probes(y, F, nv, vlist[keep_v], gface, gbary, np.r_[c_v[vlist[keep_v]], c_f[gface]])
        pr.m = mf
        pr.mres = np.maximum(mf, 1)
        pr.cov = cov
        phi_g, n_g, fid_g, C_g = tb(pr.P[len(pr.vid):])
        return (pr, np.r_[phi_v[keep_v], phi_g], np.concatenate([n_v[keep_v], n_g]), np.r_[fid_v[keep_v], fid_g],
                np.concatenate([C_v[keep_v], C_g]))

    def release(pr, bad):
        """Release the probes ``bad`` (vertex probes: the vertex and its faces; grid probes: their face)."""
        nvp = len(pr.vid)
        bv = pr.vid[bad[:nvp]]
        rel_v[bv] = True
        rel_f[np.isin(F, bv).any(1)] = True
        rel_f[pr.gface[bad[nvp:]]] = True

    def pcg(matvec, b, Binv, n_it, rtol):
        """Conjugate gradients with the 3x3 block-Jacobi preconditioner Binv (nv, 3, 3); returns x and the relative residual."""
        x = np.zeros_like(b)
        r = b.copy()
        z = np.einsum("vab,vb->va", Binv, r)
        p = z.copy()
        rz = (r * z).sum()
        bn = max(np.linalg.norm(b), 1e-300)
        for _ in range(n_it):
            if np.linalg.norm(r) <= rtol * bn:
                break
            Ap = matvec(p)
            st = rz / max((p * Ap).sum(), 1e-300)
            x += st * p
            r -= st * Ap
            z = np.einsum("vab,vb->va", Binv, r)
            rz_new = (r * z).sum()
            p = z + (rz_new / max(rz, 1e-300)) * p
            rz = rz_new
        return x, float(np.linalg.norm(r) / bn)

    def bend_hess(y):
        """Hessian of the bending term per live hinge as a 12 x 12 block (central differences of its gradient), projected to its
        nonnegative eigenvalues (projected Newton; the gate keeps them bounded). Returns the sparse (3 nv, 3 nv) matrix, the
        3 x 3 diagonal blocks per hinge corner and the live hinges' vertex ids."""
        live = bend_live(y[H])
        Hl, t0l = H[live], th0_t[live]

        def grad(P):
            P = torch.as_tensor(P).requires_grad_(True)
            gt, = torch.autograd.grad(bend_energy(P, t0l).sum(), P)
            return gt.reshape(len(P), 12).numpy()
        P0 = y[Hl]
        hs = 1e-7
        D = np.empty((len(Hl), 12, 12))
        for k in range(12):
            e = np.zeros(12)
            e[k] = hs
            D[:, k] = (grad(P0 + e.reshape(4, 3)) - grad(P0 - e.reshape(4, 3))) / (2 * hs)
        lam, U = np.linalg.eigh(0.5 * (D + D.transpose(0, 2, 1)))
        Hh = k_b * np.einsum("hij,hj,hkj->hik", U, np.clip(lam, 0, None), U)
        idx = (3 * Hl[:, :, None] + np.arange(3)).reshape(-1, 12)
        Kb = sp.csr_matrix((Hh.ravel(), (np.repeat(idx, 12, axis=1).ravel(), np.tile(idx, (1, 12)).ravel())), shape=(3 * nv, 3 * nv))
        diag = Hh.reshape(-1, 4, 3, 4, 3)[:, np.arange(4), :, np.arange(4), :].transpose(1, 0, 2, 3)
        return Kb, diag, Hl

    def energy_hess(y):
        """Projected Newton Hessian of E at y as a sparse (3 nv, 3 nv) matrix and its 3 x 3 diagonal blocks: per edge
        k_s (u u^T + max(0, 1 - l / |d|) (I - u u^T)) (the exact Hessian without its negative part on compressed edges),
        the attachment k_i I and the bending blocks of bend_hess."""
        d = y[E[:, 0]] - y[E[:, 1]]
        ln = np.maximum(np.linalg.norm(d, axis=1), 1e-12)
        u = d / ln[:, None]
        c = np.maximum(0.0, 1 - l0 / ln)
        Me = k_s * (u[:, :, None] * u[:, None, :] * (1 - c)[:, None, None] + c[:, None, None] * np.eye(3))
        ii, jj = 3 * E[:, 0, None] + np.arange(3), 3 * E[:, 1, None] + np.arange(3)
        rows, cols, vals = [], [], []
        for a, b, sg in ((ii, ii, 1), (jj, jj, 1), (ii, jj, -1), (jj, ii, -1)):
            rows.append(np.repeat(a, 3, axis=1).ravel())
            cols.append(np.tile(b, (1, 3)).ravel())
            vals.append(sg * Me.ravel())
        M = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * nv, 3 * nv))
        M = M + sp.diags(np.repeat(k_att, 3))
        Bd = np.zeros((nv, 3, 3))
        np.add.at(Bd, E[:, 0], Me)
        np.add.at(Bd, E[:, 1], Me)
        Bd[:, [0, 1, 2], [0, 1, 2]] += k_att[:, None]
        if k_b > 0 and len(H):
            Kb, diag, Hl = bend_hess(y)
            M = M + Kb
            np.add.at(Bd, Hl.ravel(), diag.reshape(-1, 3, 3))
        return M.tocsr(), Bd

    def gn_ops(J, n, w, base=None):
        """matvec and 3x3 block-Jacobi inverse of M + sum_r w_r J_r^T n_r n_r^T J_r (rows r of J), M = A (x) I3 (the cloth
        metric) or base = energy_hess(y)."""
        JT = J.T.tocsr()

        def mv(x):
            q = ((J @ x) * n).sum(1) * w
            out = A @ x if base is None else (base[0] @ x.ravel()).reshape(-1, 3)
            return out + JT @ (q[:, None] * n)
        Jo = J.tocoo()
        Bk = np.zeros((nv, 3, 3))
        if base is None:
            Bk[:, [0, 1, 2], [0, 1, 2]] = A_diag[:, None]
        else:
            Bk += base[1]
        on = w[Jo.row] > 0
        np.add.at(Bk, Jo.col[on], (w[Jo.row[on]] * Jo.data[on] ** 2)[:, None, None]
                  * n[Jo.row[on], :, None] * n[Jo.row[on], None, :])
        return mv, np.linalg.inv(Bk)

    def face_lb(pr, phi, cov):
        """Lemma 1 lower bound of phi over every face from the probes pr (values phi) with covering radii cov."""
        nvp = len(pr.vid)
        full = np.full(nv, -np.inf)
        full[pr.vid] = phi[:nvp]
        lb = full[F].min(1)
        np.minimum.at(lb, pr.gface, phi[nvp:])
        return lb - cov / pr.mres

    def stale(y):
        """Probed faces whose grid no longer covers them to H_T at y."""
        return (m_keep > 0) & (covering_radius(y[F]) > H_T * np.maximum(m_keep, 1))

    # phase I
    n_rel_buried = n_rel_phase1 = 0
    p1 = 0
    trace1, trace2 = [], []
    for p1 in range(PHASE1 + 1):
        pr, phi, n, fid, C = build(y, stale(y))
        m_keep[:] = pr.m
        d = phi - pr.c
        neg = d <= 0
        if neg.any():
            bur = np.zeros(len(d), bool)
            bur[neg] = tb.buried(fid[neg], C[neg])
            if bur.any():
                n_rel_buried += int(bur.sum())
                release(pr, bur)
                continue
        work = d < DHAT / 4
        if not work.any():
            break
        if p1 == PHASE1:
            n_rel_phase1 = int(neg.sum())
            release(pr, neg)
            break
        w = np.where(work, KAPPA1, 0.0)
        v = np.where(work, DHAT / 2 - d, 0.0)
        mv, dinv = gn_ops(pr.J, n, w)
        step, res = pcg(mv, pr.JT @ ((w * v)[:, None] * n), dinv, 300, 1e-6)
        y = y + step
        trace1.append(dict(work=int(work.sum()), neg=int(neg.sum()), cg=res))
    pr, phi, n, fid, C = build(y)
    m_keep[:] = pr.m

    def barrier(d):
        x = np.clip(d, 1e-300, DHAT)
        return np.where(d < DHAT, -(x - DHAT) ** 2 * np.log(x / DHAT), 0.0)

    def db1(d):
        x = np.clip(d, 1e-300, DHAT)
        return np.where(d < DHAT, -2 * (x - DHAT) * np.log(x / DHAT) - (x - DHAT) ** 2 / x, 0.0)

    def db2(d):
        x = np.clip(d, 1e-300, DHAT)
        return np.where(d < DHAT, -2 * np.log(x / DHAT) - 4 * (x - DHAT) / x + (x - DHAT) ** 2 / x ** 2, 0.0)

    def terms(pr, Y, phi, n):
        """Barrier rows at positions Y: per (probe, body face) pair within c_p + DHAT for probes with c_p > 0 (smooth, as IPC's
        point-triangle barriers; their minimum distance is phi), and phi itself for probes with c_p <= 0 (kept source depth).
        Returns (probe index, slack, unit normal) per row."""
        d = phi - pr.c
        near = np.flatnonzero(d < DHAT)
        pos = near[pr.c[near] > 0]
        neg = near[pr.c[near] <= 0]
        k, dist, nv_ = tb.pairs((pr.J @ Y)[pos], pr.c[pos] + DHAT)
        rows = np.r_[pos[k], neg]
        return rows, np.r_[dist - pr.c[pos][k], d[neg]], np.concatenate([nv_, n[neg]])

    def merit_bar(rw):
        return KAPPA * barrier(rw[1]).sum()

    d = phi - pr.c
    if (d <= 0).any():                          # cannot happen after the release above; kept as a guard
        release(pr, d <= 0)
        pr, phi, n, fid, C = build(y)
        d = phi - pr.c
    e_cur, g_e = energy(y, True)
    rw = terms(pr, y, phi, n)
    Phi = e_cur + merit_bar(rw)
    stop, it, step_max, n_back, n_new_bar, min_slack = "budget" if iters > 0 else "post", 0, np.inf, 0, 0, [float(d.min()) if len(d) else np.inf]
    n_rel_phase2 = n_refined = n_refine_blocked = 0
    claim_f = lambda: ~(eye_f | src_f | rel_f)
    lb_iter = [float(face_lb(pr, phi, pr.cov)[claim_f()].min()) if claim_f().any() else 0.0]
    dy = None
    for it in range(iters):
        Jr = pr.J[rw[0]]
        g = g_e + Jr.T @ ((KAPPA * db1(rw[1]))[:, None] * rw[2])
        mv, dinv = gn_ops(Jr, rw[2], KAPPA * db2(rw[1]), energy_hess(y))
        dy, res = pcg(mv, -g, dinv, 200, 1e-6)
        step_max = float(np.linalg.norm(dy, axis=1).max())
        if step_max < TOL:
            stop = "tol"
            break
        dp = np.linalg.norm(pr.J @ dy, axis=1)
        mov = dp > 0
        # Lemma 2: within (1 - ETA) d_p the whole path is feasible; up to SLIDE the endpoint is checked below
        al = min(1.0, float((np.maximum((1 - ETA) * d[mov], SLIDE) / dp[mov]).min())) if mov.any() else 1.0
        # a face outside the band is clear by s_f = min corner slack - cov >= BAND at every point (Lemma 0); if no corner moves more
        # than (1 - ETA) s_f it stays clear, so the grid it gets when it enters the band starts feasible
        outf = (pr.m == 0) & claim_f()
        full = np.full(nv, np.inf)
        full[pr.vid] = phi[:len(pr.vid)]
        vcap = np.full(nv, np.inf)
        np.minimum.at(vcap, F[outf].ravel(), np.repeat((full[F[outf]] - c_f[outf, None]).min(1) - pr.cov[outf], 3))
        vm = np.linalg.norm(dy, axis=1)
        lim = np.isfinite(vcap) & (vm > 0)
        if lim.any():
            al = min(al, float(((1 - ETA) * vcap[lim] / vm[lim]).min()))
        al0 = al
        slope = float((g * dy).sum())
        accepted = False
        rej = [0, 0, 0]                                # trials rejected: probe infeasible, Armijo, new or refined probe infeasible
        for _ in range(40):
            yn = y + al * dy
            phis, ns, _, _ = tb(pr.J @ yn)            # merit on the current probes: a smooth function of yn
            ds = phis - pr.c
            if (ds <= 0).any():
                rej[0] += 1
                al *= 0.5
                n_back += 1
                continue
            en, gn = energy(yn, True)
            Phis = en + merit_bar(terms(pr, yn, phis, ns))
            if Phis > Phi + ARMIJO * al * slope:
                rej[1] += 1
                al *= 0.5
                n_back += 1
                continue
            # Lemma 1 on the current grids at the new point; a face whose bound fails gets a finer grid there
            weak = claim_f() & (face_lb(pr, phis, covering_radius(yn[F])) < c_f - H_T)
            prn, phin, nn, fidn, Cn = build(yn, weak)  # probes at the new point (new and finer grids): all must be feasible
            dn = phin - prn.c
            if (dn <= 0).any():
                neg = dn <= 0
                bur = np.zeros(len(dn), bool)
                bur[neg] = tb.buried(fidn[neg], Cn[neg])
                if bur.any():                   # a probe that entered with its closest body point buried: released
                    n_rel_phase2 += int(bur.sum())
                    release(prn, bur)
                    prn, phin, nn, fidn, Cn = build(yn)
                    dn = phin - prn.c
                if (dn <= 0).any():
                    n_refine_blocked += int(weak.any())
                    rej[2] += 1
                    al *= 0.5
                    n_back += 1
                    continue
            n_refined += int((weak & (pr.m > 0)).sum())
            rwn = terms(prn, yn, phin, nn)
            Phin = en + merit_bar(rwn)
            accepted = True
            break
        if not accepted:
            stop = "stalled"
            break
        newf = (prn.m > 1) & (prn.m != pr.m)    # faces whose grid is new at this step
        n_new_bar += int((dn[len(prn.vid):][newf[prn.gface]] < DHAT).sum())
        m_keep[:] = prn.m
        y, pr, phi, n, fid, C, d, e_cur, g_e, Phi, rw = yn, prn, phin, nn, fidn, Cn, dn, en, gn, Phin, rwn
        min_slack.append(float(d.min()) if len(d) else np.inf)
        lb_iter.append(float(face_lb(pr, phi, pr.cov)[claim_f()].min()) if claim_f().any() else 0.0)
        trace2.append(dict(alpha=al, alpha0=al0, step=step_max, cg=res, Phi=float(Phi), active=int((d < DHAT).sum()), rows=int(len(rw[0])), rej=rej))
    else:
        it = iters

    # certificate on the final probes at the final positions
    lb = face_lb(pr, phi, pr.cov)
    excl = eye_f | src_f
    claim = ~(excl | rel_f)
    cert = dict(stop=stop, iters=int(it), phase1_steps=int(p1), step_max=step_max, backtracks=int(n_back),
                new_probes_in_barrier=int(n_new_bar), refined_faces=n_refined, refine_blocked=n_refine_blocked,
                lb_min_iterates=float(min(lb_iter)), hinges_off=n_hinge_off, n_probes=int(len(d)), n_grid_faces=int((pr.m > 1).sum()),
                released_buried=n_rel_buried, released_phase1=n_rel_phase1, released_phase2=n_rel_phase2,
                released_faces=int(rel_f.sum()), excluded_eye_faces=int(eye_f.sum()), excluded_src_faces=int(src_f.sum()),
                min_slack=float(min(min_slack)), lb_min=float(lb[claim].min()) if claim.any() else 0.0,
                holds=bool((lb[claim] >= EPS - H_T - 1e-9).all()), energy=float(e_cur), sec=time.perf_counter() - t0,
                lb=lb.astype(np.float32), released=rel_f.copy(), excluded=excl)
    if log is not None:
        log.update(slack_trace=min_slack, lb_trace=lb_iter, phase1=trace1, phase2=trace2, last_dir=dy if it > 0 else None)
    return y, cert

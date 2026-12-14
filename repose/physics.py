"""Quasi-static cloth solve on the re-posed surface (projective dynamics, bending and collision projections).

The re-posed mesh y (initialised from the skinned and refined result s) minimises

    E(y) = sum_e  k_s/2 (|y_i - y_j| - l_ij)^2                      stretch, l from the source mesh
         + sum_h  k_b/2 (theta_h(y) - theta_h^0)^2                  bending, dihedral angle vs source
         + sum_i  k_i/2 |y_i - t_i|^2                               attachment to the skinned position
    s.t.  n_i . (y_i - c_i) >= eps_i                                 outside the target body

with k_i = k_far + (k_near - k_far) a_i, where a_i in [0, 1] is the anchoring weight of the
skinning stage (1 on the body, falling off with distance) and k_far = g / sag. Cloth that hugs the
body stays at its skinned position; loose cloth is held only by k_far, so it relaxes towards the
source edge lengths and dihedral angles. Gravity folds into the attachment target,
k_i/2 |y - s|^2 - m g y = k_i/2 |y - t_i|^2 + const with t_i = s_i + (g / k_i) ghat. The source
reconstruction already hangs in equilibrium under gravity, and s_i carries that sag along with the
local skinning rotation R_i, so only the change is applied: t_i = s_i + (g / k_i) (ghat - R_i ghat);
at the source pose the term vanishes. The stretch and attachment terms are minimised by local-global
iterations (edge-length projections, then one sparse linear solve), collisions are inequality
constraints on planes (c_i, n_i) taken from the closest point of the body, re-linearised every
``inner`` iterations and enforced as a final projection of every round.
"""
import numpy as np
import scipy.sparse as sp
import torch

from .geometry import LazySignedDistance, as_np, exterior_faces, face_normals, unique_rows

G = 9.81


def hinges(F):
    """Interior edges shared by two faces: (H, 4) vertex ids (p0, p1, p2, p3); edge p1p2, wings p0, p3."""
    F = np.asarray(F, dtype=np.int64)
    fid = np.repeat(np.arange(len(F)), 3)
    a, b, o = F[:, [0, 1, 2]].ravel(), F[:, [1, 2, 0]].ravel(), F[:, [2, 0, 1]].ravel()
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    order = np.lexsort((hi, lo))
    lo, hi, o, fid = lo[order], hi[order], o[order], fid[order]
    same = (lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1])
    first = np.where(same)[0]
    keep = np.ones(len(first), bool)
    if len(first) > 1:                     # edges shared by more than two faces are skipped
        keep[1:] &= ~(first[1:] == first[:-1] + 1)
        keep[:-1] &= ~(first[1:] == first[:-1] + 1)
    first = first[keep]
    return np.stack([o[first], lo[first], hi[first], o[first + 1]], 1)


def dihedral(P):
    """Signed dihedral angle of the two triangles (p1, p2, p0) and (p2, p1, p3), P of shape (H, 4, 3)."""
    p0, p1, p2, p3 = P.unbind(1)
    e = p2 - p1
    n1 = torch.cross(e, p0 - p1, dim=-1)
    n2 = torch.cross(p1 - p2, p3 - p2, dim=-1)
    e_hat = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.atan2((torch.cross(n1, n2, dim=-1) * e_hat).sum(-1), (n1 * n2).sum(-1))


def wrap(a):
    return a - 2 * np.pi * torch.round(a / (2 * np.pi))


class Cloth:
    """Rest quantities of a mesh, kept on the solver device."""

    def __init__(self, X, F, device=None):
        self.dev = torch.device(device or "cpu")
        F = np.asarray(F, dtype=np.int64)
        E = unique_rows(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1))
        self.E = torch.as_tensor(E, device=self.dev)
        Xt = torch.as_tensor(as_np(X), dtype=torch.float32, device=self.dev)
        self.l0 = (Xt[self.E[:, 0]] - Xt[self.E[:, 1]]).norm(dim=1)
        self.H = torch.as_tensor(hinges(F), device=self.dev)
        self.th0 = dihedral(Xt[self.H])
        self.n = len(Xt)
        m = len(E)
        h = self.H.cpu().numpy().ravel()
        self.Hsum = _ordered_csr(h, np.zeros(len(h)), np.arange(len(h)), np.ones(len(h)), (self.n, len(h)))
        self.Hcnt = torch.from_numpy(np.bincount(h, minlength=self.n).astype(np.float32))
        e = np.arange(m)
        self.B = _ordered_csr(np.r_[E[:, 0], E[:, 1]], np.r_[np.zeros(m), np.ones(m)], np.r_[e, e],
                              np.r_[np.ones(m), -np.ones(m)], (self.n, m))


def _ordered_csr(row, part, col, w, shape):
    """CSR matrix whose rows list their entries by ``part``, then column, not by column alone. A product with
    it adds the terms in that order, so the float32 sums are the same as the sequential ``index_add_`` passes
    (one per part) it stands for."""
    o = np.lexsort((col, part, row))
    indptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=shape[0]))])
    return sp.csr_matrix((np.asarray(w, np.float32)[o], np.asarray(col)[o].astype(np.int32), indptr), shape=shape)


def _mm(M, x):
    """Sparse (scipy, float32) times dense torch matrix on the CPU."""
    return torch.from_numpy(M @ x.contiguous().numpy())


def _scatter(n, idx, delta, dev):
    out = torch.zeros(n, 3, device=dev)
    cnt = torch.zeros(n, device=dev)
    out.index_add_(0, idx.reshape(-1), delta.reshape(-1, 3))
    cnt.index_add_(0, idx.reshape(-1), torch.ones(idx.numel(), device=dev))
    return out / cnt.clamp_min(1).unsqueeze(1)


def solve(cloth, S, alpha, body, floor, R=None, y0=None, iters=30, inner=5, k_s=2e4, k_b=2.0,
          k_near=1e5, sag=0.02, collide=True, gated=True, gravity=True, reach=0.05, cg=30, mid=False, polish=5,
          k_t=0.0, y_t=None, k_c=0.0, mid_floor=None, exterior=False, slip=0.0, log=None):
    """Minimise the cloth energy by projective dynamics (local-global) with a collision projection.

    S are the skinned positions, alpha the anchoring weights in [0, 1], R (N, 3, 3) the local
    skinning rotation of each vertex (identity if omitted). ``floor`` is the smallest allowed signed
    distance to ``body`` per vertex. ``y0`` warm-starts the iteration (default: S). With ``k_t`` > 0
    the energy gains (1 / 2) sum_i k_t,i ||y_i - y_t,i||^2, an inertia term toward the predicted
    positions ``y_t`` (``k_t`` a scalar or one value per vertex).

    Each of the ``iters`` rounds (i) projects every edge onto its rest length (local step),
    (ii) solves the linear system  (k_s L + K) y = k_s sum_e (e_i - e_j) l_e d_e + K t  for all
    vertices at once by Jacobi-preconditioned conjugate gradients (global step; L the graph
    Laplacian, K = diag(k_i), d_e the unit edge direction), (iii) applies one bending projection
    pass, (iv) projects the vertices (and, with ``mid``, the edge midpoints) outside the body. Returns numpy float64 positions.
    An edge midpoint must stay ``min(floor_i, floor_j, mid_floor)`` outside the body.

    With ``k_c`` > 0 the contacts also enter the global step as plane constraints
    k_c / 2 (n . (A y) - n . c - floor)^2 (A y a vertex or an edge midpoint), so the lift a contact
    needs is spread over the cloth by the stretch term instead of being done by a local push. A
    contact is active where the previous global solution lies below its floor and released where it
    lies above it. The ``polish`` rounds are then full rounds with fresh planes; the projection stays
    the last step of every round, so the constraints remain hard. With ``exterior`` the planes come from
    the outer surface of the body only (``exterior_faces``), where the body intersects itself.

    With ``slip`` > 0 (m) the attachment of a vertex near the body holds only along the body normal: its
    target follows the vertex's tangential offset from S, up to ``slip`` (a Coulomb-like clamp), scaled by
    alpha. Beyond that the attachment pulls back, so a hem or sleeve slides over a bent joint instead of
    stretching, but cannot drift off.

    With ``log`` (a dict) the per-round relative residual of the global step, the largest vertex move of the
    round and, for the final positions, the edge strain and dihedral deviation from the rest state are recorded.
    The positions returned are not affected.
    """
    dev, n = cloth.dev, cloth.n
    s = torch.as_tensor(as_np(S), dtype=torch.float32, device=dev)
    y = s.clone() if y0 is None else torch.as_tensor(as_np(y0), dtype=torch.float32, device=dev)
    k_far = G / sag
    if gated:
        a = torch.as_tensor(alpha, dtype=torch.float32, device=dev)
        k_att = k_far + (k_near - k_far) * a
    else:
        k_att = torch.full((n,), k_near, device=dev)
    target = s
    if gravity:
        down = torch.tensor([0.0, -1.0, 0.0], device=dev)
        Rt = torch.eye(3, device=dev).expand(n, 3, 3) if R is None else torch.as_tensor(
            as_np(R), dtype=torch.float32, device=dev)
        target = s + (G / k_att).unsqueeze(1) * (down - Rt @ down)
    i, j = cloth.E[:, 0].contiguous(), cloth.E[:, 1].contiguous()
    deg = torch.from_numpy(np.bincount(cloth.E.cpu().numpy().ravel(), minlength=n).astype(np.float32))
    kt = torch.as_tensor(np.asarray(k_t, dtype=np.float32), device=dev).expand(n)
    k_diag = k_att + kt
    rhs = k_att.unsqueeze(1) * target
    if bool((kt > 0).any()):
        rhs = rhs + kt.unsqueeze(1) * torch.as_tensor(as_np(y_t), dtype=torch.float32, device=dev)
    diag = k_s * deg + k_diag
    a_slip = torch.as_tensor(np.asarray(alpha, dtype=np.float32), device=dev).expand(n).unsqueeze(1)

    def slipped(y, plane):
        """Right-hand side with the attachment targets moved by the clamped tangential slip."""
        idx, _, nrm = plane
        vi = idx < n
        v, nv = idx[vi], nrm[vi]
        d = y[v] - s[v]
        dt = d - (d * nv).sum(1, keepdim=True) * nv
        dt = dt * (slip / dt.norm(dim=1, keepdim=True).clamp_min(slip))
        shift = torch.zeros_like(y)
        shift[v] = a_slip[v] * dt
        return rhs + k_att.unsqueeze(1) * shift

    contact = collide and k_c > 0

    def points(v):
        return torch.cat([v, 0.5 * (v[i] + v[j])]) if mid else v

    E_np = cloth.E.cpu().numpy()

    def selector(rows):
        """Sparse map from the vertex positions to the constraint points ``rows`` (vertices, or edge midpoints
        with ``mid``), and the sums onto the vertices (an edge midpoint gives the share h to each endpoint) with
        h = 0.5 and h = 0.25."""
        r = rows.cpu().numpy()
        vi = r < n
        e = r[~vi] - n
        pv, pe = np.flatnonzero(vi), np.flatnonzero(~vi)
        half = np.full(2 * len(e), 0.5)
        S = _ordered_csr(np.r_[pv, pe, pe], np.r_[np.zeros(len(pv)), np.zeros(2 * len(e))],
                         np.r_[r[vi], E_np[e, 0], E_np[e, 1]], np.r_[np.ones(len(pv)), half], (len(r), n))

        def onto(h):
            return _ordered_csr(np.r_[r[vi], E_np[e, 0], E_np[e, 1]], np.r_[np.zeros(len(pv)), np.ones(len(e)), np.full(len(e), 2)],
                                np.r_[pv, pe, pe], np.r_[np.ones(len(pv)), np.full(2 * len(e), h)], (n, len(r)))
        return S, onto(0.5), onto(0.25)

    def matvec(v, cur=None):
        d = v[i] - v[j]
        out = k_s * _mm(cloth.B, d) + k_diag.unsqueeze(1) * v
        if cur is not None:
            rows, nr, _, S, ST, _ = cur
            out = out + k_c * _mm(ST, (_mm(S, v) * nr).sum(1, keepdim=True) * nr)
        return out

    al_b = 1.0 / k_b if k_b > 0 else 0.0
    fl = torch.as_tensor(as_np(floor).clip(-1.0, 1.0), dtype=torch.float32, device=dev)
    fm = torch.cat([fl, torch.minimum(fl[i], fl[j])]) if mid else fl
    if mid and mid_floor is not None:
        fm[n:] = fm[n:].clamp_max(mid_floor)
    act = torch.zeros(len(fm), dtype=torch.bool, device=dev) if contact else None

    def contacts(plane):
        idx, c, nrm = plane
        on = act[idx]
        rows = idx[on]
        return (rows, nrm[on], (c[on] * nrm[on]).sum(1) + fm[rows]) + selector(rows)
    V_b, F_b = as_np(body.verts), body.faces
    fn_b = face_normals(V_b, F_b)
    on = exterior_faces(V_b, F_b) if exterior else None
    sdist = LazySignedDistance(V_b, F_b, on)

    def planes(y):
        yc = y.detach().cpu().numpy().astype(np.float64)
        Ec = cloth.E.cpu().numpy()
        P = np.concatenate([yc, 0.5 * (yc[Ec[:, 0]] + yc[Ec[:, 1]])]) if mid else yc
        sd, fid, C = sdist(P, reach)
        near = np.where(sd < reach)[0]
        nrm = np.sign(sd[near])[:, None] * (P[near] - C[near])          # gradient of the signed distance
        ok = np.linalg.norm(nrm, axis=1) > 1e-5
        nrm[ok] /= np.linalg.norm(nrm[ok], axis=1, keepdims=True)
        nrm[~ok] = fn_b[fid[near][~ok]]
        return (torch.as_tensor(near, device=dev), torch.as_tensor(C[near], dtype=torch.float32, device=dev),
                torch.as_tensor(nrm, dtype=torch.float32, device=dev))

    def project(y, plane):
        idx, c, nrm = plane
        Pm = points(y)
        dd = ((Pm[idx] - c) * nrm).sum(1) - fm[idx]
        push = (-dd.clamp_max(0)).unsqueeze(1) * nrm
        if not mid:
            return y.index_add(0, idx, push)
        # a midpoint is moved by shifting both endpoints; a vertex in several violated constraints
        # (its own and those of its edges) moves by their average, not their sum
        vi = idx < n
        e = idx[~vi] - n
        tgt = torch.cat([idx[vi], i[e], j[e]])
        dl = torch.cat([push[vi], push[~vi], push[~vi]])
        hit = dl.abs().sum(1) > 0
        return y + _scatter(n, tgt[hit], dl[hit], dev)

    plane = None
    for it in range(iters + (polish if contact else 0)):
        if collide and (it % inner == 0 or it >= iters):
            plane = planes(y)
        cur = contacts(plane) if contact else None
        y_prev = y
        d = y[i] - y[j]
        p = cloth.l0.unsqueeze(1) * d / d.norm(dim=1, keepdim=True).clamp_min(1e-9)
        b = (slipped(y, plane) if slip > 0 and plane is not None else rhs) + k_s * _mm(cloth.B, p)
        dg = diag.unsqueeze(1)
        if cur is not None:
            rows, nr, off, S, ST, S2T = cur
            b = b + k_c * _mm(ST, off.unsqueeze(1) * nr)
            dg = dg + k_c * _mm(S2T, nr ** 2)
        r = b - matvec(y, cur)
        z = r / dg
        q = z.clone()
        rz = (r * z).sum()
        for _ in range(cg):
            Aq = matvec(q, cur)
            step = rz / (q * Aq).sum().clamp_min(1e-30)
            y = y + step * q
            r = r - step * Aq
            z = r / dg
            rz_new = (r * z).sum()
            q = z + (rz_new / rz.clamp_min(1e-30)) * q
            rz = rz_new
        if contact:                                   # active set of the next round: below the floor after this solve
            idx, c, nrm = plane
            act.zero_()
            act[idx] = ((points(y)[idx] - c) * nrm).sum(1) - fm[idx] < 0
        if k_b > 0 and len(cloth.H):
            P = y[cloth.H].detach().requires_grad_(True)
            Cb = wrap(dihedral(P) - cloth.th0)
            gr, = torch.autograd.grad(Cb.sum(), P)
            good = torch.isfinite(gr).all(2).all(1) & torch.isfinite(Cb.detach())     # degenerate triangles
            gr = torch.where(good[:, None, None], gr, torch.zeros_like(gr))
            dl = -torch.where(good, Cb.detach(), torch.zeros_like(Cb)) / ((gr ** 2).sum((1, 2)) + al_b)
            y = y + _mm(cloth.Hsum, (dl[:, None, None] * gr).reshape(-1, 3)) / cloth.Hcnt.clamp_min(1).unsqueeze(1)
        if collide:
            y = project(y, plane)
        if log is not None:
            log.setdefault("rounds", []).append(dict(
                cg_rel=float(r.norm() / b.norm().clamp_min(1e-30)), move_max=float((y - y_prev).norm(dim=1).max())))
    for _ in range(polish if collide and not contact else 0):         # planes of the final positions
        y = project(y, planes(y))
    if contact:
        y = project(y, planes(y))
    if log is not None:
        ok = cloth.l0 > 1e-4                               # rest edges shorter than 0.1 mm have no meaningful strain
        strain = ((y[i] - y[j]).norm(dim=1)[ok] / cloth.l0[ok] - 1.0).abs()
        dh = wrap(dihedral(y[cloth.H]) - cloth.th0).abs() if len(cloth.H) else torch.zeros(1)
        log.update(iters=iters, n_edges=int(len(ok)), n_short_edges=int((~ok).sum()), strain_mean=float(strain.mean()), strain_max=float(strain.max()),
                    strain_p95=float(np.quantile(strain.cpu().numpy(), 0.95)),
                    dihedral_p95=float(np.quantile(dh.cpu().numpy(), 0.95)), dihedral_max=float(dh.max()),
                    k_far=float(k_far), k_near=float(k_near), k_att_min=float(k_att.min()), k_att_max=float(k_att.max()),
                    n_unanchored=int((a_slip.squeeze(1) < 1e-3).sum()))
    out = y.detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.empty_cache()                      # keep the footprint small when many workers share a GPU
    return out

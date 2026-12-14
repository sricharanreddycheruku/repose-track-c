"""Repair of triangle interiors that dip into the target body after the cloth solve.

The vertices of a re-posed triangle can all lie outside the body while its interior does not (a flat
face cutting a chord through a limb). Probes are placed on every face near the body (centroid, edge
midpoints and three points between centroid and corners); a probe at barycentric weights B of a face
with corner positions Y has signed distance s_p to the body, closest point c_p and outward normal n_p.
Around the faces with a probe below ``eps`` a patch is grown by ``rings`` rings, its outer ring is
pinned and its protected vertices stay fixed. The displacement u of the free vertices minimises

    sum_i a_i |u_i|^2 / l0^2  +  lam sum_f A_f sum_{(i,j) in f} [ n_f . (u_i - u_j) / |Y_i - Y_j| ]^2

(a_i vertex area, A_f face area, n_f the face normal before the repair); with ``stretch`` > 0 the
term gains stretch * A_f sum [ d_ij . (u_i - u_j) / |Y_i - Y_j| ]^2, d_ij the unit edge direction (first-order edge extension) subject to
n_p . (B u) >= eps - n_p . (p - c_p) for every probe of the patch that is, or after the update would be,
below its floor. The second term is the first-order tilt of a face, so a whole face may translate
while its normal is kept. The constraints enter as a stiff quadratic penalty on the active set;
planes are refreshed and the patch regrown up to ``rounds`` times.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .geometry import as_np, face_normals, signed_distance

BARY = np.array([[1 / 3, 1 / 3, 1 / 3], [.5, .5, 0], [0, .5, .5], [.5, 0, .5],
                 [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]])


def _probes(Y, F, body, fidx, fn_b, reach):
    """Probe positions, their face, barycentric rows, signed distance, closest point and outward normal."""
    f = np.repeat(fidx, len(BARY))
    b = np.tile(BARY, (len(fidx), 1))
    P = np.einsum("pk,pkc->pc", b, Y[F[f]])
    sd, fid, C = signed_distance(P, as_np(body.verts), body.faces)
    nrm = np.sign(sd)[:, None] * (P - C)
    ok = np.linalg.norm(nrm, axis=1) > 1e-5
    nrm[ok] /= np.linalg.norm(nrm[ok], axis=1, keepdims=True)
    nrm[~ok] = fn_b[fid[~ok]]
    nd = ((P - C) * nrm).sum(1)
    keep = nd < reach
    return f[keep], b[keep], nd[keep], nrm[keep]


def _dilate(A, mask, rings):
    """Ring distance (0 on the mask, 1.. outward, rings+1 beyond) of every vertex."""
    dist = np.full(len(mask), rings + 1)
    dist[mask] = 0
    cur = mask.copy()
    for r in range(1, rings + 1):
        nxt = (A @ cur.astype(np.float64) > 0) & (dist > r)
        dist[nxt] = r
        cur = cur | nxt
    return dist


def repair(Y, F, body, eps=0.002, protect=None, rings=2, rounds=3, lam=30.0, reach=0.01, stiff=1e2,
           l0=0.02, max_move=0.03, cloth=None, tol=2e-4, stretch=300.0):
    """Return (Y', stats). Faces whose probes dip below ``eps`` are lifted by a local, tilt-preserving solve.

    ``protect`` marks vertices that never move; ``cloth`` marks faces that count (default: all).
    stats: probes violated before / after, vertices moved, rounds used.
    """
    Y = as_np(Y).copy()
    F = np.asarray(F, dtype=np.int64)
    n = len(Y)
    protect = np.zeros(n, bool) if protect is None else np.asarray(protect, bool)
    cloth = np.ones(len(F), bool) if cloth is None else np.asarray(cloth, bool)
    Vb = as_np(body.verts)
    fn_b = face_normals(Vb, body.faces)
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    sd_v = signed_distance(Y, Vb, body.faces)[0]
    near_f = np.flatnonzero((sd_v[F].min(1) < 0.05) & cloth)
    stats = {"before": 0, "after": 0, "moved": 0, "rounds": 0}
    if len(near_f) == 0:
        return Y, stats
    moved = np.zeros(n, bool)
    for rnd in range(rounds + 1):
        f, b, nd, nrm = _probes(Y, F, body, near_f, fn_b, reach)
        viol = nd < eps - tol
        if rnd == 0:
            stats["before"] = int(viol.sum())
        stats["after"] = int(viol.sum())
        if rnd == rounds or not viol.any():
            break
        seed = np.zeros(n, bool)
        seed[F[f[viol]].ravel()] = True
        seed &= ~protect
        dist = _dilate(A, seed, rings)
        free = (dist < rings) & ~protect
        idx = -np.ones(n, np.int64)
        idx[free] = np.arange(free.sum())
        nf = int(free.sum())
        # tilt term over the faces touching a free vertex
        pf = np.flatnonzero(free[F].any(1))
        Fp = F[pf]
        nf_ = face_normals(Y, Fp)
        area = 0.5 * np.linalg.norm(np.cross(Y[Fp[:, 1]] - Y[Fp[:, 0]], Y[Fp[:, 2]] - Y[Fp[:, 0]]), axis=1)
        rows, cols, vals = [], [], []
        r = 0
        for a, c in ((0, 1), (1, 2), (2, 0)):
            ia, ic = Fp[:, a], Fp[:, c]
            le = np.linalg.norm(Y[ia] - Y[ic], axis=1).clip(1e-6)
            w = np.sqrt(lam * area) / le
            ed = (Y[ia] - Y[ic]) / le[:, None]
            ws = np.sqrt(stretch * area) / le
            rid = np.arange(len(Fp)) + r
            for k in range(3):
                for v, sgn in ((ia, 1.0), (ic, -1.0)):
                    m = free[v]
                    rows.append(rid[m]); cols.append(3 * idx[v[m]] + k); vals.append((sgn * w * nf_[:, k])[m])
                    rows.append(rid[m] + len(Fp)); cols.append(3 * idx[v[m]] + k); vals.append((sgn * ws * ed[:, k])[m])
            r += 2 * len(Fp)
        T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, 3 * nf))
        # displacement term
        area_v = np.zeros(n)
        np.add.at(area_v, F.ravel(), np.repeat(face_areas(Y, F) / 3, 3))
        d = np.repeat(area_v[free] / l0 ** 2, 3)
        # probes of the patch: all probes of faces with a free vertex, nearby the body
        sel = free[F[f]].any(1)
        pf_, pb, pnd, pn = f[sel], b[sel], nd[sel], nrm[sel]
        rows, cols, vals = [], [], []
        for k in range(3):
            for c in range(3):
                v = F[pf_, c]
                m = free[v]
                ar = np.flatnonzero(m)
                rows.append(ar); cols.append(3 * idx[v[m]] + k); vals.append((pb[:, c] * pn[:, k])[m])
        G = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(pf_), 3 * nf))
        h = eps + tol / 2 - pnd
        act = pnd < eps - tol
        u = np.zeros(3 * nf)
        for _ in range(8):
            Ga = G[act]
            Aug = sp.vstack([T, sp.diags(np.sqrt(d)), np.sqrt(stiff) * Ga]).tocsr()
            rhs = np.concatenate([np.zeros(T.shape[0] + 3 * nf), np.sqrt(stiff) * h[act]])
            u = spla.lsmr(Aug, rhs, atol=1e-12, btol=1e-12, conlim=1e12, maxiter=5000)[0]
            new = G @ u < h - 1e-5
            if (new == act).all():
                break
            act = new
        u = u.reshape(-1, 3)
        mag = np.linalg.norm(u, axis=1)
        u *= np.minimum(1.0, max_move / np.maximum(mag, 1e-12))[:, None]
        Y[free] += u
        moved[free] |= mag > 1e-6
        stats["rounds"] = rnd + 1
        near_f = np.union1d(near_f, np.flatnonzero((free[F].any(1) | (sd_v[F].min(1) < 0.05)) & cloth))
    stats["moved"] = int(moved.sum())
    return Y, stats


def face_areas(V, F):
    return 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)

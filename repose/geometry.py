"""Mesh queries shared by skinning, deformation and evaluation."""
import hashlib

import igl
import numpy as np
import robust_laplacian
import scipy.sparse as sp


def unique_rows(E, return_inverse=False, return_counts=False):
    """``np.unique(E, axis=0, ...)`` for non-negative integer rows of two columns (edges), without the row sort."""
    E = np.asarray(E, dtype=np.int64)
    m = int(E.max()) + 1 if len(E) else 1
    out = np.unique(E[:, 0] * m + E[:, 1], return_inverse=return_inverse, return_counts=return_counts)
    if not (return_inverse or return_counts):
        return np.stack([out // m, out % m], 1)
    return (np.stack([out[0] // m, out[0] % m], 1),) + tuple(out[1:])


def as_np(x, dtype=np.float64):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.ascontiguousarray(np.asarray(x, dtype=dtype))


_TREES = {}


def _tree(V, F):
    """AABB tree of a mesh, kept for later queries on the same mesh (found by content)."""
    key = hashlib.blake2b(V.tobytes() + F.tobytes(), digest_size=16).digest()
    if key not in _TREES:
        if len(_TREES) >= 16:
            _TREES.pop(next(iter(_TREES)))
        tree = igl.AABB_f64_3()
        tree.init(V, np.ascontiguousarray(F, dtype=np.int32))
        _TREES[key] = tree
    return _TREES[key]


def closest_on_mesh(points, V, F):
    """Closest surface point of each query: (dist, face id, barycentrics, closest point)."""
    P, V = as_np(points), as_np(V)
    F = np.ascontiguousarray(F, dtype=np.int64)
    P = P.reshape(-1, 3)
    n = len(P)
    if n == 1:      # libigl misreads single 1x3 rows (both C- and F-contiguous) and can crash
        P = np.repeat(P, 2, 0)
    d2, fid, C = _tree(V, F).squared_distance(V, np.ascontiguousarray(F, dtype=np.int32), P, True, True)
    d2, fid, C = np.reshape(d2, -1), np.reshape(fid, -1).astype(np.int64), np.reshape(C, (-1, 3))
    tri = V[F[fid]]
    bary = igl.barycentric_coordinates_tri(
        np.ascontiguousarray(C), np.ascontiguousarray(tri[:, 0]),
        np.ascontiguousarray(tri[:, 1]), np.ascontiguousarray(tri[:, 2]))
    bary = np.clip(bary, 0.0, 1.0)
    bary /= bary.sum(1, keepdims=True).clip(1e-12)
    return np.sqrt(np.maximum(d2[:n], 0)), fid[:n], bary[:n], C[:n]


def face_normals(V, F):
    V = as_np(V)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)


def vertex_normals(V, F):
    V = as_np(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # area weighted
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.linalg.norm(vn, axis=1, keepdims=True).clip(1e-12)


def smooth_normals(V, F, iters=10, step=0.5):
    """Vertex normals of a Laplacian-smoothed copy: robust to folds and scan noise."""
    V = as_np(V)
    L, _ = uniform_laplacian(len(V), F)
    deg = L.diagonal().clip(1)
    A = sp.diags(1.0 / deg) @ (sp.diags(L.diagonal()) - L)
    Vs = V.copy()
    for _ in range(iters):
        Vs = (1 - step) * Vs + step * (A @ Vs)
    return vertex_normals(Vs, F)


def face_frames(V, F):
    """Orthonormal frame (t, b, n) per triangle, as rows of a (F, 3, 3) array."""
    V = as_np(V)
    e1 = V[F[:, 1]] - V[F[:, 0]]
    n = face_normals(V, F)
    t = e1 / np.linalg.norm(e1, axis=1, keepdims=True).clip(1e-12)
    b = np.cross(n, t)
    return np.stack([t, b, n], 1)


def signed_distance(points, V, F, on=None):
    """Signed distance to a closed mesh (negative inside), sign by fast winding number.

    With ``on`` (indices into F) the distance and closest point are taken to those faces only, the sign
    still from the whole mesh; the returned face ids index F.
    """
    P, V = as_np(points), as_np(V)
    F = np.ascontiguousarray(F, dtype=np.int64)
    if on is None:
        d, fid, bary, C = closest_on_mesh(P, V, F)
    else:
        d, fid, bary, C = closest_on_mesh(P, V, F[on])
        fid = np.asarray(on)[fid]
    w = igl.fast_winding_number_for_meshes(V, F, P)
    s = np.where(w > 0.5, -1.0, 1.0)
    return s * d, fid, C


class LazySignedDistance:
    """Signed distance (as ``signed_distance``) of points that move a little between queries of a mesh.

    The winding number is evaluated for every point, the closest-point search only for points inside the mesh
    and for outside points that may have come closer than ``thresh`` since their last search (the unsigned
    distance is 1-Lipschitz). The other points keep their old distance, which is at least ``thresh``: the
    values below ``thresh``, with their face ids and closest points, are those ``signed_distance`` returns.
    """

    def __init__(self, V, F, on=None):
        self.V, self.F, self.on = as_np(V), np.ascontiguousarray(F, dtype=np.int64), on
        self.P = None

    def __call__(self, points, thresh):
        P = as_np(points)
        inside = igl.fast_winding_number_for_meshes(self.V, self.F, P) > 0.5
        if self.P is None:
            todo = np.arange(len(P))
            self.P, self.d = P.copy(), np.zeros(len(P))
            self.fid, self.C = np.zeros(len(P), np.int64), np.zeros((len(P), 3))
        else:
            todo = np.flatnonzero(inside | (self.d - np.linalg.norm(P - self.P, axis=1) < thresh + 1e-7))
        F = self.F if self.on is None else self.F[self.on]
        d, fid, _, C = closest_on_mesh(P[todo], self.V, F)
        self.d[todo], self.C[todo] = d, C
        self.fid[todo] = fid if self.on is None else np.asarray(self.on)[fid]
        self.P[todo] = P[todo]
        return np.where(inside, -1.0, 1.0) * self.d, self.fid, self.C


def exterior_faces(V, F, probe=1e-3):
    """Faces on the boundary of the volume a closed, possibly self-intersecting mesh encloses.

    A face is kept if the point ``probe`` in front of its centroid lies outside the mesh; where two parts
    of the body overlap (an arm inside the torso), the faces buried in the other part are left out.
    """
    V = as_np(V)
    F = np.ascontiguousarray(F, dtype=np.int64)
    c = V[F].mean(1) + probe * face_normals(V, F)
    return np.flatnonzero(igl.fast_winding_number_for_meshes(V, F, c) < 0.5)


def laplacian(V, F):
    """Intrinsic-Delaunay cotangent Laplacian L (positive semi-definite) and lumped mass M.

    Intrinsic Delaunay weights are non-negative, so harmonic interpolation obeys a
    discrete maximum principle. Works on non-manifold meshes and point-like soups.
    """
    L, M = robust_laplacian.mesh_laplacian(as_np(V), np.ascontiguousarray(F, dtype=np.int64))
    return sp.csr_matrix(L), sp.csr_matrix(M)


def uniform_laplacian(n_verts, F):
    """Graph Laplacian with unit edge weights (used for the deformation regulariser)."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    E = unique_rows(np.sort(E, 1))
    A = sp.coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(n_verts, n_verts))
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    return sp.csr_matrix(sp.diags(deg) - A), E


def humphrey_smooth(V, F, iters=10, alpha=0.1, beta=0.5):
    """Laplacian smoothing with Humphrey's classes correction (Vollmer et al. 1999), as in trimesh."""
    L, _ = uniform_laplacian(len(V), F)
    deg = L.diagonal()
    A = sp.diags(1.0 / deg.clip(1)) @ (sp.diags(deg) - L) + sp.diags((deg == 0).astype(np.float64))
    V0 = as_np(V)
    Y = V0.copy()
    for _ in range(iters):
        q = Y
        Y = A @ q
        b = Y - (alpha * V0 + (1 - alpha) * q)
        Y = Y - (beta * b + (1 - beta) * (A @ b))
    return Y


def subdivide(V, F, max_len, max_iter=10):
    """Split every edge longer than ``max_len`` at its midpoint, without T-junctions.

    Returns the new vertices and faces and, for each added vertex in order, the two
    vertices whose midpoint it is (so per-vertex attributes can be carried over).
    """
    V, F = as_np(V), np.asarray(F, dtype=np.int64)
    n0 = len(V)
    parents = []
    for _ in range(max_iter):
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        Eu, inv = unique_rows(E, return_inverse=True)
        inv = inv.reshape(3, -1).T                         # per face: ids of edges 01, 12, 20
        long = np.linalg.norm(V[Eu[:, 0]] - V[Eu[:, 1]], axis=1) > max_len
        if not long.any():
            break
        mid = np.full(len(Eu), -1)
        mid[long] = len(V) + np.arange(long.sum())
        parents.append(Eu[long])
        V = np.concatenate([V, 0.5 * (V[Eu[long, 0]] + V[Eu[long, 1]])])
        m = mid[inv]
        k = (m >= 0).sum(1)
        out = [F[k == 0]]

        def rot(f, mm, r):
            return [np.take_along_axis(f, ((r + i) % 3)[:, None], 1)[:, 0] for i in range(3)], \
                   [np.take_along_axis(mm, ((r + i) % 3)[:, None], 1)[:, 0] for i in range(3)]
        # one split edge, rotated to a->b
        (a, b, c), (p, _, _) = rot(F[k == 1], m[k == 1], np.argmax(m[k == 1] >= 0, 1))
        out += [np.stack([a, p, c], 1), np.stack([p, b, c], 1)]
        # two split edges a->b, b->c; c->a is whole
        (a, b, c), (p, q, _) = rot(F[k == 2], m[k == 2], (np.argmin(m[k == 2] >= 0, 1) + 1) % 3)
        out += [np.stack([a, p, c], 1), np.stack([p, q, c], 1), np.stack([p, b, q], 1)]
        # all three split
        (a, b, c), (p, q, s) = rot(F[k == 3], m[k == 3], np.zeros((k == 3).sum(), np.int64))
        out += [np.stack([a, p, s], 1), np.stack([p, b, q], 1), np.stack([s, q, c], 1), np.stack([p, q, s], 1)]
        F = np.concatenate(out)
    parents = np.concatenate(parents) if parents else np.zeros((0, 2), np.int64)
    assert len(parents) == len(V) - n0
    return V, F, parents


def view_visible(V, F, pix=0.005, tol=0.01):
    """Per vertex: seen by an orthographic camera looking along +z or by one looking along -z.

    The surface is sampled at half the pixel size and splatted into one depth buffer per side
    (smallest and largest z per pixel); a vertex is seen when it lies within ``tol`` of that depth.
    """
    V, F = as_np(V), np.asarray(F, dtype=np.int64)
    T = V[F]
    e = np.linalg.norm(T - np.roll(T, 1, axis=1), axis=2).max(1)
    k = np.ceil(e / (0.5 * pix)).astype(np.int64).clip(1, 64)
    pts = [V]
    for kk in np.unique(k):
        a, b = np.meshgrid(np.arange(kk + 1), np.arange(kk + 1), indexing="ij")
        s = a + b <= kk
        bc = np.stack([a[s], b[s], kk - a[s] - b[s]], 1) / kk
        pts.append(np.einsum("mk,fkd->fmd", bc, T[k == kk]).reshape(-1, 3))
    P = np.concatenate(pts)
    ij = np.floor(P[:, :2] / pix).astype(np.int64)
    ij -= ij.min(0)
    _, cell = np.unique(ij[:, 0] * (ij[:, 1].max() + 1) + ij[:, 1], return_inverse=True)
    cell = cell.reshape(-1)
    lo = np.full(cell.max() + 1, np.inf)
    hi = np.full(cell.max() + 1, -np.inf)
    np.minimum.at(lo, cell, P[:, 2])
    np.maximum.at(hi, cell, P[:, 2])
    c, z = cell[:len(V)], V[:, 2]
    return (z <= lo[c] + tol) | (z >= hi[c] - tol)


def mesh_volume(V, F):
    V = as_np(V)
    return float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6.0)

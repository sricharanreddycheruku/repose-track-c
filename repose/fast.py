"""GPU versions of the per-frame stages of ``repose`` (Config.fast): the penetration refinement and the cloth solve.

The algorithms are those of ``deform.resolve_penetration`` and ``physics.solve``, step for step. What changes is where
they run: the body queries (closest point, signed distance) are brute-force CUDA kernels (cupy) instead of libigl's
AABB tree and fast winding number, and the cloth iterations run as torch tensor operations on the GPU. Without CUDA
(or cupy) the queries fall back to libigl and everything runs on the CPU, so the module works everywhere.
"""
import numpy as np
import scipy.sparse as sp
import torch

from .deform import _Smoother
from .geometry import LazySignedDistance, as_np, exterior_faces, face_normals, uniform_laplacian, unique_rows, vertex_normals
from .physics import G, _ordered_csr, dihedral, hinges, wrap

try:
    import cupy as cp
except Exception:       # no cupy: CPU queries
    cp = None

_SRC = r"""
typedef float real;
#define BS 128
__device__ real dot3(real ax, real ay, real az, real bx, real by, real bz) { return ax * bx + ay * by + az * bz; }

// closest point of triangle t to p (Ericson); returns the squared distance, the point in q
__device__ real tri_closest(const real* t, real px, real py, real pz, real* q) {
    real ax = t[0], ay = t[1], az = t[2], b0 = t[3], b1 = t[4], b2 = t[5], c0 = t[6], c1 = t[7], c2 = t[8];
    real abx = b0 - ax, aby = b1 - ay, abz = b2 - az, acx = c0 - ax, acy = c1 - ay, acz = c2 - az;
    real d1 = dot3(abx, aby, abz, px - ax, py - ay, pz - az), d2 = dot3(acx, acy, acz, px - ax, py - ay, pz - az);
    real d3 = dot3(abx, aby, abz, px - b0, py - b1, pz - b2), d4 = dot3(acx, acy, acz, px - b0, py - b1, pz - b2);
    real d5 = dot3(abx, aby, abz, px - c0, py - c1, pz - c2), d6 = dot3(acx, acy, acz, px - c0, py - c1, pz - c2);
    real vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;
    real qx, qy, qz;
    if (d1 <= 0 && d2 <= 0) { qx = ax; qy = ay; qz = az; }
    else if (d3 >= 0 && d4 <= d3) { qx = b0; qy = b1; qz = b2; }
    else if (vc <= 0 && d1 >= 0 && d3 <= 0) { real v = d1 / (d1 - d3); qx = ax + abx * v; qy = ay + aby * v; qz = az + abz * v; }
    else if (d6 >= 0 && d5 <= d6) { qx = c0; qy = c1; qz = c2; }
    else if (vb <= 0 && d2 >= 0 && d6 <= 0) { real w = d2 / (d2 - d6); qx = ax + acx * w; qy = ay + acy * w; qz = az + acz * w; }
    else if (va <= 0 && (d4 - d3) >= 0 && (d5 - d6) >= 0) {
        real w = (d4 - d3) / ((d4 - d3) + (d5 - d6)); qx = b0 + (c0 - b0) * w; qy = b1 + (c1 - b1) * w; qz = b2 + (c2 - b2) * w; }
    else {
        real s = va + vb + vc;
        if (s == 0) { qx = ax; qy = ay; qz = az; }
        else { real v = vb / s, w = vc / s; qx = ax + abx * v + acx * w; qy = ay + aby * v + acy * w; qz = az + abz * v + acz * w; }
    }
    q[0] = qx; q[1] = qy; q[2] = qz;
    real dx = px - qx, dy = py - qy, dz = pz - qz;
    return dx * dx + dy * dy + dz * dz;
}

// one block per query point; its threads split the faces
extern "C" __global__ void closest(const real* P, int nP, const real* T, const real* S, const real* UB, int nF, real* d2out, int* fidout, real* Cout) {
    int i = blockIdx.x;
    if (i >= nP) return;
    real px = P[3 * i], py = P[3 * i + 1], pz = P[3 * i + 2], q[3];
    real best = UB[i];                       // squared upper bound of the distance: only faces that can beat it are tested
    __shared__ real sd[BS];
    __shared__ int sf[BS];
    if (best < 0) {                          // no bound given: the distance to one face in every 8 is one
        real m = 3.4e38f;
        for (int f = threadIdx.x * 8; f < nF; f += BS * 8) m = fminf(m, tri_closest(T + 9 * f, px, py, pz, q));
        sd[threadIdx.x] = m;
        __syncthreads();
        for (int k = BS / 2; k > 0; k >>= 1) {
            if (threadIdx.x < k) sd[threadIdx.x] = fminf(sd[threadIdx.x], sd[threadIdx.x + k]);
            __syncthreads();
        }
        best = sd[0] * (1.0f + 1e-4f) + 1e-9f;
        __syncthreads();
    }
    int bf = -1;
    for (int f = threadIdx.x; f < nF; f += BS) {
        const real* s = S + 4 * f;           // bounding sphere of the face: centre, radius
        real dx = px - s[0], dy = py - s[1], dz = pz - s[2];
        real dc = sqrtf(dx * dx + dy * dy + dz * dz) - s[3];
        if (dc > 0 && dc * dc > best) continue;
        real d = tri_closest(T + 9 * f, px, py, pz, q);
        if (d < best || (bf < 0 && d <= best)) { best = d; bf = f; }
    }
    sd[threadIdx.x] = best; sf[threadIdx.x] = bf;
    __syncthreads();
    for (int k = BS / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) {
            real d = sd[threadIdx.x + k]; int f = sf[threadIdx.x + k];
            int g = sf[threadIdx.x];
            if (f >= 0 && (g < 0 || d < sd[threadIdx.x] || (d == sd[threadIdx.x] && f < g))) { sd[threadIdx.x] = d; sf[threadIdx.x] = f; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int f0 = sf[0] < 0 ? 0 : sf[0];      // no face within the bound (cannot happen for a valid bound)
        d2out[i] = tri_closest(T + 9 * f0, px, py, pz, q);
        fidout[i] = sf[0]; Cout[3 * i] = q[0]; Cout[3 * i + 1] = q[1]; Cout[3 * i + 2] = q[2];
    }
}

extern "C" __global__ void winding(const real* P, int nP, const real* T, int nF, real* out) {
    int i = blockIdx.x;
    if (i >= nP) return;
    real px = P[3 * i], py = P[3 * i + 1], pz = P[3 * i + 2];
    double sum = 0.0;
    for (int f = threadIdx.x; f < nF; f += BS) {
        const real* t = T + 9 * f;
        real ax = t[0] - px, ay = t[1] - py, az = t[2] - pz, bx = t[3] - px, by = t[4] - py, bz = t[5] - pz;
        real cx = t[6] - px, cy = t[7] - py, cz = t[8] - pz;
        real la = sqrtf(dot3(ax, ay, az, ax, ay, az)), lb = sqrtf(dot3(bx, by, bz, bx, by, bz)), lc = sqrtf(dot3(cx, cy, cz, cx, cy, cz));
        real num = ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx);
        real den = la * lb * lc + dot3(ax, ay, az, bx, by, bz) * lc + dot3(bx, by, bz, cx, cy, cz) * la + dot3(cx, cy, cz, ax, ay, az) * lb;
        sum += atan2f(num, den);
    }
    __shared__ double ss[BS];
    ss[threadIdx.x] = sum;
    __syncthreads();
    for (int k = BS / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) ss[threadIdx.x] += ss[threadIdx.x + k];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[i] = (real)(ss[0] / 6.283185307179586);
}
"""
_KERNELS = {}


def _kernels():
    if not _KERNELS:
        mod = cp.RawModule(code=_SRC)
        _KERNELS.update(closest=mod.get_function("closest"), winding=mod.get_function("winding"))
    return _KERNELS


def default_device():
    return torch.device("cuda") if torch.cuda.is_available() and cp is not None else torch.device("cpu")


class Query:
    """Signed distance of points that move a little between calls, to a closed mesh ``V, F`` (negative inside).

    Same contract as ``geometry.LazySignedDistance``: the values below ``thresh`` (with their face ids and closest
    points) are current; points farther out than that may carry an older, larger distance. ``on`` restricts the
    distance and closest point to those faces, the sign comes from the whole mesh. On CUDA the queries are brute
    force over the faces, and the winding number is recomputed only for points that may have crossed the surface
    since it was last known (the distance is 1-Lipschitz).
    """

    def __init__(self, V, F, on=None, device=None):
        self.dev = torch.device(device) if device is not None else default_device()
        V, F = as_np(V), np.ascontiguousarray(F, dtype=np.int64)
        if self.dev.type != "cuda":
            self.lazy = LazySignedDistance(V, F, on)
            return
        self.lazy = None
        self.T_all = torch.as_tensor(V[F].reshape(-1, 9), dtype=torch.float32, device=self.dev).contiguous()
        self.on = None if on is None else torch.as_tensor(np.asarray(on), device=self.dev)
        self.T_on = self.T_all if on is None else self.T_all[self.on].contiguous()
        tri = self.T_on.reshape(-1, 3, 3)
        c = tri.mean(1)
        self.S_on = torch.cat([c, (tri - c[:, None]).norm(dim=2).max(1)[0][:, None] * (1 + 1e-5) + 1e-6], 1).contiguous()
        self.state = None
        self.stat = []

    def _closest(self, P, ub=None):
        """Closest face of each point; ``ub`` an upper bound of its distance (default: found in the kernel)."""
        P = P.contiguous()
        n = len(P)
        ub2 = torch.full((n,), -1.0, device=self.dev) if ub is None else ((ub * (1 + 1e-4) + 1e-5) ** 2).contiguous()
        d2 = torch.empty(n, device=self.dev)
        fid = torch.empty(n, dtype=torch.int32, device=self.dev)
        C = torch.empty(n, 3, device=self.dev)
        if n:
            _kernels()["closest"]((n,), (128,), (cp.asarray(P), np.int32(n), cp.asarray(self.T_on), cp.asarray(self.S_on),
                                                                cp.asarray(ub2), np.int32(len(self.T_on)), cp.asarray(d2), cp.asarray(fid), cp.asarray(C)))
        fid = fid.long()
        return d2.clamp_min(0).sqrt(), fid if self.on is None else self.on[fid], C

    def _inside(self, P):
        P = P.contiguous()
        n = len(P)
        w = torch.empty(n, device=self.dev)
        if n:
            _kernels()["winding"]((n,), (128,), (cp.asarray(P), np.int32(n), cp.asarray(self.T_all), np.int32(len(self.T_all)),
                                                              cp.asarray(w)))
        return w > 0.5

    def __call__(self, points, thresh):
        if self.lazy is not None:
            sd, fid, C = self.lazy(as_np(points), thresh)
            return (torch.as_tensor(sd, dtype=torch.float32, device=self.dev), torch.as_tensor(fid, device=self.dev),
                    torch.as_tensor(C, dtype=torch.float32, device=self.dev))
        P = points.to(self.dev, torch.float32)
        thresh = torch.as_tensor(thresh, dtype=torch.float32, device=self.dev)
        if self.state is None:
            d, fid, C = self._closest(P)
            ins = self._inside(P)
            self.state = dict(Pc=P.clone(), dc=d, fid=fid, C=C, Ps=P.clone(), ds=d.clone(), ins=ins)
            return torch.where(ins, -d, d), fid, C
        s = self.state
        need = (P - s["Ps"]).norm(dim=1) + 1e-5 >= s["ds"]            # the sign may have changed
        k = torch.nonzero(need).squeeze(1)
        if len(k):
            s["ins"][k] = self._inside(P[k])
            s["ds"][k] = (s["dc"][k] - (P[k] - s["Pc"][k]).norm(dim=1)).clamp_min(0)
            s["Ps"][k] = P[k]
        todo = torch.nonzero(s["ins"] | (s["dc"] - (P - s["Pc"]).norm(dim=1) < thresh + 1e-7)).squeeze(1)
        self.stat.append((len(P), len(k), len(todo)))
        if len(todo):
            d, fid, C = self._closest(P[todo], s["dc"][todo] + (P[todo] - s["Pc"][todo]).norm(dim=1))
            s["dc"][todo], s["fid"][todo], s["C"][todo], s["Pc"][todo] = d, fid, C, P[todo]
            s["ds"][todo], s["Ps"][todo] = d, P[todo]
        return torch.where(s["ins"], -s["dc"], s["dc"]), s["fid"], s["C"]


def _bary(P, tri):
    """Barycentric coordinates of points P (numpy) in the triangles tri (n, 3, 3), clipped and renormalised."""
    v0, v1, v2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], P - tri[:, 0]
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = (d00 * d11 - d01 * d01).clip(1e-30)
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    b = np.stack([1 - v - w, v, w], 1)
    b = np.clip(b, 0.0, 1.0)
    return b / b.sum(1, keepdims=True).clip(1e-12)


# --------------------------------------------------------------------------- penetration refinement
def resolve_penetration(Y, F, body_tgt, margin, lam=1.0, iters=20, eps=0.002, mu=0.1, max_push=0.03, exterior=False, device=None):
    """``deform.resolve_penetration`` with the body queries on the GPU (same algorithm, same arguments)."""
    Y0 = as_np(Y).copy()
    Yc = Y0.copy()
    L, _ = uniform_laplacian(len(Y0), F)
    LtL = (L.T @ L).tocsc()
    smooth = _Smoother(LtL, lam)
    floor = np.minimum(margin, eps)
    V_b, F_b = as_np(body_tgt.verts), body_tgt.faces
    vn_b = vertex_normals(V_b, F_b)
    on = exterior_faces(V_b, F_b) if exterior else None
    active = np.zeros(len(Y0), bool)
    stuck = np.zeros(len(Y0), bool)
    target = Y0.copy()
    sdist = Query(V_b, F_b, on, device)
    LtY0 = lam * (LtL @ Y0)
    budget = None
    for _ in range(iters):
        s, fid, C = sdist(torch.from_numpy(Yc), floor - 1e-5)
        s, fid, C = s.double().cpu().numpy(), fid.cpu().numpy(), C.double().cpu().numpy()
        if budget is None:
            budget = (floor - s).clip(0) + max_push
        stuck |= np.linalg.norm(Yc - Y0, axis=1) > budget
        active &= ~stuck
        target[stuck] = Y0[stuck]
        viol = (s < floor - 1e-5) & ~stuck
        if not viol.any():
            break
        bary = _bary(C[viol], V_b[F_b[fid[viol]]])
        n = np.einsum("nk,nka->na", bary, vn_b[F_b[fid[viol]]])
        n /= np.linalg.norm(n, axis=1, keepdims=True).clip(1e-12)
        held = active & ~viol
        target[held] = Yc[held]
        target[viol] = Yc[viol] + (floor[viol] - s[viol])[:, None] * n
        active |= viol
        w = np.where(active, 1.0, mu)
        Yc = smooth(w, w[:, None] * target + LtY0)
    return Yc


# --------------------------------------------------------------------------- cloth
def _csr(M, dev):
    M = M.tocsr()
    M.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(M.indptr.astype(np.int64)), torch.from_numpy(M.indices.astype(np.int64)),
                                   torch.from_numpy(M.data), size=M.shape).to(dev)


class Cloth:
    """Rest quantities of a mesh (as ``physics.Cloth``), on the solver device."""

    def __init__(self, X, F, device=None):
        self.dev = torch.device(device) if device is not None else default_device()
        F = np.asarray(F, dtype=np.int64)
        E = unique_rows(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1))
        self.E = torch.as_tensor(E, device=self.dev)
        Xt = torch.as_tensor(as_np(X), dtype=torch.float32, device=self.dev)
        self.l0 = (Xt[self.E[:, 0]] - Xt[self.E[:, 1]]).norm(dim=1)
        H = hinges(F)
        self.H = torch.as_tensor(H, device=self.dev)
        self.th0 = dihedral(Xt[self.H])
        self.n = len(Xt)
        m = len(E)
        h = H.ravel()
        self.Hsum = _csr(_ordered_csr(h, np.zeros(len(h)), np.arange(len(h)), np.ones(len(h)), (self.n, len(h))), self.dev)
        self.Hcnt = torch.from_numpy(np.bincount(h, minlength=self.n).astype(np.float32)).to(self.dev)
        e = np.arange(m)
        B = _ordered_csr(np.r_[E[:, 0], E[:, 1]], np.r_[np.zeros(m), np.ones(m)], np.r_[e, e], np.r_[np.ones(m), -np.ones(m)], (self.n, m))
        self.B = _csr(B, self.dev)
        lap = (B @ B.T + sp.identity(self.n, dtype=np.float32)).tocsr()       # graph Laplacian (every diagonal entry stored);
        lap.sort_indices()                                                    # the matvec of the global step is one product with it
        self.lap = (torch.from_numpy(lap.indptr.astype(np.int64)).to(self.dev), torch.from_numpy(lap.indices.astype(np.int64)).to(self.dev),
                    torch.from_numpy(lap.data).to(self.dev))
        rows = np.repeat(np.arange(self.n), np.diff(lap.indptr))
        diag = np.flatnonzero(rows == lap.indices)
        lap.data[diag] -= 1.0
        self.lap = (self.lap[0], self.lap[1], torch.from_numpy(lap.data).to(self.dev))
        self.lap_diag = torch.from_numpy(diag).to(self.dev)
        self.deg = torch.from_numpy(np.bincount(E.ravel(), minlength=self.n).astype(np.float32)).to(self.dev)


_CLOTH = {}


def cloth_for(X, F):
    """The ``Cloth`` of a mesh, kept for the next frames (the same arrays are passed for every frame of a subject)."""
    key = (id(X), id(F))
    if key not in _CLOTH:
        _CLOTH.clear()
        _CLOTH[key] = (X, F, Cloth(X, F))
    return _CLOTH[key][2]


def solve(cloth, S, alpha, body, floor, R=None, y0=None, iters=30, inner=5, k_s=2e4, k_b=2.0,
          k_near=1e5, sag=0.02, collide=True, gated=True, gravity=True, reach=0.05, cg=30, mid=False, polish=5,
          k_t=0.0, y_t=None, k_c=0.0, mid_floor=None, exterior=False, slip=0.0):
    """``physics.solve`` on ``cloth.dev`` (same algorithm and arguments, without the ``log`` option)."""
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
        Rt = torch.eye(3, device=dev).expand(n, 3, 3) if R is None else torch.as_tensor(as_np(R), dtype=torch.float32, device=dev)
        target = s + (G / k_att).unsqueeze(1) * (down - Rt @ down)
    i, j = cloth.E[:, 0].contiguous(), cloth.E[:, 1].contiguous()
    kt = torch.as_tensor(np.asarray(k_t, dtype=np.float32), device=dev).expand(n)
    k_diag = k_att + kt
    rhs = k_att.unsqueeze(1) * target
    if bool((kt > 0).any()):
        rhs = rhs + kt.unsqueeze(1) * torch.as_tensor(as_np(y_t), dtype=torch.float32, device=dev)
    diag = k_s * cloth.deg + k_diag
    a_slip = torch.as_tensor(np.asarray(alpha, dtype=np.float32), device=dev).expand(n).unsqueeze(1)

    def slipped(y, plane):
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

    def selector(rows):
        """The constraint points ``rows`` (vertices, or edge midpoints with ``mid``) as weighted pairs of vertices
        (a, b; weights wa, wb): the points are wa y[a] + wb y[b]; the sums onto the vertices use the same weights
        (and their squares)."""
        vi = rows < n
        e = (rows - n).clamp_min(0)
        a_, b_ = torch.where(vi, rows, i[e]), torch.where(vi, rows, j[e])
        wa = torch.where(vi, torch.ones_like(rows, dtype=torch.float32), torch.full_like(rows, 0.5, dtype=torch.float32))
        wb = torch.where(vi, torch.zeros_like(wa), wa)
        return a_, b_, wa.unsqueeze(1), wb.unsqueeze(1)

    def sel_t(x, S, power=1):
        a_, b_, wa, wb = S
        out = torch.zeros(n, 3, device=dev)
        out.index_add_(0, a_, wa ** power * x)
        out.index_add_(0, b_, wb ** power * x)
        return out

    crow, ccol, cval = cloth.lap
    cval = k_s * cval
    cval[cloth.lap_diag] += k_diag
    A = torch.sparse_csr_tensor(crow, ccol, cval, size=(n, n))

    ax = torch.arange(3, device=dev)

    def contact_matrix(S, nr):
        """k_c sum_r (a_r^T nr)(a_r^T nr)^T over the active contacts as a (3n, 3n) sparse matrix, a_r the weights of the
        constraint point on the vertices: the contact term of the matvec, assembled once per round."""
        a_, b_, wa, wb = S
        nn = nr[:, :, None] * nr[:, None, :]
        rows, cols, vals = [], [], []
        for u, wu in ((a_, wa), (b_, wb)):
            for v, wv in ((a_, wa), (b_, wb)):
                rows.append((3 * u[:, None, None] + ax[None, :, None]).expand(-1, 3, 3).reshape(-1))
                cols.append((3 * v[:, None, None] + ax[None, None, :]).expand(-1, 3, 3).reshape(-1))
                vals.append((k_c * (wu * wv)[:, :, None] * nn).reshape(-1))
        coo = torch.sparse_coo_tensor(torch.stack([torch.cat(rows), torch.cat(cols)]), torch.cat(vals), size=(3 * n, 3 * n)).coalesce()
        return coo.to_sparse_csr()

    def matvec(v, Cm=None):
        out = A @ v
        if Cm is not None:
            out = out + (Cm @ v.reshape(-1, 1)).reshape(n, 3)
        return out

    al_b = 1.0 / k_b if k_b > 0 else 0.0
    fl = torch.as_tensor(as_np(floor).clip(-1.0, 1.0), dtype=torch.float32, device=dev)
    fm = torch.cat([fl, torch.minimum(fl[i], fl[j])]) if mid else fl
    if mid and mid_floor is not None:
        fm[n:] = fm[n:].clamp_max(mid_floor)
    act = torch.zeros(len(fm), dtype=torch.bool, device=dev) if contact else None

    def contacts(plane):
        idx, c, nrm = plane
        on_ = act[idx]
        rows = idx[on_]
        return (rows, nrm[on_], (c[on_] * nrm[on_]).sum(1) + fm[rows], selector(rows))

    V_b, F_b = as_np(body.verts), body.faces
    fn_b = torch.as_tensor(face_normals(V_b, F_b), dtype=torch.float32, device=dev)
    on = exterior_faces(V_b, F_b) if exterior else None
    sdist = Query(V_b, F_b, on, dev)

    def planes(y):
        P = torch.cat([y, 0.5 * (y[i] + y[j])]) if mid else y
        sd, fid, C = sdist(P, reach)
        near = torch.nonzero(sd < reach).squeeze(1)
        nrm = torch.sign(sd[near]).unsqueeze(1) * (P[near] - C[near])
        nn = nrm.norm(dim=1, keepdim=True)
        nrm = torch.where(nn > 1e-5, nrm / nn.clamp_min(1e-30), fn_b[fid[near]])
        return near, C[near], nrm

    def project(y, plane):
        idx, c, nrm = plane
        Pm = points(y)
        dd = ((Pm[idx] - c) * nrm).sum(1) - fm[idx]
        push = (-dd.clamp_max(0)).unsqueeze(1) * nrm
        if not mid:
            return y.index_add(0, idx, push)
        vi = idx < n
        e = idx[~vi] - n
        tgt = torch.cat([idx[vi], i[e], j[e]])
        dl = torch.cat([push[vi], push[~vi], push[~vi]])
        hit = dl.abs().sum(1) > 0
        tgt, dl = tgt[hit], dl[hit]
        out = torch.zeros(n, 3, device=dev)
        cnt = torch.zeros(n, device=dev)
        out.index_add_(0, tgt, dl)
        cnt.index_add_(0, tgt, torch.ones(len(tgt), device=dev))
        return y + out / cnt.clamp_min(1).unsqueeze(1)

    plane = None
    for it in range(iters + (polish if contact else 0)):
        if collide and (it % inner == 0 or it >= iters):
            plane = planes(y)
        cur = contacts(plane) if contact else None
        d = y[i] - y[j]
        p = cloth.l0.unsqueeze(1) * d / d.norm(dim=1, keepdim=True).clamp_min(1e-9)
        b = (slipped(y, plane) if slip > 0 and plane is not None else rhs) + k_s * (cloth.B @ p)
        dg = diag.unsqueeze(1)
        if cur is not None:
            rows, nr, off, S = cur
            b = b + k_c * sel_t(off.unsqueeze(1) * nr, S)
            dg = dg + k_c * sel_t(nr ** 2, S, 2)
        Cm = contact_matrix(cur[3], cur[1]) if cur is not None else None
        r = b - matvec(y, Cm)
        z = r / dg
        q = z.clone()
        rz = (r * z).sum()
        for _ in range(cg):
            Aq = matvec(q, Cm)
            step = rz / (q * Aq).sum().clamp_min(1e-30)
            y = y + step * q
            r = r - step * Aq
            z = r / dg
            rz_new = (r * z).sum()
            q = z + (rz_new / rz.clamp_min(1e-30)) * q
            rz = rz_new
        if contact:
            idx, c, nrm = plane
            act.zero_()
            act[idx] = ((points(y)[idx] - c) * nrm).sum(1) - fm[idx] < 0
        if k_b > 0 and len(cloth.H):
            P = y[cloth.H].detach().requires_grad_(True)
            Cb = wrap(dihedral(P) - cloth.th0)
            gr, = torch.autograd.grad(Cb.sum(), P)
            good = torch.isfinite(gr).all(2).all(1) & torch.isfinite(Cb.detach())
            gr = torch.where(good[:, None, None], gr, torch.zeros_like(gr))
            dl = -torch.where(good, Cb.detach(), torch.zeros_like(Cb)) / ((gr ** 2).sum((1, 2)) + al_b)
            y = y + (cloth.Hsum @ (dl[:, None, None] * gr).reshape(-1, 3)) / cloth.Hcnt.clamp_min(1).unsqueeze(1)
        if collide:
            y = project(y, plane)
    for _ in range(polish if collide and not contact else 0):
        y = project(y, planes(y))
    if contact:
        y = project(y, planes(y))
    out = y.detach().cpu().numpy().astype(np.float64)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out

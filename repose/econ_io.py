"""Reading ECON outputs into the SMPL-X body frame, and ECON's own avatar as a baseline."""
import os.path as osp

import numpy as np
import scipy.sparse as sp
import torch
import trimesh
from smplx.lbs import batch_rigid_transform, batch_rodrigues, vertices2joints

from . import body as B

FLIP = np.array([1.0, -1.0, -1.0])


def load_params(obj_dir, name):
    p = np.load(osp.join(obj_dir, f"{name}_smpl_00.npy"), allow_pickle=True).item()
    return {k: v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v) for k, v in p.items()}


def to_body_frame(V, params):
    """ECON saves meshes as (posed + transl) * scale * FLIP; undo it."""
    return np.asarray(V) * FLIP / float(params["scale"].reshape(-1)[0]) - params["transl"].reshape(3)


def load_reconstruction(obj_dir, name):
    """ECON's clothed mesh and fitted SMPL-X parameters, both in the SMPL-X body frame."""
    params = load_params(obj_dir, name)
    mesh = trimesh.load(osp.join(obj_dir, f"{name}_0_full.obj"), process=False)
    return to_body_frame(mesh.vertices, params), np.asarray(mesh.faces, dtype=np.int64), params


def model_for(params, model_dir, gender="neutral"):
    return B.load_model(model_dir, gender, num_betas=params["betas"].shape[-1],
                        num_expr=params["expression"].shape[-1])


def source_body(model, params):
    return B.forward(model, params["betas"], B.full_pose_from_params(params),
                     expression=params["expression"])


def avatarizer_repose(cache_dir, full_pose, joints=None):
    """Pose ECON's avatarizer model (apps/avatarizer.py, econ.pt) with a (55, 3) pose.

    With ``joints=None`` this is exactly apps/animation.py: the joints are regressed from
    the canonical clothed mesh with ECON's kNN-transferred J_regressor. Passing the
    canonical (zero-pose) joints of the fitted body gives a stronger variant of the
    same baseline that only differs in the skeleton.
    """
    d = torch.load(osp.join(cache_dir, "econ.pt"), map_location="cpu")
    v = d["v_template"].float()
    R = batch_rodrigues(torch.as_tensor(full_pose).reshape(-1, 3).float()).view(1, -1, 3, 3)
    v_posed = v + ((R[:, 1:] - torch.eye(3)).view(1, -1) @ d["posedirs"].float()).view(1, -1, 3)
    J = vertices2joints(d["J_regressor"].float(), v) if joints is None else \
        torch.as_tensor(joints).float().reshape(1, -1, 3)
    _, A = batch_rigid_transform(R, J, d["parents"])
    T = (d["lbs_weights"].float()[None] @ A.view(1, A.shape[1], 16)).view(1, -1, 4, 4)
    verts = (T[..., :3, :3] @ v_posed[..., None])[..., 0] + T[..., :3, 3]
    return verts[0].numpy().astype(np.float64), np.asarray(d["faces"], dtype=np.int64)


def avatarizer_weights(cache_dir):
    """The avatarizer's own skin weights (one row per vertex of avatarizer_repose's mesh)."""
    return torch.load(osp.join(cache_dir, "econ.pt"), map_location="cpu")["lbs_weights"].float().numpy()


def clear_penetration(Va, Ya, F, W, body_src, body_tgt, iters=40, eps=0.002):
    """The avatarizer's re-posed mesh Ya after the source-penetration step of ours: the refinement pushes
    every vertex at least eps out of the target body, except on the head, where it may stay as deep as
    the source surface Va was in the source body (W: the avatarizer's skin weights)."""
    from .deform import resolve_penetration
    from .geometry import signed_distance
    from .pipeline import HEAD_JOINTS
    margin = signed_distance(Va, body_src.verts, body_src.faces)[0]
    margin = np.where(np.isin(np.asarray(W).argmax(1), HEAD_JOINTS), margin, np.inf)
    return resolve_penetration(Ya, F, body_tgt, margin, iters=iters, eps=eps)


def avatar_source(cache_dir, model, params):
    """The body-joint avatarizer's surface at the source pose (as econ_avatar_bodyJ builds it)."""
    rest = B.forward(model, params["betas"], torch.zeros(55, 3), expression=params["expression"]).joints
    return avatarizer_repose(cache_dir, B.full_pose_from_params(params).reshape(55, 3), rest)


def avatar_surface(X, F, Va, Fa, body_src, W, joints, reach=0.02, rings=3, mask=None):
    """Move ECON's vertices X onto the avatarizer's source surface Va, Fa where both describe the same tight cloth.

    A vertex is moved when the nearest source-body vertex is skinned (argmax of W) to one of ``joints``
    and the avatarizer's surface is within ``reach`` of it: further away the avatarizer has replaced or
    smoothed away loose cloth, which is kept as reconstructed. The weight is 1 up to reach / 2, falls
    smoothly to 0 at reach; the part mask is averaged over ``rings`` mesh rings, so the edit leaves no
    step at part borders. A per-vertex ``mask`` in [0, 1] replaces the part mask (``joints`` is then
    not used). The topology of X is kept.
    """
    from scipy.spatial import cKDTree
    from .geometry import closest_on_mesh, uniform_laplacian
    X = np.asarray(X, np.float64)
    C = closest_on_mesh(X, np.asarray(Va, np.float64), np.asarray(Fa))[3]
    t = np.clip((reach - np.linalg.norm(C - X, axis=1)) / (0.5 * reach), 0.0, 1.0)
    if mask is None:
        lab = np.asarray(W).argmax(1)[cKDTree(np.asarray(body_src.verts)).query(X)[1]]
        w = np.isin(lab, joints).astype(np.float64)
    else:
        w = np.asarray(mask, np.float64)
    L, _ = uniform_laplacian(len(X), F)
    A = sp.diags(1.0 / L.diagonal().clip(1)) @ (sp.diags(L.diagonal()) - L)
    for _ in range(rings):
        w = 0.5 * (w + A @ w)
    w = w * t * t * (3 - 2 * t)
    return X + w[:, None] * (C - X), w


def head_hybrid(Va, Fa, X, F, body_src, W):
    """The avatarizer's surface Va, Fa at the source pose with its head taken from ECON's mesh X, F.

    A face belongs to the head when the nearest source-body vertex of its first corner is skinned
    mostly to the head (W: the body's skin weights). The two parts are not welded: both meshes lie
    on the same surface at the seam.
    """
    from scipy.spatial import cKDTree
    from .pipeline import HEAD_JOINTS
    tree, lab = cKDTree(np.asarray(body_src.verts)), np.asarray(W).argmax(1)
    Fa, F, X = np.asarray(Fa), np.asarray(F), np.asarray(X)
    keep = ~np.isin(lab[tree.query(Va[Fa[:, 0]])[1]], HEAD_JOINTS)
    Fh = F[np.isin(lab[tree.query(X[F[:, 0]])[1]], HEAD_JOINTS)]
    used = np.unique(Fh)
    remap = np.full(len(X), -1, dtype=np.int64)
    remap[used] = np.arange(len(used)) + len(Va)
    return np.vstack([Va, X[used]]), np.vstack([Fa[keep], remap[Fh]])

"""SMPL-X forward pass that also exposes the per-joint rigid transforms.

The skinning code needs the 4x4 transform of every joint in the source and the
target pose, which the stock ``smplx`` forward does not return.
"""
from dataclasses import dataclass

import numpy as np
import smplx
import torch
from smplx.lbs import batch_rigid_transform, batch_rodrigues, blend_shapes, vertices2joints

NUM_JOINTS = 55

# SMPL-X joint indices used for joint-region metrics.
JOINT_IDS = {
    "l_shoulder": 16, "r_shoulder": 17, "l_elbow": 18, "r_elbow": 19,
    "l_wrist": 20, "r_wrist": 21, "l_hip": 1, "r_hip": 2,
    "l_knee": 4, "r_knee": 5, "l_ankle": 7, "r_ankle": 8,
}


EYE_JOINTS = (23, 24)


def skin_faces(model):
    """SMPL-X faces without the eyeballs.

    The eyeballs are closed surfaces inside the head. Inside/outside tests against them
    are ambiguous (a point between eyeball and eyelid counts as inside, its nearest
    surface is the eyeball), so penetration is measured against the skin only.
    """
    eye = np.isin(model.lbs_weights.argmax(1).numpy(), EYE_JOINTS)
    F = model.faces.astype(np.int64)
    return F[~eye[F].all(1)]


@dataclass
class BodyState:
    verts: torch.Tensor   # (V, 3) posed vertices in world space
    joints: torch.Tensor  # (55, 3) posed joints in world space
    G: torch.Tensor       # (55, 4, 4) rest -> world transform of each joint
    faces: np.ndarray     # (F, 3) skin faces (no eyeballs)
    pose_offsets: torch.Tensor = None  # (V, 3) pose-corrective blend shape in the rest frame


def load_model(model_dir, gender="neutral", num_betas=10, num_expr=10, ext="npz"):
    return smplx.create(
        model_dir, model_type="smplx", gender=gender, use_pca=False, flat_hand_mean=True,
        num_betas=num_betas, num_expression_coeffs=num_expr, ext=ext,
    )


def full_pose_from_params(p):
    """Stack SMPL-X pose params (axis-angle) into a (55, 3) tensor."""
    def get(k, n):
        if k in p and p[k] is not None:
            return torch.as_tensor(np.asarray(p[k]), dtype=torch.float32).reshape(n, 3)
        return torch.zeros(n, 3)
    return torch.cat([
        get("global_orient", 1), get("body_pose", 21), get("jaw_pose", 1),
        get("leye_pose", 1), get("reye_pose", 1),
        get("left_hand_pose", 15), get("right_hand_pose", 15),
    ], 0)


@torch.no_grad()
def forward(model, betas, full_pose, transl=None, expression=None, scale=1.0):
    """Posed SMPL-X body plus world transform of every joint.

    world(x_rest) = scale * (G_j[:3,:3] x_rest + G_j[:3,3]); scale and transl are
    folded into G so downstream code only deals with one 4x4 per joint.
    """
    betas = torch.as_tensor(np.asarray(betas), dtype=torch.float32).reshape(1, -1)
    nb = model.shapedirs.shape[-1]
    betas = torch.nn.functional.pad(betas, (0, max(0, nb - betas.shape[1])))[:, :nb]
    ne = model.expr_dirs.shape[-1]
    expr = torch.zeros(1, ne) if expression is None else torch.as_tensor(
        np.asarray(expression), dtype=torch.float32).reshape(1, -1)
    expr = torch.nn.functional.pad(expr, (0, max(0, ne - expr.shape[1])))[:, :ne]

    shape = torch.cat([betas, expr], -1)
    shapedirs = torch.cat([model.shapedirs, model.expr_dirs], -1)
    v_shaped = model.v_template[None] + blend_shapes(shape, shapedirs)
    J = vertices2joints(model.J_regressor, v_shaped)

    rot = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(1, -1, 3, 3)
    eye = torch.eye(3)
    pose_feat = (rot[:, 1:] - eye).reshape(1, -1)
    pose_off = (pose_feat @ model.posedirs).reshape(1, -1, 3)
    v_posed = v_shaped + pose_off
    J_posed, A = batch_rigid_transform(rot, J, model.parents)

    S = torch.eye(4)
    S[:3, :3] *= float(scale)
    t = torch.zeros(3) if transl is None else torch.as_tensor(
        np.asarray(transl), dtype=torch.float32).reshape(3)
    S[:3, 3] = float(scale) * t
    G = S[None] @ A[0]

    W = model.lbs_weights
    T = (W @ G.reshape(-1, 16)).reshape(-1, 4, 4)
    v = (T[:, :3, :3] @ v_posed[0, :, :, None])[..., 0] + T[:, :3, 3]
    j = (S[:3, :3] @ J_posed[0].T).T + S[:3, 3]
    return BodyState(v, j, G, skin_faces(model), pose_off[0])


def relative_transforms(src: BodyState, tgt: BodyState):
    """Per-joint transform taking source-pose world points to target-pose world points."""
    return tgt.G @ torch.linalg.inv(src.G)

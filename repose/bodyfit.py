"""Stage 1 body fit: a stronger SMPL-X estimate for ECON, from a learned initialisation and an
image-space refinement.

ECON fits SMPL-X to the image with three terms (silhouette against the person mask, 2D landmarks,
and the difference between rendered SMPL-X normals and the predicted clothed normals), starting from
the estimate of PIXIE. Bad starts (squats, bent torsos, unusual poses) are not repaired by 50 steps of
that loop. This module keeps the loop but changes what it starts from and how it is regularised:

* the pose and shape of a modern regressor (Multi-HMR, 896 L) replace the PIXIE start; its rotation is
  expressed in ECON's weak-perspective crop with a closed-form scale and translation fit to the
  detected landmarks;
* the same three terms are optimised, each switchable for ablations, with a pose prior that pulls
  towards the regressor's pose and a shape prior, then a short second stage at a lower learning rate;
* the result is written in ECON's own format, so ECON (with ``force_smpl_optim: False``) and the
  re-posing code consume it unchanged.

Only torch is needed here. The ECON objects (SMPL-X layer, renderer, normal network) are passed in by
``scripts/refine_body.py``.
"""
import time

import numpy as np
import torch


def fast_raster(render):
    """Make ECON's renderer bin faces (coarse-to-fine rasterisation) instead of testing every face at
    every pixel (its ``bin_size=-1``). The fragments are the same; the fitting loop renders the body
    twice per step (normals and soft silhouette), and this is most of its time.
    """
    init = render.init_renderer

    def wrapped(camera, type="mesh", bg="gray"):
        init(camera, type, bg)
        for k in ("meshRas", "silhouetteRas"):
            if hasattr(render, k):
                getattr(render, k).raster_settings.bin_size = None
    render.init_renderer = wrapped
    return render


def rotvec_to_rotmat(v):
    """(..., 3) axis-angle -> (..., 3, 3)."""
    v = torch.as_tensor(v, dtype=torch.float32)
    th = v.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = v / th
    K = torch.zeros(*v.shape[:-1], 3, 3, dtype=v.dtype, device=v.device)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand_as(K)
    return eye + s * K + (1 - c) * (K @ K)


def to_rot6d(R):
    """ECON's 6D layout: the first two columns of each matrix, flattened row-major."""
    return R[..., :, :2].reshape(*R.shape[:-2], 6)


def change_frame(R, signs):
    """Re-express a global orientation in an output frame whose axes are the camera's with the
    given signs: S R with S = diag(signs) (S is a rotation when the signs multiply to one)."""
    S = torch.diag(torch.as_tensor(signs, dtype=R.dtype, device=R.device))
    return S @ R


def ortho_fit(joints, landmarks, conf):
    """Closed-form weak-perspective camera of ECON's loop.

    ECON maps a joint J to the normalised image point ((J + t) * s + 1) / 2 in x and y. Given
    landmarks L in the same space this is linear in (s, s t_x, s t_y); returns s and t.
    """
    J, L, w = joints[:, :2], landmarks[:, :2], conf
    ok = w > 0
    J, L, w = J[ok], L[ok], w[ok].sqrt()
    A = torch.zeros(2 * len(J), 3, dtype=J.dtype)
    A[0::2, 0], A[0::2, 1] = J[:, 0], 1
    A[1::2, 0], A[1::2, 2] = J[:, 1], 1
    b = (2 * L - 1).reshape(-1)
    ww = w.repeat_interleave(2)
    x = torch.linalg.lstsq((A * ww[:, None]), (b * ww)[:, None]).solution[:, 0]
    s = x[0].clamp_min(1e-3)
    return s, x[1:] / s


class Fit:
    """Optimisable pose, shape and translation of one subject, in ECON's parametrisation."""

    def __init__(self, orient6, pose6, betas, trans, scale, learn_scale=False, learn_shape=True):
        self.learn_shape = learn_shape
        self.orient = orient6.clone().requires_grad_(True)
        self.pose = pose6.clone().requires_grad_(True)
        self.betas = betas.clone().requires_grad_(True)
        self.trans = trans.clone().requires_grad_(True)
        self.log_scale = torch.log(scale.detach().clone()).requires_grad_(learn_scale)
        self.learn_scale = learn_scale
        self.init = [t.detach().clone() for t in (orient6, pose6, betas)]

    @property
    def scale(self):
        return self.log_scale.exp()

    def params(self):
        return ([self.pose, self.trans, self.orient] + ([self.betas] if self.learn_shape else [])
                + ([self.log_scale] if self.learn_scale else []))


def run(data, fit, smpl_forward, render_normal, get_masks, normal_net, pairs, joint_ids,
        rot6d_to_rotmat, terms=("silhouette", "joint", "normal"), steps=150, lr=1e-2,
        w_pose=0.0, w_shape=0.0, weights=None, thresholds=(0.5, 0.0), device="cuda",
        sil_mode="abs", shape_to_init=False, normal_every=1, early_stop=0.0, timer=None):
    """The ECON body-fitting loop with switchable terms and priors.

    ``smpl_forward`` maps (betas, pose matrices, orient matrix) to vertices, landmarks and joints in
    the loop frame; ``render_normal`` / ``get_masks`` render the posed body; ``normal_net`` predicts
    the clothed normal maps. ``data`` is one item of ECON's TestDataset. Returns the final verts
    (loop frame, scaled) and the loss history.

    ``sil_mode="abs"`` is ECON's symmetric silhouette |M_body - M_person|, which pulls the body out
    to the clothing outline. ``sil_mode="inside"`` is clothing-aware: clothes only ever enlarge the
    person mask, so only body pixels outside it are penalised, max(0, M_body - M_person).
    ``shape_to_init`` pulls the shape towards the initial estimate instead of towards the mean.
    With ``Fit(learn_shape=False)`` the shape is held at the initial estimate (not optimised).

    Objective as implemented (theta: body pose and global orientation in 6D, beta: first 10 shape coefficients, t: translation,
    s: weak-perspective scale, all images in ECON's 512 x 512 crop, orthographic camera x_img = ((J + t) s + 1) / 2 in x and y):
        L = w_sil  mean_px |M_body - M_person|                       (inside: mean_px max(0, M_body - M_person); front and back masks;
                                                                      term is zero when the body overlaps the mask by less than body_thres)
          + w_nrm  mean_px(overlap) |N_body - N_pred| / 2             (clothed-normal network, front and back; only where body and mask overlap)
          + w_jnt  mean_k c_k |l_k - pi(J_k)|_2   (x10 if the silhouette differs by more than cloth_thres: loose clothing; c_k landmark
                                                    confidence, set to 0 unless > 0.95 when occluded; image units of the unit crop)
          + w_pose mean((theta - theta_0)^2) + w_shape mean_10((beta - ref)^2)    (ref = 0, or beta_0 with shape_to_init)
    Visibility: the rendered body masks are the rasteriser's own (front and back faces of the posed body, no occlusion by clothes);
    normals and silhouette use the same 512 px renders. Units: image terms are fractions of crop pixels / unit crop lengths, shape and
    pose terms are in coefficient / 6D units; there is no metric prior on the body size (s is free with learn_scale).

    ``normal_every`` = k reruns the normal network only every k steps and reuses its maps in
    between (k = 1 is ECON). ``early_stop`` = e stops once the total loss fell by less than a
    fraction e over the last 10 steps (0 never stops). ``timer``, if a dict, collects seconds per
    stage (CUDA-synchronised).
    """
    cloth_thres, body_thres = thresholds
    weights = {"silhouette": 1.0, "joint": 1.0, "normal": 1.0, **(weights or {})}
    opt = torch.optim.Adam(fit.params(), lr=lr, amsgrad=True)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, min_lr=1e-5, patience=5)
    flip_z = torch.tensor([1.0, 1.0, -1.0], device=device)
    flip_yz = torch.tensor([1.0, -1.0, -1.0], device=device)
    gt_mask = data["img_mask"].to(device)
    lmk = data["landmark"][:, pairs[:, 0], :2].to(device)
    conf0 = data["landmark"][:, pairs[:, 0], -1].to(device)
    in_tensor = {"smpl_faces": data["smpl_faces"], "image": data["img_icon"].to(device), "mask": gt_mask}
    hist, totals = [], []

    def tick(key, t0):
        if timer is None:
            return t0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        timer[key] = timer.get(key, 0.0) + t1 - t0
        return t1

    for it in range(steps):
        t = tick("other", time.perf_counter())
        opt.zero_grad()
        n_body, n_pose = fit.pose.shape[:2]
        orient = rot6d_to_rotmat(fit.orient.view(-1, 6)).view(n_body, 1, 3, 3)
        pose = rot6d_to_rotmat(fit.pose.view(-1, 6)).view(n_body, n_pose, 3, 3)
        verts, _, joints = smpl_forward(fit.betas, pose, orient)
        t = tick("smpl_forward", t)
        verts = (verts + fit.trans) * fit.scale
        joints = (joints + fit.trans) * fit.scale * flip_z
        j2d = (joints[:, joint_ids, :] + 1.0) * 0.5
        pred = j2d[:, pairs[:, 1], :2]
        in_tensor["T_normal_F"], in_tensor["T_normal_B"] = render_normal(verts * flip_yz, in_tensor["smpl_faces"])
        t = tick("render_normal", t)
        mask_f, mask_b = get_masks()
        t = tick("get_masks", t)
        if it % normal_every == 0:
            with torch.no_grad():
                in_tensor["normal_F"], in_tensor["normal_B"] = normal_net.netG(in_tensor)
            t = tick("netG", t)
        diff_f = torch.abs(in_tensor["T_normal_F"] - in_tensor["normal_F"])
        diff_b = torch.abs(in_tensor["T_normal_B"] - in_tensor["normal_B"])
        smpl_arr = torch.cat([mask_f, mask_b], dim=-1)
        gt_arr = gt_mask.repeat(1, 1, 2)
        diff_s = torch.abs(smpl_arr - gt_arr)
        sil = diff_s if sil_mode == "abs" else torch.relu(smpl_arr - gt_arr)
        cloth_overlap = diff_s.sum(dim=[1, 2]) / gt_arr.sum(dim=[1, 2])
        loose = cloth_overlap > cloth_thres
        bg = in_tensor["T_normal_F"][0, 0, 0, 0]
        fake = torch.cat([in_tensor["T_normal_F"][:, 0].ne(bg).float(),
                          in_tensor["T_normal_B"][:, 0].ne(bg).float()], dim=-1)
        body_overlap = (gt_arr * fake.gt(0.0)).sum(dim=[1, 2]) / fake.gt(0.0).sum(dim=[1, 2])
        occluded = body_overlap < body_thres
        overlap_mask = (gt_arr * fake).unsqueeze(1)
        conf = conf0.clone()
        conf[torch.where(occluded)[0]] *= conf[torch.where(occluded)[0]] > 0.95
        loss = {
            "silhouette": sil.mean() * (0.0 if occluded.any() else 1.0),
            "normal": (diff_f * overlap_mask[..., :512] + diff_b * overlap_mask[..., 512:]).mean() / 2.0,
            "joint": (torch.norm(lmk - pred, dim=2) * conf).mean() * (10.0 if loose.any() else 1.0),
        }
        total = sum(weights[k] * loss[k] for k in terms)
        if w_pose:
            total = total + w_pose * ((fit.pose - fit.init[1]) ** 2).mean() \
                + w_pose * ((fit.orient - fit.init[0]) ** 2).mean()
        if w_shape:
            ref = fit.init[2][:, :10] if shape_to_init else 0.0
            total = total + w_shape * ((fit.betas[:, :10] - ref) ** 2).mean()
        hist.append({k: float(v) for k, v in loss.items()})
        t = tick("loss", t)
        total.backward()
        opt.step()
        sched.step(total)
        tick("backward", t)
        totals.append(float(total))
        if early_stop and len(totals) > 10 and totals[-11] - totals[-1] < early_stop * abs(totals[-11]):
            break
    return verts.detach(), in_tensor, hist

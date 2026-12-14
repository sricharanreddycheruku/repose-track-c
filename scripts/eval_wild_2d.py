"""Track C without 3D ground truth: check ECON reconstructions against their input images.

Silhouette IoU and 2D joint reprojection error are measured with models that ECON's body
fit does not use (it fits to u2net masks and MediaPipe landmarks): masks come from rembg's
u2net_human_seg and joints from torchvision's COCO Keypoint R-CNN. Errors against the fit
targets are stored as well for reference. The crop is recomputed with ECON's own
preprocessing, so it matches the one the reconstruction was made from.

Run from the ECON root with the econ environment active:
    python <repo>/scripts/eval_wild_2d.py --images <dir> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --out results/wild_2d.json
"""
import argparse
import json
import os.path as osp
import sys
from glob import glob

import numpy as np
import torch
import trimesh
from skimage.draw import polygon

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, ".")
from repose import econ_io as E  # noqa: E402

RES = 512
Y_SIGN = -1.0     # the saved mesh has y up, image rows grow downwards
# person's left/right: SMPL-X joint -> COCO keypoint -> MediaPipe pose landmark
SMPLX = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
COCO = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
MEDIAPIPE = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def to_pixels(P):
    return np.stack([(P[:, 0] + 1) * 0.5 * RES, (Y_SIGN * P[:, 1] + 1) * 0.5 * RES], 1)


def silhouette(V, F):
    uv = to_pixels(V)
    mask = np.zeros((RES, RES), bool)
    for t in uv[F]:
        rr, cc = polygon(t[:, 1], t[:, 0], (RES, RES))
        mask[rr, cc] = True
    return mask


def iou(a, b):
    return float((a & b).sum() / max((a | b).sum(), 1))


def joint_error(pred, ref, ok):
    return float(np.linalg.norm(pred[ok] - ref[ok], axis=1).mean()) if ok.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--econ", required=True, help="ECON output folder containing obj/")
    ap.add_argument("--smplx", required=True, help="folder containing smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--out", default="results/wild_2d.json")
    ap.add_argument("--kp_thresh", type=float, default=2.0, help="Keypoint R-CNN score threshold")
    a = ap.parse_args()

    from rembg.bg import remove
    from rembg.session_factory import new_session
    from torchvision.models import detection
    from lib.common.imutils import process_image, remove_floats

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # same detector call as ECON's TestDataset, so the crop is identical
    detector = detection.maskrcnn_resnet50_fpn(weights=detection.MaskRCNN_ResNet50_FPN_V2_Weights).eval()
    kprcnn = detection.keypointrcnn_resnet50_fpn(weights="DEFAULT").eval().to(dev)
    seg = new_session("u2net_human_seg")
    obj = osp.join(a.econ, "obj")
    rows = []
    for path in sorted(glob(osp.join(a.images, "*"))):
        name = osp.splitext(osp.basename(path))[0]
        if not osp.exists(osp.join(obj, f"{name}_0_full.obj")):
            continue
        with torch.no_grad():
            d = process_image(path, "pixie", True, RES, detector)
        crop = (d["img_crop"][0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        fit_mask = d["img_mask"][0].numpy() > 0.5
        eval_mask = remove_floats(remove(crop, post_process_mask=True, session=seg)[:, :, [3]])[..., 0] > 0.5

        mesh = trimesh.load(osp.join(obj, f"{name}_0_full.obj"), process=False)
        p = E.load_params(obj, name)
        body = E.source_body(E.model_for(p, a.smplx), p)
        to_obj = lambda X: (np.asarray(X) + p["transl"].reshape(3)) * float(p["scale"].reshape(-1)[0]) * E.FLIP
        cloth = silhouette(np.asarray(mesh.vertices), np.asarray(mesh.faces))
        naked = silhouette(to_obj(body.verts), np.asarray(body.faces))
        J = to_pixels(to_obj(body.joints)[SMPLX])

        with torch.no_grad():
            kp = kprcnn([torch.tensor(crop[..., :3]).permute(2, 0, 1).float().div(255).to(dev)])[0]
        if len(kp["scores"]):
            i = int(kp["scores"].argmax())
            coco = kp["keypoints"][i, COCO, :2].cpu().numpy()
            ok = kp["keypoints_scores"][i, COCO].cpu().numpy() > a.kp_thresh
        else:
            coco, ok = np.zeros((len(COCO), 2)), np.zeros(len(COCO), bool)
        mp = d["landmark"][0].numpy()[MEDIAPIPE]
        ys = np.where(eval_mask.any(1))[0]
        height = float(ys.max() - ys.min() + 1) if len(ys) else float(RES)
        rows.append({
            "name": name,
            "iou_cloth": iou(cloth, eval_mask), "iou_cloth_fit": iou(cloth, fit_mask),
            "iou_body": iou(naked, eval_mask),
            "joint_px": joint_error(J, coco, ok), "joints_used": int(ok.sum()),
            "joint_px_fit": joint_error(J, mp[:, :2] * RES, mp[:, 3] > 0.5),
            "height_px": height,
        })
        print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "name"},
              flush=True)
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()

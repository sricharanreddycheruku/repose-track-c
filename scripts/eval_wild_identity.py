"""Track C without 3D ground truth: identity similarity across rendered views.

Each reconstruction is textured by projecting the input image onto the surface visible in it
(inside the person mask of ECON's preprocessing):
every rendered pixel is mapped through its triangle to the same surface point in the input pose
and takes the image colour there (hidden points take the colour of the nearest visible vertex), so
the texture does not depend on the mesh resolution. The re-posed meshes are rendered
around the head from three yaw angles relative to the input view of the head (the head rotation
of the motion frame is undone first, so every method is seen from the same viewpoints), and the face in every render is compared with the face in
the input image by the cosine similarity of AuraFace embeddings (an ArcFace-type face recognition
network that ECON does not use). Faces are located and aligned with MediaPipe Face Mesh in both
the renders and the input image. For scale, the same score is computed between renders and the
input images of the other subjects (impostor pairs).

``--embedding adaface`` swaps AuraFace for AdaFace (IR-101 trained on WebFace4M, official AdaFace
weights as released in the CVLface collection), a second recognition model with a different
architecture family, loss and training set; everything else stays the same. ``--lhm <dir>`` adds
LHM as a method; its re-posed meshes come from scripts/run_lhm.py (see eval_lhm.py).

Run from the ECON root with the econ environment active:
    python <repo>/scripts/eval_wild_identity.py --images <dir> --econ <out>/econ \
        --smplx <ECON>/data/smpl_related/models --motion <ECON>/examples/motions/rasputin_smplx.pkl \
        --out results/wild_identity.json [--renders results/identity_renders]
"""
import argparse
import json
import os
import os.path as osp
import sys
import traceback
from glob import glob

import cv2
import numpy as np
import torch
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.transform import SimilarityTransform

sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
sys.path.insert(0, ".")
from eval_wild import AVH, BASELINES, motion_poses  # noqa: E402
from repose import body as B  # noqa: E402
from repose import econ_io as E  # noqa: E402
from repose.pipeline import PRESETS, repose  # noqa: E402

RES = 512                 # ECON crop resolution; the saved mesh spans [-1, 1] over the crop
FACE_RES = 384            # head renders and input head crops
HEAD_HALF = 0.2           # half side of the head window, metres
YAWS = (-30.0, 0.0, 30.0)
HEAD_JOINT = 15
# ArcFace five-point template (image-left eye, image-right eye, nose, mouth corners)
ARCFACE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)
FACE_MESH_5 = [(33, 133), (362, 263), (1,), (61,), (291,)]


class AdaFace:
    """AdaFace IR-101 (CVLface release folder with models/iresnet/model.py and pretrained_model/model.pt)."""

    def __init__(self, folder, device):
        import importlib.util
        spec = importlib.util.spec_from_file_location("adaface_iresnet", osp.join(folder, "models/iresnet/model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net = mod.IR_101(input_size=(112, 112), output_dim=512)
        sd = torch.load(osp.join(folder, "pretrained_model/model.pt"), map_location="cpu")
        self.net.load_state_dict({k[4:] if k.startswith("net.") else k: v for k, v in sd.items()})
        self.net.eval().to(device)
        self.device = device

    def run(self, blob):
        with torch.no_grad():
            return [self.net(torch.from_numpy(blob).to(self.device)).cpu().numpy()]


class Faces:
    def __init__(self, model, adaface=None):
        import mediapipe as mp
        self.mesh = mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                                     min_detection_confidence=0.3)
        if adaface is not None:
            self.net = AdaFace(adaface, "cuda" if torch.cuda.is_available() else "cpu")
            self.inp = None
            return
        import onnxruntime as ort
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.net = ort.InferenceSession(model, providers=prov)
        self.inp = self.net.get_inputs()[0].name

    def embed(self, img):
        """Unit face embedding of an RGB uint8 image, or None if no face is found."""
        res = self.mesh.process(img)
        if not res.multi_face_landmarks:
            return None
        h, w = img.shape[:2]
        lm = np.array([[p.x * w, p.y * h] for p in res.multi_face_landmarks[0].landmark])
        pts = np.stack([lm[list(i)].mean(0) for i in FACE_MESH_5])
        t = SimilarityTransform()
        t.estimate(pts, ARCFACE)
        face = cv2.warpAffine(img, t.params[:2], (112, 112), borderValue=0)
        blob = ((face.astype(np.float32) - 127.5) / 127.5).transpose(2, 0, 1)[None]
        e = (self.net.run(blob) if self.inp is None else self.net.run(None, {self.inp: blob}))[0][0]
        return e / np.linalg.norm(e)


def rasterize(V, F, size, dev):
    """Orthographic z-buffer of V (x right, y up, z towards the camera, view window [-1, 1]^2)."""
    from pytorch3d.renderer.mesh.rasterize_meshes import rasterize_meshes
    from pytorch3d.structures import Meshes
    v = torch.tensor(np.stack([-V[:, 0], V[:, 1], 10.0 - V[:, 2]], 1), dtype=torch.float32, device=dev)
    f = torch.tensor(np.asarray(F), dtype=torch.int64, device=dev)
    p2f, zbuf, bary, _ = rasterize_meshes(Meshes([v], [f]), image_size=size, faces_per_pixel=1,
                                          blur_radius=0.0, bin_size=0)
    return p2f[0, ..., 0].cpu().numpy(), 10.0 - zbuf[0, ..., 0].cpu().numpy(), bary[0, :, :, 0].cpu().numpy()


def crop_pixels(Vobj):
    return np.stack([(Vobj[:, 0] + 1) * 0.5 * RES, (1 - Vobj[:, 1]) * 0.5 * RES], 1)


def sample(image, xy):
    return np.stack([map_coordinates(image[..., c], [xy[:, 1], xy[:, 0]], order=1, mode="nearest")
                     for c in range(3)], 1)


class Texture:
    """Projective texture of a mesh in the input pose (obj frame) from the input image."""

    def __init__(self, Xobj, F, image, Minv, dev, mask=None):
        self.X, self.F, self.image, self.Minv = Xobj, np.asarray(F), image, Minv
        self.mask = np.ones((RES, RES), bool) if mask is None else mask
        _, self.depth, _ = rasterize(Xobj, F, RES, dev)
        vis = self.visible(Xobj)
        self.C = self.colour(Xobj)
        if vis.any() and not vis.all():
            _, j = cKDTree(Xobj[vis]).query(Xobj[~vis])
            self.C[~vis] = self.C[vis][j]

    def visible(self, P, tol=0.01):
        cr = np.clip(crop_pixels(P).astype(int), 0, RES - 1)
        return (P[:, 2] >= self.depth[cr[:, 1], cr[:, 0]] - tol) & self.mask[cr[:, 1], cr[:, 0]]

    def colour(self, P):
        xy = np.concatenate([crop_pixels(P), np.ones((len(P), 1))], 1) @ self.Minv.T
        return sample(self.image, xy)

    def at(self, fid, bary):
        P = np.einsum("nk,nkc->nc", bary, self.X[self.F[fid]])
        C = np.einsum("nk,nkc->nc", bary, self.C[self.F[fid]])
        vis = self.visible(P)
        C[vis] = self.colour(P[vis])
        return C


def person_mask(d, erode=2):
    """ECON's person mask of the crop (u2net), shrunk so that edges do not pick up background."""
    m = (d["img_mask"][0].numpy() > 0.5).astype(np.uint8)
    return cv2.erode(m, np.ones((2 * erode + 1, 2 * erode + 1), np.uint8)).astype(bool)


def head_rotation(A, B):
    """Rotation R with R (a - mean A) ~ b - mean B (Kabsch)."""
    A, B = A - A.mean(0), B - B.mean(0)
    U, _, Vt = np.linalg.svd(B.T @ A)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def render_head(Vobj, tex, centre, head_R, half, yaw, dev):
    a = np.deg2rad(yaw)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ head_R.T
    V = (Vobj - centre) @ R.T / half
    p2f, _, bary = rasterize(V, tex.F, FACE_RES, dev)
    img = np.full((FACE_RES, FACE_RES, 3), 128.0)
    m = p2f >= 0
    img[m] = tex.at(p2f[m], bary[m])
    return img.clip(0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--econ", required=True, help="ECON output folder containing obj/ and cache/")
    ap.add_argument("--smplx", required=True, help="folder containing smplx/SMPLX_NEUTRAL.npz")
    ap.add_argument("--motion", required=True)
    ap.add_argument("--out", default="results/wild_identity.json")
    ap.add_argument("--renders", default=None, help="folder for the frontal head renders")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--methods", nargs="*", default=BASELINES + ["full", "full_clear"])
    ap.add_argument("--face_model", default=None, help="AuraFace glintr100.onnx (downloaded if omitted)")
    ap.add_argument("--embedding", choices=["auraface", "adaface"], default="auraface")
    ap.add_argument("--adaface_dir", default=None, help="CVLface adaface_ir101_webface4m folder (for --embedding adaface)")
    ap.add_argument("--lhm", default=None, help="folder with LHM's re-posed meshes (<name>.npz); adds the method 'lhm'")
    a = ap.parse_args()

    from torchvision.models import detection
    from lib.common.imutils import process_image

    if a.embedding == "adaface":
        assert a.adaface_dir, "--adaface_dir is required with --embedding adaface"
    elif a.face_model is None:
        from huggingface_hub import hf_hub_download
        a.face_model = hf_hub_download("fal/AuraFace-v1", "glintr100.onnx")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    faces = Faces(a.face_model, a.adaface_dir if a.embedding == "adaface" else None)
    detector = detection.maskrcnn_resnet50_fpn(weights=detection.MaskRCNN_ResNet50_FPN_V2_Weights).eval()
    if a.renders:
        os.makedirs(a.renders, exist_ok=True)
    obj = osp.join(a.econ, "obj")
    subjects, rows, gallery = [], [], {}
    for path in sorted(glob(osp.join(a.images, "*"))):
        name = osp.splitext(osp.basename(path))[0]
        if not osp.exists(osp.join(obj, f"{name}_0_full.obj")):
            continue
        try:
            with torch.no_grad():
                d = process_image(path, "pixie", True, RES, detector)
            u = d["uncrop_param"]
            Minv = (torch.inverse(u["M_square"][0]) @ torch.inverse(u["M_crop"][0])).numpy().astype(np.float64)
            image = d["img_raw"][0].permute(1, 2, 0).numpy().astype(np.float64)
            mask = person_mask(d)

            X, F, p = E.load_reconstruction(obj, name)
            m = E.model_for(p, a.smplx)
            src = E.source_body(m, p)
            s = float(p["scale"].reshape(-1)[0])
            to_obj = lambda V: (np.asarray(V, np.float64) + p["transl"].reshape(3)) * s * E.FLIP
            head = m.lbs_weights.numpy().argmax(1) == HEAD_JOINT
            half = HEAD_HALF * s

            # input face: head window of the fitted body, mapped to the original image
            H0 = to_obj(src.verts[head])
            c = H0.mean(0)
            cc = np.array([(c[0] + 1) * 0.5 * RES, (1 - c[1]) * 0.5 * RES, 1.0]) @ Minv.T
            r = half * 0.5 * RES * np.sqrt(abs(np.linalg.det(Minv[:2, :2])))
            M = cv2.getAffineTransform(np.float32([[cc[0] - r, cc[1] - r], [cc[0] + r, cc[1] - r], [cc[0] - r, cc[1] + r]]),
                                       np.float32([[0, 0], [FACE_RES, 0], [0, FACE_RES]]))
            ref_img = cv2.warpAffine(image.clip(0, 255).astype(np.uint8), M, (FACE_RES, FACE_RES),
                                     flags=cv2.INTER_AREA, borderValue=(128, 128, 128))
            ref = faces.embed(ref_img)
            subjects.append({"name": name, "input_face": ref is not None})
            if ref is None:
                print(name, "no face in the input image", flush=True)
                continue
            gallery[name] = ref
            if a.renders:
                cv2.imwrite(osp.join(a.renders, f"{name}_input.png"), ref_img[..., ::-1])

            W = m.lbs_weights.numpy()
            src_pose = B.full_pose_from_params(p).reshape(55, 3)
            rest = B.forward(m, p["betas"], torch.zeros(55, 3), expression=p["expression"]).joints
            cache = osp.join(a.econ, "cache", name)
            frames, poses = motion_poses(a.motion, a.frames)
            jobs = [("source", -1, X, X, F, src)]
            lhm = np.load(osp.join(a.lhm, f"{name}.npz")) if a.lhm and "lhm" in a.methods else None
            for i, (f, pose) in enumerate(zip(frames, poses)):
                pose = pose.clone()
                pose[0], pose[22:25] = src_pose[0], src_pose[22:25]
                tgt = B.forward(m, p["betas"], pose, expression=p["expression"])
                for k in a.methods:
                    if k == "lhm":
                        if lhm is not None:
                            jobs.append((k, int(f), lhm["src"].astype(np.float64),
                                         lhm[f"m{a.frames}"][i].astype(np.float64), lhm["faces"], tgt))
                        continue
                    if k in BASELINES:
                        if not osp.exists(osp.join(cache, "econ.pt")):
                            continue
                        J = None if k == "econ_avatar" else rest
                        Xs, F2 = E.avatarizer_repose(cache, src_pose, J)
                        Y, _ = E.avatarizer_repose(cache, pose, J)
                    elif k == AVH:
                        if not osp.exists(osp.join(cache, "econ.pt")):
                            continue
                        Va, Fa = E.head_hybrid(*E.avatarizer_repose(cache, src_pose, rest), X, F, src, W)
                        Y, F2, info = repose(Va, Fa, src, tgt, W, PRESETS["ours"])
                        Xs = info["X"]
                    else:
                        Y, F2, info = repose(X, F, src, tgt, W, PRESETS[k])
                        Xs = info["X"]
                    jobs.append((k, int(f), Xs, Y, F2, tgt))
            textures = {}
            for k, f, Xs, Y, F2, tgt in jobs:
                key = (k, len(Xs))
                if key not in textures:
                    textures[key] = Texture(to_obj(Xs), F2, image, Minv, dev, mask)
                H1 = to_obj(tgt.verts[head])
                Yo, R = to_obj(Y), head_rotation(H0, H1)
                for yaw in YAWS:
                    img = render_head(Yo, textures[key], H1.mean(0), R, half, yaw, dev)
                    e = faces.embed(img)
                    if k == "source" and yaw == 0 and e is not None:
                        gallery[name + "/render"] = e
                    rows.append({"name": name, "method": k, "frame": f, "yaw": yaw,
                                 "similarity": None if e is None else float(e @ ref)})
                    if a.renders and yaw == 0 and f in (-1, int(frames[0])):
                        cv2.imwrite(osp.join(a.renders, f"{name}_{k}_{f}.png"), img[..., ::-1])
            sims = [r["similarity"] for r in rows if r["name"] == name and r["similarity"] is not None]
            print(name, f"{len(sims)} faces, mean similarity {np.mean(sims) if sims else float('nan'):.3f}", flush=True)
        except Exception:
            print(name, "FAILED\n" + traceback.format_exc(), flush=True)
            subjects.append({"name": name, "error": traceback.format_exc().splitlines()[-1]})

    names = [n for n in gallery if "/" not in n and n + "/render" in gallery]
    impostor = [float(gallery[i + "/render"] @ gallery[j]) for i in names for j in names if i != j]
    genuine = [float(gallery[i + "/render"] @ gallery[i]) for i in names]
    with open(a.out, "w") as fh:
        json.dump({"subjects": subjects, "rows": rows, "genuine_source": genuine, "impostor_source": impostor}, fh)
    print(f"done: {len(names)} subjects, source genuine {np.mean(genuine):.3f}, impostor {np.mean(impostor):.3f}")


if __name__ == "__main__":
    main()

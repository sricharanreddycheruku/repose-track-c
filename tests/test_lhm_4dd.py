"""eval_lhm.py 4dd on a synthetic take: spheres stand in for the body, the scan and LHM's mesh."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("trimesh")
pytest.importorskip("igl")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import eval_lhm as el  # noqa: E402
import trimesh  # noqa: E402


def sphere(r, shift=0.0):
    m = trimesh.creation.icosphere(subdivisions=2, radius=r)
    return np.asarray(m.vertices) + np.array([shift, 0.0, 0.0]), np.asarray(m.faces)


def state(verts):
    rng = np.random.default_rng(0)
    return SimpleNamespace(verts=torch.as_tensor(verts, dtype=torch.float32),
                           joints=torch.as_tensor(rng.normal(scale=0.1, size=(55, 3)), dtype=torch.float32), faces=None)


def test_target_pose_keeps_root_and_head_from_source():
    src, pose = torch.zeros(55, 3), torch.ones(55, 3)
    src[0], src[22:25], src[25:] = 5.0, 6.0, 7.0
    with_hands = el.fourdd_target_pose(pose, True, src)
    assert (with_hands[0] == 5).all() and (with_hands[22:25] == 6).all() and (with_hands[25:] == 1).all()
    no_hands = el.fourdd_target_pose(pose, False, src)
    assert (no_hands[25:] == 7).all() and (no_hands[1:22] == 1).all()
    assert (pose == 1).all()        # the input is not modified


def test_eval_4dd_synthetic_take(tmp_path, monkeypatch):
    V0, F = sphere(0.3)
    shift = lambda frame: 0.1 * float(frame)
    monkeypatch.setattr(el.E, "load_params", lambda obj, name: {"betas": np.zeros(10), "expression": np.zeros(10)})
    monkeypatch.setattr(el.E, "model_for", lambda p, smplx: None)
    monkeypatch.setattr(el.E, "source_body", lambda m, p: state(V0))
    monkeypatch.setattr(el.B, "full_pose_from_params", lambda p: torch.zeros(165))
    monkeypatch.setattr(el.B, "forward", lambda m, betas, pose, expression=None: state(V0 + np.array([pose[1, 0].item(), 0, 0])))
    monkeypatch.setattr(el, "gt_pose", lambda seq, frame: (torch.cat([torch.zeros(1, 3), torch.full((1, 3), shift(frame)),
                                                                      torch.zeros(53, 3)]), False))
    monkeypatch.setattr(el, "gt_meshes", lambda seq, frame: (*sphere(0.31, shift(frame)), V0 + np.array([shift(frame), 0, 0])))
    monkeypatch.setattr(el, "scores", lambda *a, **k: {"penetration": 0.0})

    # LHM's mesh lives in another frame: scaled by 1.2 and moved; its own body undergoes the same change
    frame = lambda V: 1.2 * V + np.array([0.0, 0.5, 0.0])
    mesh, _ = sphere(0.31)
    targets = ["00005", "00010"]
    body_tgt = [frame(V0 + np.array([shift(f), 0, 0])) for f in targets]
    mesh_tgt = [frame(mesh + np.array([shift(f), 0, 0])) for f in targets]
    lhm = tmp_path / "lhm"
    lhm.mkdir()
    np.savez(lhm / "t0.npz", faces=F, src=frame(mesh), body_src=frame(V0), m_tgt=np.stack(mesh_tgt),
             body_tgt=np.stack(body_tgt), meta=np.array([10, len(mesh), len(F), 1.0, 2.0, 0.5]))
    pairs = tmp_path / "pairs.json"
    pairs.write_text(json.dumps([{"name": "t0", "subject": "s", "outfit": "Inner", "take": "Take1",
                                  "source": "00001", "targets": targets}]))
    out = tmp_path / "out"
    el.eval_4dd(SimpleNamespace(normals=False, pairs=str(pairs), out=str(out), lhm=str(lhm), econ="", smplx="", data="d"))
    res = json.load(open(out / "t0.json"))
    assert [r["frame"] for r in res["rows"]] == targets and all(r["method"] == "lhm" for r in res["rows"])
    assert res["frame_cm_src"] < 1e-3 and all(r["frame_cm"] < 1e-3 for r in res["rows"])
    assert res["reconstruction"]["chamfer"] < 2.0 and all(r["chamfer"] < 2.0 for r in res["rows"])
    assert res["lhm"]["total_s"] == 2.0

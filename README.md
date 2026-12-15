# repose: animation-ready clothed humans from a single image

Course project, Problem Statement 1, Track C. Report: [report/main.pdf](report/main.pdf) (5 pages). Supplement: [report/supplement.pdf](report/supplement.pdf).

**The problem.** ECON reconstructs a clothed person from one photo, but the mesh is frozen in the photo's pose. ECON's own
"avatarizer" makes it movable by copying each vertex's skinning weights from the nearest body vertex. In new poses this
tears loose clothing between the legs, stretches the surface where a hand touched the hip in the photo, and lets tight
clothing sink into the body at bent joints.

**What we do.** `repose` replaces the avatarizer and needs no training. It copies body weights only where the cloth is
close to the body and faces the same way, and fills in the rest smoothly. It cuts contacts that exist only in the photo's
pose, moves cloth near the body together with its anchor point on the body, pushes the remaining cloth out of the body,
and ends with a short cloth simulation.

**What we found.**
- In-the-wild photos (34 images, 16 poses each): cloth vertices inside the body drop from 22.7% with ECON's avatarizer
  to 0.02%. Every frame of every test set is under the brief's 1% target.
- CAPE: Chamfer distance to the scan drops from 2.14 to 1.36 cm against the avatarizer. Against the stronger variant,
  the avatarizer driven by the fitted body's joints, it is a tie (1.36 vs 1.38 cm, p = 0.07).
- 4D-DRESS: 1.46 vs 1.57 cm against that variant on 52 takes of 4 people, and 1.60 vs 1.68 cm on 28 further people
  scored once (lower for 26 of 28).
- Where the gain comes from: removing one part at a time credits most of it to pushing out cloth that ECON had already
  placed inside the body (57%), the fitted hands (20%) and the cloth stage (16%). That first step alone, added to the
  body-joint variant, ties our Chamfer on 4D-DRESS and is slightly better on CAPE; what we keep over it is lower cloth
  penetration and stretch.
- What is not solved: against the true scanned body, rather than the fitted one, 4.2% of the cloth area is still inside
  the body on 4D-DRESS and 11.7% on CAPE.

**How to check it.** Without a GPU, `bash scripts/reproduce_tables.sh` rebuilds every table from `results/` (quick start
below). The Kaggle notebook runs the whole pipeline on one image in 0.93 GPU-hours on one T4, with a peak of 12.0 GiB.

### Quick start: check the results without a GPU or licensed data

On Linux, macOS or WSL, Python 3.10 (versions pinned as in `env/constraints.txt`):
```bash
git clone https://github.com/sricharanreddycheruku/repose-track-c && cd repose-track-c
python3 -m venv .venv && . .venv/bin/activate
pip install numpy==1.23.5 scipy==1.10.1 matplotlib==3.7.5
bash scripts/reproduce_tables.sh      # rebuilds every table, statistical test and JSON-based figure from results/ (about 4 min)
git status --short                    # only float-level differences are expected
```
Newer scipy releases change some side-study p values in `results/tables/stats.json` and `stats_extra.md`; use the pinned versions to reproduce the committed files.

Unit tests (CPU; they need PyTorch and the packages below, not mediapipe):
```bash
pip install torch==1.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install smplx==0.1.28 trimesh==4.12.2 rtree==1.3.0 libigl==2.5.1 robust_laplacian==1.0.0 potpourri3d==1.3 scikit-image==0.21.0 pytest==8.3.5
python -m pytest -q tests                                  # without SMPL-X: 63 passed, 116 skipped (about 5 min)
SMPLX_DIR=<folder with smplx/> python -m pytest -q tests   # with the SMPL-X model files: all 179 tests run
```

Full pipeline on a GPU: [Setup](#setup) below, or the Kaggle notebook [notebooks/repose_kaggle.ipynb](notebooks/repose_kaggle.ipynb) (one image end to end, see [Kaggle notebook](#kaggle-notebook)).

### Compute (brief: at most 16 GB)

| Step | GPU | Peak memory | Time |
|---|---|---|---|
| ECON, Stage 1 | RTX 4060 Ti 16 GB | 11.3 GiB PyTorch, 12.4 GiB on the device | 53 s per image, plus 29 s body refinement |
| whole Track C notebook, one image | one Kaggle T4 (session "GPU T4 x2"; the notebook uses one) | ECON 11.3 GiB PyTorch, 12.0 GiB on the device | 0.93 GPU-hours (2026-12-15: Stage 1 0.12 h, animation 0.08 h, evaluation 0.22 h, the rest setup and tests; [results/kaggle/RUNS.md](results/kaggle/RUNS.md)) |
| Track C re-posing | CPU; cloth stage on the GPU | 0.04 GiB (earlier 15-iteration cloth stage; the probe script is not in the repository, so this is not reproducible from it) | 4.7 s per frame |

### Data and licences

No model weights, meshes of people, or licensed scans are in this repository. SMPL-X, ECON, PIXIE, CAPE and 4D-DRESS need their own (free, non-commercial)
registration; 4D-DRESS may not be redistributed and is never used with a face recogniser here.

The code in this repository (`repose/`, `scripts/`, `tests/`, `env/`, `notebooks/`) is under the MIT licence ([LICENSE](LICENSE)).
The licence covers our code only, not the third-party code, models and data below.

### Third-party code, models and data

None of these are redistributed here; each is downloaded from its source under its own licence.

| Component | Used for | Licence |
|---|---|---|
| ECON (code and model files) | Stage 1 reconstruction, the baseline avatarizer; `configs/*.yaml` are adapted ECON configs | MPI licence, non-commercial research only |
| SMPL-X | body model | MPI licence, non-commercial research only |
| PIXIE | ECON's own body fit (ablation) | MPI licence, non-commercial research only |
| Multi-HMR (code and checkpoint) | body estimate for Stage 1 | CC BY-NC-SA 4.0, non-commercial |
| LHM | comparison method | Apache-2.0 |
| AuraFace (`fal/AuraFace-v1`) | face similarity in the identity evaluation | Apache-2.0 |
| CAPE | benchmark scans | MPI dataset licence, non-commercial research only |
| 4D-DRESS | benchmark scans | ETH dataset licence, non-commercial research only, no redistribution |

`tests/data/ours_fixture.npz` is our method's output on the zero-shape SMPL-X body used in the tests, not a scan of a person.

---

# Track C: re-posing

A single image is reconstructed with ECON (Stage 1), and
the clothed mesh is then turned into an avatar that can be driven by any SMPL-X pose (Stage 2).
ECON ships its own avatarizer for this; `repose` replaces it with a re-posing pipeline that keeps
loose clothing intact, limits how far cloth is pushed into the body and does not tear surfaces apart where
limbs touch the torso in the input image. In Stage 1, ECON reconstructs from a body that fits the
reconstruction: Multi-HMR's SMPL-X estimate refined to ECON's silhouette, 2D joints and normals
(ECON's own PIXIE fit is kept as an ablation in `results/pixie_fit/`).

Code: https://github.com/sricharanreddycheruku/repose-track-c

## Headline results

`ours`, the default (full method, source penetration removed except on the face, ECON's hands replaced by the fitted body hands, 3 smoothing iterations on the input mesh with the head kept, cloth stage with edge-midpoint contacts and 30 iterations; long sequences instead use the motion preset `ours_ab3_f5`, described under Long motions)
against the stronger baseline, ECON's avatarizer driven by body joints. Diff. is ours minus the
baseline, with a per-source (sequence or take) cluster bootstrap 95% CI and Wilcoxon p value; 4D-DRESS rests on 52 takes of 4 people and the motion set on 12 sources (smallest possible p 4.9e-4)
(`results/tables/stats.md`; decomposition and ablation tests in `results/tables/stats_extra.md`).
A difference counts as lower or higher only with p < 0.05 and a CI that excludes 0; otherwise it is a tie.
Ours and Baseline are means of per-source means, so they can differ slightly from the pooled means
in the tables below (face similarity 0.860 against 0.879 per subject here, 0.855 against 0.868 pooled
in the tables).

| Set | Metric | Ours | Baseline | Diff. [95% CI] | p |
|---|---|---|---|---|---|
| CAPE (29 sequences, 116 pairs) | Chamfer (cm) | 1.359 | 1.376 | -0.018 [-0.032, -0.003] | 0.07 (tie) |
| CAPE | Chamfer near joints (cm) | 1.410 | 1.452 | -0.041 [-0.057, -0.027] | 1e-5 |
| CAPE | Vertex pen. (%) | 0.124 | 2.068 | -1.94 [-2.20, -1.71] | 4e-9 |
| CAPE, both from the avatarizer's source mesh (20 refinement iterations) | Chamfer (cm) | 1.338 | 1.376 | -0.038 [-0.055, -0.023] | 4e-8 |
| 4D-DRESS (52 takes, 208 pairs) | Chamfer (cm) | 1.464 | 1.572 | -0.107 [-0.132, -0.085] | 4e-10 |
| 4D-DRESS | Vertex pen. (%) | 0.083 | 8.070 | -7.99 [-8.75, -7.29] | 4e-10 |
| 4D-DRESS scans, true body (vs kNN + LBS) | Chamfer (cm) | 0.986 | 1.038 | -0.052 [-0.073, -0.029] | 2e-3 |
| In the wild (34 images x 16 frames) | Vertex pen. (%) | 0.440 | 8.317 | -7.88 [-9.17, -6.61] | 1e-10 |
| In the wild | New pen. (%) | 0.412 | 2.320 | -1.91 [-2.48, -1.40] | 3e-10 |
| In the wild | Face similarity | 0.860 | 0.879 | -0.019 [-0.060, -0.001] | 0.07 (tie) |

Against ECON's released avatarizer, in-the-wild vertex penetration falls from 22.4% to 0.44% and
cloth-vertex penetration (the target's measure) from 22.7% to 0.021% (every frame of every set below 1%), and
CAPE Chamfer from 2.14 to 1.36 cm. On CAPE the Chamfer difference to the body-joint variant is a tie (p 0.07), not a win. Every table, the significance tests and the JSON-only figures are
rebuilt from `results/` without a GPU or any dataset:

```bash
bash scripts/reproduce_tables.sh
```
Tables 2, 4 and 5 of the report are typed in from these generated files.

Determinism: the re-posing stage has no random parts. Surface samples of the metrics, the ICP
subsampling of the 4D-DRESS protocol and the bootstrap of the tests use seed 0. ECON, Multi-HMR and
the body refinement run on the GPU with PyTorch's default (non-deterministic) kernels, so Stage 1
outputs are not guaranteed to be bit-identical between runs.

### 4D-DRESS by person

Per-person view of the 52-take result above (`scripts/by_person.py`, `results/tables/4ddress_by_person.md`): targets averaged within each take,
then takes within a person. The All row gives each take equal weight. The difference is baseline minus ours, so a positive value means ours is better.

| Person | Takes | Chamfer bodyJ | Chamfer ours | Chamfer diff | Near-joint bodyJ | Near-joint ours | Near-joint diff | Vtx pen bodyJ | Vtx pen ours | Vtx pen diff | Chamfer gain [95% CI] | p | Improve/tie/worsen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00122 | 11 | 1.64 | 1.48 | +0.16 | 1.39 | 1.05 | +0.34 | 7.87 | 0.02 | +7.85 | +0.162 [+0.097, +0.240] | 9.8e-04 | 11/0/0 |
| 00123 | 12 | 1.17 | 1.04 | +0.13 | 1.08 | 0.93 | +0.15 | 5.95 | 0.18 | +5.77 | +0.126 [+0.094, +0.165] | 4.9e-04 | 12/0/0 |
| 00134 | 15 | 1.64 | 1.54 | +0.10 | 1.41 | 1.23 | +0.18 | 11.25 | 0.04 | +11.21 | +0.102 [+0.066, +0.144] | 6.1e-05 | 15/0/0 |
| 00190 | 14 | 1.79 | 1.74 | +0.05 | 1.38 | 1.24 | +0.14 | 6.64 | 0.10 | +6.54 | +0.054 [+0.033, +0.079] | 1.2e-04 | 14/0/0 |
| All | 52 | 1.57 | 1.46 | +0.11 | 1.32 | 1.12 | +0.20 | 8.07 | 0.08 | +7.99 | +0.107 [+0.068, +0.155] | 3.5e-10 | 52/0/0 |

Chamfer and near-joint in cm, vertex penetration in %; targets averaged within each take, then takes within a person. diff = bodyJ - ours (positive: ours better). Tie: |Chamfer diff| < 0.005 cm. CI: bootstrap over the person's takes; All: people resampled, then takes within them (10000 draws). p: two-sided Wilcoxon over takes.

Mean Chamfer gain over all takes +0.107 cm; leave-one-person-out gain: without 00122: +0.093; without 00123: +0.102; without 00134: +0.110; without 00190: +0.127 cm.

Ours has a lower Chamfer in all 4 people (all 52 takes improve, none tie or worsen) and the gain stays between +0.093 and +0.127 cm when any one person is left out;
the Chamfer gain is smallest for 00190 (+0.05 cm), and the large vertex-penetration gain holds for every person.

### Ablation and penetration against ECON

Round 17 (`docs/rounds.md`, tests fixed before the runs; nothing adopted): `scripts/ablation.py` writes
`results/tables/ablation_loo.md` (+ `ablation_loo_pen.tex`), `ablation_chain` and `cloth_pen_vs_econ` (.md/.tex) and `ablation.json`. Each `loo_*` preset in
`repose/pipeline.py` removes one component from `ours`.

Leave one out:

| Removed | 4DD Chamfer | Diff [95% CI] | p (Holm) | Share of gain | Near-joint diff | 4DD cloth pen. diff | CAPE Chamfer diff | Wild cloth pen. diff |
|---|---|---|---|---|---|---|---|---|
| Ours (nothing removed) | 1.465 | - | - | - | - | - | - | - |
| kNN weights (no gating, inpainting, contact cut) | 1.475 | +0.010 [-0.001, +0.021] | 8.4e-02 | +10% | -0.003 [-0.007, +0.002] | -0.05 [-0.10, -0.01] | +0.010 [+0.006, +0.020] | -0.10 [-0.34, +0.09] |
| no contact handling | 1.472 | +0.008 [-0.004, +0.019] | 2.1e-01 | +7% | -0.001 [-0.007, +0.006] | -0.05 [-0.10, -0.02] | +0.011 [+0.006, +0.025] | -0.16 [-0.40, +0.06] |
| no body-anchored transport | 1.463 | -0.001 [-0.009, +0.007] | 1.0e+00 | -1% | -0.007 [-0.013, +0.000] | +0.02 [-0.01, +0.07] | +0.004 [-0.003, +0.009] | -0.06 [-0.21, +0.05] |
| no penetration refinement | 1.467 | +0.003 [-0.000, +0.006] | 1.7e-01 | +3% | +0.002 [-0.004, +0.009] | +0.02 [-0.06, +0.12] | -0.001 [-0.004, +0.002] | -0.07 [-0.17, +0.03] |
| source penetration kept | 1.526 | +0.061 [+0.024, +0.124] | 5.9e-09 | +57% | +0.100 [+0.040, +0.192] | +7.74 [+4.81, +10.69] | +0.008 [-0.002, +0.016] | +6.44 [+5.47, +7.44] |
| no cloth stage | 1.482 | +0.017 [+0.000, +0.040] | 2.1e-04 | +16% | +0.046 [+0.022, +0.083] | +0.81 [+0.62, +1.09] | +0.018 [+0.011, +0.029] | +1.62 [+1.25, +2.08] |
| cloth stage without midpoint contacts (15 it.) | 1.475 | +0.011 [+0.004, +0.021] | 4.2e-06 | +10% | +0.027 [+0.012, +0.051] | +0.49 [+0.26, +0.75] | +0.008 [+0.005, +0.012] | +1.33 [+0.96, +1.75] |
| 20 refinement iterations (not 40) | 1.465 | +0.000 [-0.001, +0.002] | 5.0e-01 | +0% | +0.000 [-0.003, +0.003] | +0.02 [+0.01, +0.05] | +0.001 [-0.002, +0.002] | -0.00 [-0.03, +0.02] |
| reconstructed hands (no fitted hands) | 1.486 | +0.022 [+0.010, +0.039] | 3.9e-06 | +20% | +0.044 [+0.017, +0.084] | +0.00 [-0.01, +0.02] | +0.019 [+0.004, +0.044] | +0.10 [+0.02, +0.20] |
| no input smoothing | 1.465 | +0.000 [-0.002, +0.003] | 1.0e+00 | +0% | +0.001 [-0.002, +0.005] | +0.02 [-0.01, +0.08] | +0.001 [-0.000, +0.003] | -0.02 [-0.16, +0.08] |

Each row removes one component from ours; diff = row - ours over units (cm or points; positive: removing it hurts). 4D-DRESS 52 takes x 4 targets, CAPE 29 sequences x 4, wild 34 subjects x 4 frames. 95% CI: people resampled, then units within them. Share of gain: diff / (body-joint avatarizer - ours) on 4D-DRESS Chamfer (+0.107 cm). Holm over the ten 4D-DRESS Chamfer rows.

Adding components in order:

| Method | Chamfer | Step diff [95% CI] | Near-joint | Cloth pen. (%) |
|---|---|---|---|---|
| ECON avatarizer, body joints | 1.572 | - | 1.319 | 11.36 |
| kNN weights + LBS | 1.615 | +0.043 [-0.017, +0.151] | 1.303 | 11.10 |
| + gating and inpainting | 1.582 | -0.033 [-0.070, -0.013] | 1.308 | 11.27 |
| + body-anchored transport | 1.575 | -0.007 [-0.022, +0.005] | 1.292 | 8.65 |
| + penetration refinement | 1.572 | -0.003 [-0.005, -0.000] | 1.287 | 8.48 |
| + contact handling | 1.564 | -0.008 [-0.020, +0.002] | 1.300 | 8.87 |
| + source penetration removed (head kept) | 1.506 | -0.059 [-0.115, -0.023] | 1.215 | 1.13 |
| + cloth stage (15 it.) | 1.497 | -0.009 [-0.028, +0.008] | 1.196 | 0.73 |
| + midpoint contacts, 40 it., hands, smoothing (ours) | 1.465 | -0.032 [-0.055, -0.017] | 1.121 | 0.23 |

4D-DRESS, 52 takes; step diff = row - previous row (cm).

Cloth penetration against both ECON baselines:

| Set | Method | Baseline cloth pen. (%) | Ours (%) | Diff [95% CI] | p | Ours frames < 1% (%) |
|---|---|---|---|---|---|---|
| In the wild, 16 frames | ECON avatarizer (released) | 21.69 | 0.52 | -21.17 [-23.15, -19.05] | 1.2e-10 | 85.1 |
| In the wild, 16 frames | ECON avatarizer, body joints | 10.41 | 0.52 | -9.89 [-11.45, -8.35] | 1.2e-10 | 85.1 |
| In the wild, 16 frames | body joints + clear step | 2.50 | 0.52 | -1.98 [-2.79, -1.29] | 7.7e-07 | 85.1 |
| In the wild, 40 frames | ECON avatarizer (released) | 21.59 | 0.49 | -21.09 [-23.03, -19.02] | 1.2e-10 | 88.0 |
| In the wild, 40 frames | ECON avatarizer, body joints | 10.24 | 0.49 | -9.75 [-11.25, -8.27] | 1.2e-10 | 88.0 |
| In the wild, 40 frames | body joints + clear step | 2.48 | 0.49 | -1.98 [-2.74, -1.31] | 1.2e-07 | 88.0 |
| CAPE | ECON avatarizer (released) | 20.67 | 0.25 | -20.42 [-24.24, -16.74] | 3.7e-09 | 98.3 |
| CAPE | ECON avatarizer, body joints | 3.80 | 0.25 | -3.55 [-4.24, -2.91] | 3.7e-09 | 98.3 |
| CAPE | body joints + clear step | 1.24 | 0.25 | -0.99 [-1.22, -0.72] | 3.7e-09 | 98.3 |
| 4D-DRESS | ECON avatarizer (released) | 26.46 | 0.23 | -26.23 [-27.68, -24.54] | 3.5e-10 | 97.1 |
| 4D-DRESS | ECON avatarizer, body joints | 11.36 | 0.23 | -11.13 [-13.33, -8.92] | 3.5e-10 | 97.1 |
| 4D-DRESS | body joints + clear step | 1.59 | 0.23 | -1.37 [-1.79, -1.02] | 3.5e-10 | 97.1 |

Each method defines its cloth mask from its own skinning weights. A face counts as cloth if at most one vertex has its strongest weight on the head, neck or hands. These are not garment labels.
Cloth-area penetration is the share of cloth area more than 2 mm inside the target body. It drops a penetrating sample from both counts if its closest body point, probed 3 mm along the outward face normal, is still inside the body. Diff = ours - baseline.
New penetration counts surface samples more than 2 mm inside the target body and more than 2 mm deeper than at the same point on the source.

Cloth-vertex penetration, the target's measure, against the same baselines (Round 30 rescoring, `results/r30/`, `python scripts/cloth_vtx.py`):

| Set | Method | Baseline cloth-vertex pen. (%) | Ours (%) | Diff [95% CI] | p | Ours frames < 1% (%) |
|---|---|---|---|---|---|---|
| In the wild, 16 frames | ECON avatarizer (released) | 22.68 | 0.021 | -22.66 [-24.88, -20.21] | 1.2e-10 | 100.0 |
| In the wild, 16 frames | ECON avatarizer, body joints | 8.36 | 0.021 | -8.34 [-9.84, -6.95] | 1.2e-10 | 100.0 |
| In the wild, 16 frames | body joints + clear step | 0.55 | 0.021 | -0.52 [-0.59, -0.46] | 1.2e-10 | 100.0 |
| CAPE | ECON avatarizer (released) | 21.16 | 0.026 | -21.13 [-26.26, -16.45] | 3.7e-09 | 100.0 |
| CAPE | ECON avatarizer, body joints | 2.15 | 0.026 | -2.12 [-2.64, -1.74] | 3.7e-09 | 100.0 |
| CAPE | body joints + clear step | 0.35 | 0.026 | -0.33 [-0.43, -0.23] | 3.7e-09 | 100.0 |
| 4D-DRESS, 52 takes | ECON avatarizer (released) | 26.59 | 0.019 | -26.57 [-29.74, -23.87] | 3.5e-10 | 100.0 |
| 4D-DRESS, 52 takes | ECON avatarizer, body joints | 8.91 | 0.019 | -8.89 [-11.68, -6.48] | 3.5e-10 | 100.0 |
| 4D-DRESS, 52 takes | body joints + clear step | 0.38 | 0.019 | -0.36 [-0.46, -0.28] | 3.5e-10 | 100.0 |
| 4D-DRESS, 28 further people | ECON avatarizer (released) | 23.03 | 0.007 | -23.02 [-25.25, -20.76] | 6.0e-20 | 100.0 |
| 4D-DRESS, 28 further people | ECON avatarizer, body joints | 4.04 | 0.007 | -4.04 [-4.88, -3.27] | 6.0e-20 | 100.0 |
| 4D-DRESS, 28 further people | body joints + clear step | 0.37 | 0.007 | -0.37 [-0.42, -0.31] | 6.0e-20 | 100.0 |

Cloth-vertex penetration is the share of vertices with their strongest weight outside the head, neck and hands that are more than 2 mm inside the target body. It uses neither the face mask, the outward probe, nor the source-depth test. The table uses per-source means, diff = ours - baseline, a two-level bootstrap and Wilcoxon tests.

### Penetration into the ground-truth body

Ours clears the fitted target body, so a low rate against that body is partly by construction. For portable evaluation against the ground-truth body, run the `eval` subcommand of `scripts/eval_cape.py` or `scripts/eval_4ddress.py` with `--gt_pen --methods ours econ_avatar econ_avatar_bodyJ econ_avatar_bodyJ_clear`. The ground-truth body is used only for scoring. `scripts/run_r29.sh` and `scripts/collect_r29.sh` are optional helpers for our lab machines, with a fixed folder layout and host names. Grading can use the portable commands. `scripts/gt_pen_table.py` builds the table:

| Set | Method | Units | GT pen. (%) | GT cloth pen. (%) | GT vtx pen. (%) | Ours - method, area [95% CI] | p | Ours - method, cloth [95% CI] | p |
|---|---|---|---|---|---|---|---|---|---|
| CAPE | Ours | 29 | 13.05 | 11.67 | 12.12 | - | - | - | - |
| CAPE | ECON avatarizer (released) | 29 | 25.54 | 24.99 | 25.31 | -12.49 [-13.93, -10.82] | 3.7e-09 | -13.32 [-14.80, -11.52] | 3.7e-09 |
| CAPE | ECON avatarizer, body joints | 29 | 15.33 | 13.92 | 12.77 | -2.28 [-2.93, -1.71] | 3.7e-09 | -2.25 [-3.03, -1.59] | 7.5e-09 |
| CAPE | body joints + clear step | 29 | 13.32 | 11.92 | 11.67 | -0.27 [-0.47, -0.01] | 1.6e-02 | -0.25 [-0.47, -0.01] | 4.1e-02 |
| CAPE | Ground-truth clothed mesh (reference) | 29 | 20.86 | - | 20.91 | -7.81 [-11.97, -4.72] | 1.1e-08 | - | - |
| CAPE, 6 new people | Ours | 46 | 11.45 | 9.89 | 10.61 | - | - | - | - |
| CAPE, 6 new people | ECON avatarizer (released) | 46 | 18.32 | 16.76 | 16.08 | -6.87 [-8.21, -5.28] | 5.7e-14 | -6.87 [-8.33, -5.07] | 5.4e-13 |
| CAPE, 6 new people | ECON avatarizer, body joints | 46 | 14.47 | 12.80 | 11.98 | -3.02 [-3.45, -2.55] | 2.8e-14 | -2.91 [-3.39, -2.41] | 2.8e-14 |
| CAPE, 6 new people | body joints + clear step | 46 | 12.45 | 10.85 | 10.80 | -1.00 [-1.42, -0.63] | 5.9e-12 | -0.96 [-1.38, -0.59] | 1.4e-10 |
| CAPE, 6 new people | Ground-truth clothed mesh (reference) | 46 | 17.95 | - | 21.91 | -6.50 [-10.01, -3.29] | 4.9e-11 | - | - |
| 4D-DRESS | Ours | 52 | 4.69 | 4.17 | 4.06 | - | - | - | - |
| 4D-DRESS | ECON avatarizer (released) | 52 | 20.32 | 20.52 | 20.15 | -15.62 [-18.44, -13.26] | 3.5e-10 | -16.35 [-19.60, -13.56] | 3.5e-10 |
| 4D-DRESS | ECON avatarizer, body joints | 52 | 10.01 | 9.85 | 7.27 | -5.32 [-7.06, -3.63] | 3.5e-10 | -5.68 [-7.77, -3.77] | 3.5e-10 |
| 4D-DRESS | body joints + clear step | 52 | 5.11 | 4.59 | 3.60 | -0.42 [-0.75, -0.18] | 2.8e-05 | -0.42 [-0.77, -0.19] | 4.2e-05 |
| 4D-DRESS | Ground-truth clothed mesh (reference) | 52 | 3.81 | - | 7.00 | +0.88 [-1.65, +3.35] | 5.6e-02 | - | - |
| 4D-DRESS, 28 further people | Ours | 111 | 4.43 | 3.64 | 3.76 | - | - | - | - |
| 4D-DRESS, 28 further people | ECON avatarizer (released) | 111 | 16.35 | 15.65 | 15.93 | -11.93 [-13.40, -10.53] | 6.0e-20 | -12.02 [-13.58, -10.51] | 6.0e-20 |
| 4D-DRESS, 28 further people | ECON avatarizer, body joints | 111 | 7.05 | 6.30 | 4.44 | -2.63 [-3.00, -2.26] | 6.2e-20 | -2.66 [-3.02, -2.29] | 6.2e-20 |
| 4D-DRESS, 28 further people | body joints + clear step | 111 | 4.79 | 4.09 | 3.14 | -0.37 [-0.56, -0.19] | 2.0e-07 | -0.45 [-0.64, -0.27] | 2.7e-09 |
| 4D-DRESS, 28 further people | Ground-truth clothed mesh (reference) | 111 | 5.65 | - | 8.08 | -1.23 [-3.72, +0.33] | 1.8e-01 | - | - |

Penetration into the ground-truth body of each target frame: share of surface area (cloth area for the cloth column, vertices for the vertex column) more than 2 mm inside it. Units: CAPE sequences, 4D-DRESS takes; the reference row is the ground-truth clothed mesh against its own body (no cloth column: no skin weights). Diff = ours - method per unit; CI: people resampled, then units within them (10000 draws); p: two-sided Wilcoxon over units.

Cloth penetration stays below both ECON variants on every set. Against the body-joint variant with our clear step the cloth rate is
lower on every set, but the vertex rate is higher except on the 6 new CAPE people.

### CAPE with 6 more people

The 29-sequence CAPE result above covers 4 people. The unchanged default was also run on 6 more (46 sequences, 184 pairs,
`results/cape_pairs_ext.json`; up to 8 evenly spaced sequences each, people fixed by the data at hand before any was scored):

| People | Metric | Ours | Baseline | Baseline value | Diff [95% CI] | p |
|---|---|---|---|---|---|---|
| 6 new | Chamfer (cm) | 1.543 | body joints | 1.559 | -0.016 [-0.030, -0.003] | 2.2e-02 |
| 6 new | Chamfer (cm) | 1.543 | body joints + clear step | 1.522 | +0.021 [+0.005, +0.036] | 1.1e-06 |
| 6 new | Cloth pen. (%) | 0.27 | body joints | 3.99 | -3.71 [-4.28, -3.15] | 2.8e-14 |
| All 10 | Chamfer (cm) | 1.472 | body joints | 1.488 | -0.016 [-0.029, -0.003] | 2.9e-03 |
| All 10 | Chamfer (cm) | 1.472 | body joints + clear step | 1.454 | +0.018 [+0.007, +0.029] | 2.7e-09 |
| All 10 | Cloth pen. (%) | 0.26 | body joints | 3.91 | -3.65 [-4.09, -3.22] | 5.3e-14 |

Table: `python scripts/cape10_table.py --results results/r29 --out results/tables` (`results/tables/cape10_chamfer.md`, also run by `scripts/reproduce_tables.sh`).
By person: `python scripts/by_person.py --cape --results results/r29 --dirs cape cape_ext --n 75 --prefix cape10_by_person`
(`results/tables/cape10_by_person.md`). Ours is better for 9 of 10 people; the mean gain is small.

### Round 18: stronger baseline, confirmatory set, failed dev candidates

Rules in `docs/rounds.md` (Round 18), fixed before the runs. `econ_avatar_bodyJ_clear` is the body-joint avatarizer followed by our
source-penetration step (`econ_io.clear_penetration`); `scripts/rule_a.py` compares it with ours (`results/r18_rule_a.json`):

| Set | Metric | Ours | Body joints + clear step | Diff [95% CI] | p |
|---|---|---|---|---|---|
| 4D-DRESS | Chamfer (cm) | 1.465 | 1.481 | -0.016 [-0.034, +0.001] | 5.8e-03 (Holm 5.8e-03) |
| 4D-DRESS | P2S (cm) | 1.525 | 1.536 | -0.011 [-0.062, +0.025] | 5.3e-01 |
| 4D-DRESS | Normal | 0.0948 | 0.0957 | -0.0010 [-0.0033, +0.0025] | 1.7e-03 |
| 4D-DRESS | Cloth pen. (%) | 0.23 | 1.59 | -1.37 [-1.78, -1.02] | 3.5e-10 |
| 4D-DRESS | Vtx pen. (%) | 0.08 | 0.47 | -0.39 [-0.50, -0.30] | 3.5e-10 |
| 4D-DRESS | Stretch (%) | 7.22 | 9.52 | -2.30 [-3.07, -1.12] | 4.2e-08 |
| 4D-DRESS | Volume change (%) | 3.94 | 5.03 | -1.10 [-1.75, -0.07] | 4.2e-06 |
| CAPE | Chamfer (cm) | 1.359 | 1.346 | +0.013 [+0.006, +0.018] | 1.2e-05 (Holm 2.4e-05) |
| CAPE | P2S (cm) | 1.303 | 1.284 | +0.019 [+0.006, +0.028] | 4.1e-05 |
| CAPE | Normal | 0.0743 | 0.0764 | -0.0021 [-0.0032, -0.0013] | 9.3e-08 |
| CAPE | Cloth pen. (%) | 0.25 | 1.24 | -0.99 [-1.22, -0.72] | 3.7e-09 |
| CAPE | Vtx pen. (%) | 0.12 | 0.51 | -0.39 [-0.46, -0.31] | 3.7e-09 |
| CAPE | Stretch (%) | 5.49 | 8.02 | -2.53 [-3.58, -1.83] | 5.1e-07 |
| CAPE | Volume change (%) | 1.11 | 1.05 | +0.05 [-0.09, +0.24] | 9.8e-01 |
| Wild, 16 frames | Cloth pen. (%) | 0.52 | 2.50 | -1.98 [-2.78, -1.28] | 7.7e-07 |
| Wild, 16 frames | Vtx pen. (%) | 0.44 | 1.10 | -0.66 [-0.75, -0.57] | 1.2e-10 |
| Wild, 16 frames | Stretch (%) | 10.16 | 10.86 | -0.70 [-1.70, +0.53] | 2.3e-02 |
| Wild, 16 frames | Volume change (%) | 4.28 | 3.94 | +0.34 [-0.55, +1.43] | 4.4e-01 |
| Wild, 40 frames | Cloth pen. (%) | 0.49 | 2.48 | -1.98 [-2.75, -1.33] | 1.2e-07 |
| Wild, 40 frames | Vtx pen. (%) | 0.48 | 1.29 | -0.81 [-0.90, -0.71] | 1.2e-10 |
| Wild, 40 frames | Stretch (%) | 10.72 | 11.44 | -0.72 [-1.85, +0.65] | 2.9e-02 |
| Wild, 40 frames | Volume change (%) | 4.49 | 3.88 | +0.61 [-0.31, +1.68] | 8.9e-01 |

Per take (4D-DRESS), sequence (CAPE) or subject (wild); diff = ours - baseline; 4D-DRESS interval resamples people, then takes. The 4D-DRESS development set had only four subjects.

The clear step alone takes the body-joint variant from 1.572 to 1.481 cm on 4D-DRESS, most of our gain over it. Against this stronger
baseline ours is lower on 4D-DRESS Chamfer by 0.016 cm (Holm p 0.006, but the interval touches zero), worse on CAPE Chamfer and P2S (better on
CAPE normal), and lower in cloth and vertex penetration on every set and in stretch on CAPE and 4D-DRESS; wild stretch and volume
change do not differ significantly.
Confirmatory 4D-DRESS set (28 subjects never used to develop or select the re-posing default before this run; another part of the project, on the coat as its own layer, had used coat images of at least seven of them; `scripts/prep_4ddress_bench.py`, rule fixed before the run, run once; later candidates, Rounds 19+, used 14 of them for development, none was adopted, so the default evaluated here is unchanged): ours against the
body-joint variant 1.600 against 1.682 cm Chamfer, diff -0.082 cm [-0.178, -0.037], p 1.3e-6, lower for 26 of 28 subjects (111 takes, none
dropped; `scripts/rule_b.py`, `results/r18_rule_b.json`). Against the variant with the clear step it is a tie (1.600 against 1.637 cm, p 0.14)
with far less cloth inside the body (0.30 against 1.57%, lower for all 28).
Development-only candidates for wild full-surface penetration below 1% (`ours_e1kx`, `ours_e1kxb`, `ours_e1kb`) and for CAPE Chamfer
below the body-joint variant (`ours_avh`) failed their dev gates; they stay in `PRESETS`, off by default, and were never run on test sets.

## Method in one paragraph

Every vertex of the clothed mesh gets skinning weights from the fitted SMPL-X body, but only where
the body is a reliable guide: vertices that are close to the body and whose normal agrees with
the body normal take the body's weights at their closest surface point, all others get weights by
harmonic inpainting over the clothed surface (a Laplace problem with the reliable vertices as
boundary conditions). Contacts that only exist in the input pose (an arm resting on the torso,
hands on the hips) are detected on the rest-pose body; the faces that bridge the two body parts
are cut and the holes are closed per part, so a later pose can separate them. The mesh is posed
with linear blend skinning (the model the SMPL-X weights are trained for), near-body vertices follow the body surface they are anchored to
(barycentric transport with a smooth falloff), and a final Laplacian-regularised step removes
any penetration into the target body that re-posing introduced. A cloth stage relaxes
the result with a quasi-static projective-dynamics solve (stretch, bending, a gated attachment to
the posed result and body collision), which removes most of the stretch that skinning leaves in
loose cloth. The default also smooths the input body part with 3 Humphrey iterations (the head is kept as reconstructed) and replaces ECON's hands by the fitted SMPL-X hands; its cloth stage uses edge-midpoint contacts and 30 iterations. The side studies keep 20 refinement iterations, and the motion preset `ours_ab3_f5` is built on the earlier base `ours_i20`, not on the default: 20 refinement and 15 cloth iterations, vertex contacts, reconstructed hands, no smoothing. Over a motion, a temporal term pulls each frame towards a prediction from the previous
frame: its cloth carried in the body-anchored frame near the body, blended with its skinned offset
(rotated with the skinning) further away (the motion preset). The report (`report/`) gives the full formulation.

## Setup

Tested on Linux with one NVIDIA GeForce RTX 4060 Ti (16 GB) and on a Kaggle T4, PyTorch built for CUDA 11.6, conda.

1. Register for the licensed models and data (free for research):
   SMPL-X (smpl-x.is.tue.mpg.de), ICON/ECON (icon.is.tue.mpg.de), PIXIE (pixie.is.tue.mpg.de),
   and, for the benchmark, CAPE (cape.is.tue.mpg.de).
2. Get ECON at the commit used here and its model files:
   ```bash
   git clone https://github.com/YuliangXiu/ECON.git ~/3dcv/ECON
   cd ~/3dcv/ECON && git checkout d8f4e8b7171e30868acd94a1d1f6fcc1238e3e32
   bash fetch_data.sh          # asks for the ICON/SMPL-X/PIXIE credentials
   ```
3. Build the environment (conda env `econ`, Python 3.10 by default, PyTorch 1.13, PyTorch3D 0.7.2, mediapipe 0.10.15).
   This default was built from scratch on 2026-12-14 (RTX 4060 Ti) and 2026-12-15 (Kaggle T4), see
   [results/kaggle/RUNS.md](results/kaggle/RUNS.md). The reported results were produced in the Python 3.8 environment
   (`ECON_PY=3.8`, pins in `env/constraints.txt`), which needs mediapipe 0.10.11; the PyPI index no longer lists that
   version, so `env/setup_econ.sh` installs the original wheel by URL and checksum (built on Kaggle on 2026-12-15). The offline check and the tests do not need mediapipe.
   ```bash
   git clone https://github.com/sricharanreddycheruku/repose-track-c && cd repose-track-c
   ECON_DIR=~/3dcv/ECON bash env/setup_econ.sh
   conda activate econ
   SMPLX_DIR=~/3dcv/ECON/data/smpl_related/models python -m pytest -q tests      # 179 tests, CPU only; one golden-output test
   # (tests/test_speed.py::test_default_preset_output_unchanged, tolerance 5e-5 m) can fail: one point of 18,920 can differ by 0.44 mm depending on the CPU and thread count
   ```
4. Set up Multi-HMR in the `econ` environment. These commands replace the Multi-HMR checkout and DINOv2 cache entry. DINOv2 follows its main branch, and the `sed` command makes its annotations work on Python 3.8 (harmless on 3.10).
   ```bash
   conda activate econ
   MHMR_DIR=~/3dcv/multi-hmr
   MHMR_COMMIT=651fb411e1cbcc626aaa5f38805ecab9cc891f7a
   hub=~/.cache/torch/hub
   tmp_dir=$(mktemp -d)
   wget -q "https://github.com/naver/multi-hmr/archive/${MHMR_COMMIT}.zip" -O "$tmp_dir/mhmr.zip"
   unzip -q "$tmp_dir/mhmr.zip" -d "$tmp_dir"
   rm -rf "$MHMR_DIR"
   mv "$tmp_dir/multi-hmr-$MHMR_COMMIT" "$MHMR_DIR"
   pip install -q roma==1.4.5
   mkdir -p "$MHMR_DIR/models/multiHMR" "$MHMR_DIR/models/smplx" "$hub"
   wget -q 'https://download.europe.naverlabs.com/ComputerVision/MultiHMR/multiHMR_896_L.pt' -O "$MHMR_DIR/models/multiHMR/multiHMR_896_L.pt"
   cp ~/3dcv/ECON/data/HPS/pymafx_data/smpl_mean_params.npz "$MHMR_DIR/models/"
   cp ~/3dcv/ECON/data/smpl_related/models/smplx/SMPLX_NEUTRAL.npz "$MHMR_DIR/models/smplx/"
   wget -q 'https://github.com/facebookresearch/dinov2/archive/refs/heads/main.zip' -O "$tmp_dir/dinov2.zip"
   unzip -q "$tmp_dir/dinov2.zip" -d "$tmp_dir"
   rm -rf "$hub/facebookresearch_dinov2_main"
   mv "$tmp_dir/dinov2-main" "$hub/facebookresearch_dinov2_main"
   find "$hub/facebookresearch_dinov2_main/dinov2" -name '*.py' -exec sed -i '1i from __future__ import annotations' {} +
   ```
   Pass `MHMR_DIR=~/3dcv/multi-hmr` to `stage1.sh`.

## Usage

Reconstruct one image and animate it with one of ECON's example motions:
```bash
MHMR_DIR=<multi-hmr checkout> bash <repo>/scripts/stage1.sh ~/3dcv/ECON <image_dir> <work_dir> <work_dir>/compute.jsonl
cd <repo>
python scripts/animate.py --econ <work_dir>/econ --name <image name> \
    --motion ~/3dcv/ECON/examples/motions/rasputin_smplx.pkl \
    --smplx ~/3dcv/ECON/data/smpl_related/models --out results/anim/<image name> --frames 30
```
`stage1.sh` runs Multi-HMR (`scripts/run_mhmr.py`, from the Multi-HMR checkout with its
`multiHMR_896_L.pt` checkpoint), refines the body (`scripts/refine_body.py`) and runs ECON on it
(`configs/econ_refined.yaml`) plus ECON's avatarizer; without `MHMR_DIR` it runs plain ECON with
its PIXIE fit. `animate.py` writes one OBJ per frame (and the posed body next to it). Sequences
use the motion preset `ours_ab3_f5` (the temporal term added to the earlier base `ours_i20`: 20 refinement and 15 cloth iterations, vertex contacts, reconstructed hands, no smoothing; single frames use the default `ours`); `--method`
selects any row of the ablation (`lbs_knn`, `dqs_knn`, `lbs_nearest`, `lbs_inpaint`, `dqs_inpaint`,
`anchor`, `anchor_ref`, `full`, `full_clear`, `full_dqs`, `full_phys`, `full_phys_clear`, `ours`). `full_phys` adds the
cloth stage (GPU if available; about 1 s per frame at 15 iterations, the default's 30 iterations are part of its 4.7 s per frame); over a motion it starts each frame from the
previous result. `full_dqs` is the full method with dual-quaternion
skinning away from the body (ablation). `full_clear` also pushes out cloth that ECON already placed
inside the fitted body; `full` only stops re-posing from making it worse.

### In-the-wild evaluation (no 3D ground truth)

```bash
MHMR_DIR=<multi-hmr checkout> bash scripts/run_wild.sh ~/3dcv/ECON <image_dir> <work_dir>
```
runs Stage 1 and ECON's avatarizer on every image, re-poses every reconstruction to 16 frames of a
motion sequence with every method, measures silhouette IoU and 2D joint error against the input
images, renders the re-posed heads textured from the input image and compares them with the input
face (identity similarity), and writes `results/tables`. It skips finished steps, so an interrupted
run can be restarted; for a fresh run from scratch give it an empty work folder and move `results/` out of the
way first (the scoring scripts skip any `<name>.json` that already exists). Masks and joints for the 2D metrics come from models that ECON's fit does not
use (u2net human segmentation, COCO Keypoint R-CNN). Identity uses MediaPipe FaceMesh for face
alignment and the AuraFace recognition model (`fal/AuraFace-v1` on Hugging Face, Apache-2.0).

### CAPE benchmark (Track C protocol, 3D ground truth)

```bash
MHMR_DIR=<multi-hmr checkout> bash scripts/run_cape.sh ~/3dcv/ECON <dir with cape_release> <work_dir>
```
picks 29 sequences (4 subjects, all four short/long outfit combinations), renders the first frame
of each from the front with shading (CAPE has no texture), reconstructs it (Stage 1), re-poses it
with every method to four later frames with their ground-truth pose (116 pairs per method) and
scores the result against the registered clothed meshes of those frames. Results are placed in the
scan frame by the similarity transform between the re-posed fitted body and the ground-truth body,
so the scores measure the clothing, not the global placement. Chamfer, P2S and near-joint Chamfer
(points within 10 cm of a joint) are in cm; normal error follows ECON's four-view protocol.
Outputs: `results/cape/*.json`, `results/tables/cape_*`.

### Stage 1 body fit comparison

The steps of `stage1.sh` one by one, plus the body-error evaluation of the fits (CAPE example;
`--steps 0` keeps the Multi-HMR initialisation).
```bash
python <repo>/scripts/run_mhmr.py --images <cape images> --out <mhmr> --ckpt <multiHMR_896_L.pt>   # from Multi-HMR
# from the ECON root
python <repo>/scripts/refine_body.py --images <cape images> --out <fit_dir> --mhmr <mhmr> --cfg <repo>/configs/econ_paper.yaml
ECON_CFG=<repo>/configs/econ_refined.yaml bash <repo>/scripts/run_econ_batch.sh <cape images> <fit_dir> <fit_dir>/compute.jsonl
python <repo>/scripts/eval_cape.py eval --data <dir with cape_release> --econ <fit_dir>/econ \
    --smplx data/smpl_related/models --pairs <repo>/results/cape_pairs.json --out <repo>/results/bodyfit/cape_multihmr_refined --normals
python <repo>/scripts/eval_bodyfit.py --data <dir with cape_release> --smplx data/smpl_related/models \
    --pairs <repo>/results/cape_pairs.json --fits old=<out>/econ refined=<fit_dir>/econ --out <repo>/results/bodyfit/body_error_cape.json
```

### Long motions and cloth stage

```bash
cd ~/3dcv/ECON
python <repo>/scripts/eval_motion.py eval --data <dir with cape_release> --wild_econ <wild work_dir>/econ \
    --cape_econ <cape work_dir>/econ --smplx data/smpl_related/models --out <repo>/results/motion \
    --methods econ_avatar econ_avatar_bodyJ full full_clear full_phys full_phys_clear full_phys_cold
python <repo>/scripts/eval_motion.py summary --in <repo>/results/motion --out <repo>/results
```
drives 12 reconstructions (4 CAPE, 8 in the wild) through CAPE motion sequences (every second
frame, up to 160 frames each) and reports penetration, stretch, volume change and jitter (mean
vertex acceleration relative to the vertex's anchor triangle on the posed body). The cloth-stage
ablation on the CAPE and in-the-wild sets uses `eval_cape.py` / `eval_wild.py` with
`--methods full_clear full_phys_clear abl_nocollide abl_nobend abl_nogate abl_it5 abl_it40`.

### LHM baseline

LHM [Qiu et al., ICCV 2025] regresses an animatable avatar (3D Gaussians on SMPL-X) from the same
input image and ECON's body shape. `scripts/run_lhm.py` meshes its canonical Gaussians once per subject
and drives the mesh with LHM's own skinning; `scripts/eval_lhm.py` scores it with the CAPE and
in-the-wild protocols. Environment and weights: `bash env/setup_lhm.sh` (about 12 GiB GPU memory).
```bash
# econ env, from the ECON root
python <repo>/scripts/run_lhm.py export-cape --data <dir with cape_release> --econ <out>/econ \
    --smplx data/smpl_related/models --pairs <repo>/results/cape_pairs.json --images <cape images> --out <pack_cape>
python <repo>/scripts/run_lhm.py export-wild --images <dir> --econ <out>/econ --smplx data/smpl_related/models \
    --motion examples/motions/rasputin_smplx.pkl --out <pack_wild>
# lhm env, from LHM-main
python <repo>/scripts/run_lhm.py infer --pack <pack_cape> --out <lhm_cape> --weights <lhm>/w500 --lhm <lhm>/LHM-main
# econ env, from the ECON root
python <repo>/scripts/eval_lhm.py cape --data <dir with cape_release> --econ <out>/econ \
    --smplx data/smpl_related/models --pairs <repo>/results/cape_pairs.json --lhm <lhm_cape> \
    --out <repo>/results/lhm_cape --normals
python <repo>/scripts/eval_lhm.py wild --econ <out>/econ --smplx data/smpl_related/models --lhm <lhm_wild> \
    --pack <pack_wild> --out <repo>/results/lhm_wild
```

### 4D-DRESS (same protocol, real captures)

`eval_4ddress.py` applies the CAPE protocol to 4D-DRESS takes: 16 takes (subjects 00122, 00123,
00134 and 00190, Inner and Outer outfits, two takes each), the first frame of each reconstructed
from the real capture image and re-posed to four later frames (64 pairs per method); `--extra_takes subject/outfit/take ...` selects
other takes of the raw archives instead (36 more were run, 52 sources, 208 pairs in total). The data is
licensed and not included.
```bash
python scripts/eval_4ddress.py prepare --data <4D-DRESS> --images <work_dir>/images --pairs results/4ddress_pairs.json \
    --subjects 00122 00123 00134 00190 --takes 2 --targets 4
MHMR_DIR=<multi-hmr checkout> bash scripts/stage1.sh ~/3dcv/ECON <work_dir>/images <work_dir> <work_dir>/compute.jsonl
cd ~/3dcv/ECON
python <repo>/scripts/eval_4ddress.py eval --data <4D-DRESS> --econ <work_dir>/econ \
    --smplx data/smpl_related/models --pairs <repo>/results/4ddress_pairs.json --out <repo>/results/4ddress --normals
cd <repo> && python scripts/make_tables.py --dress results/4ddress --out results/tables
```

The other 36 takes are two further groups, 16 (`results/4ddress_ext`) and 20 (`results/4ddress_ext2`). Only `prepare` differs; then run `stage1.sh` and
`eval` as above with each group's own work folder, pairs file and `--out`:
```bash
python scripts/eval_4ddress.py prepare --data <4D-DRESS> --images <work_ext>/images --pairs <work_ext>/pairs.json --extra_takes \
    00122/Inner/Take2 00122/Inner/Take4 00122/Outer/Take10 00122/Outer/Take9 00123/Inner/Take1 00123/Inner/Take2 \
    00123/Outer/Take8 00123/Outer/Take9 00134/Inner/Take1 00134/Inner/Take3 00134/Outer/Take13 00134/Outer/Take17 \
    00190/Inner/Take3 00190/Inner/Take4 00190/Outer/Take10 00190/Outer/Take11
python scripts/eval_4ddress.py prepare --data <4D-DRESS> --images <work_ext2>/images --pairs <work_ext2>/pairs.json --extra_takes \
    00122/Inner/Take7 00122/Outer/Take12 00122/Outer/Take14 00123/Inner/Take6 00123/Inner/Take7 00123/Outer/Take12 \
    00123/Outer/Take13 00134/Inner/Take10 00134/Inner/Take4 00134/Inner/Take7 00134/Inner/Take9 00134/Outer/Take18 \
    00134/Outer/Take20 00134/Outer/Take22 00190/Inner/Take5 00190/Inner/Take6 00190/Inner/Take8 00190/Outer/Take13 \
    00190/Outer/Take15 00190/Outer/Take16
```
`eval` skips every take that already has a JSON in `--out`, so give it an empty folder to score from scratch. It exits with an error if a take fails or has no
reconstruction. `bash scripts/reproduce_tables.sh` pools the three folders into the 52-take tables.

Leave-one-out ablation: this command for each of the three groups (its work folder and pairs file), all into `results/r17_4dd`, then `python scripts/ablation.py` from `<repo>`:
```bash
cd ~/3dcv/ECON
python <repo>/scripts/eval_4ddress.py eval --data <4D-DRESS> --econ <work_dir>/econ --smplx data/smpl_related/models --pairs <pairs.json> \
    --out <repo>/results/r17_4dd --normals --methods econ_avatar econ_avatar_bodyJ lbs_knn lbs_inpaint anchor anchor_ref full full_clear_head ours_i20 ours \
    loo_knn loo_contact loo_anchor loo_refine loo_clear loo_cloth loo_mid loo_i20 loo_hands loo_smooth
```
`ablation.py` also reads the same method list on CAPE (`eval_cape.py eval`, into `results/r17_cape`) and `ours` plus the ten `loo_*` methods in the wild
(`eval_wild.py --frames 4`, into `results/r17_wild4`).

28 further people, not used before this run (111 takes, 432 pairs, saved in `results/r18_b_4ddc_pairs.json`):
```bash
python scripts/prep_4ddress_bench.py --zips <dir with Clothing_Recon_{inner,outer}.zip> --out <conf> --exclude 00122 00123 00134 00190
MHMR_DIR=<multi-hmr checkout> bash scripts/stage1.sh ~/3dcv/ECON <conf>/images <conf>/ref <conf>/ref/compute.jsonl
cd ~/3dcv/ECON
python <repo>/scripts/eval_4ddress.py eval --data <conf>/data --econ <conf>/ref/econ --smplx data/smpl_related/models \
    --pairs <conf>/pairs.json --out <repo>/results/r18_b_4ddc --normals --methods econ_avatar econ_avatar_bodyJ econ_avatar_bodyJ_clear ours_e1k
cd <repo> && python scripts/rule_b.py --runs results/r18_b_4ddc --pairs results/r18_b_4ddc_pairs.json --out results/r18_rule_b.json
```
Multi-HMR found no person in 13 of the 111 images; those use ECON's own body fit: leave them out of the run above and give them their own `stage1.sh` run without `MHMR_DIR`, into the same `<conf>/ref`. `ours_e1k` is the name the default `ours` had in that run.
The 40-frame wild runs are `eval_wild.py --frames 40` with `--methods ours_e1k` into `results/r14_wild40`, `econ_avatar econ_avatar_bodyJ` into `results/r17_wild40b`,
and `econ_avatar_bodyJ econ_avatar_bodyJ_clear` into `results/r18_a_wild40b`.

Check that the saved runs hold the 208 and 432 pairs:
```bash
python - <<'PY'
import glob, json
def pairs(*dirs):
    return sum(len({r["frame"] for r in json.load(open(f))["rows"]}) for d in dirs for f in glob.glob(f"results/{d}/*.json"))
assert pairs("4ddress", "4ddress_ext", "4ddress_ext2") == 208
assert pairs("r18_b_4ddc") == 432
PY
```

Oracle input (ground-truth scan and SMPL-X bodies, no reconstruction), same 64 pairs:
```bash
python scripts/eval_4ddress_oracle.py --data <4D-DRESS> --smplx <ECON>/data/smpl_related/models \
    --pairs results/4ddress_pairs.json --out results/4ddress_oracle
python scripts/make_tables.py --oracle results/4ddress_oracle --out results/tables
```

## Results

### Stage 1: ECON on its official CAPE benchmark

ECON's own `apps.benchmark` (ECON_EX, `configs/econ_paper.yaml` with the dataset root pointed at
ICON's CAPE test split: 100 scans x 3 views, no Sapiens), run on one RTX 4060 Ti 16 GB in 37 minutes.
Numbers in `results/econ_bench.json`.

| | Chamfer (cm) | P2S (cm) | Normal |
|---|---|---|---|
| ECON paper (ECON_EX) | 0.926 | 0.917 | 0.0367 |
| ours (same setting) | 0.943 | 0.942 | 0.0373 |

The released checkpoints and settings reproduce the paper to within 2.7%.

### Stage 1 body fit (CAPE)

ECON's body fit (PIXIE) against alternatives built from Multi-HMR, optionally refined with ECON's
own losses (`scripts/run_mhmr.py`, `scripts/refine_body.py`, `scripts/eval_bodyfit.py`). Body error
is over the 29 CAPE sources; re-posing rows rerun ECON and the CAPE protocol with that body.
Table: `results/tables/bodyfit_cape.md`; raw results: `results/bodyfit/`.

| Body fit | PA-PVE (cm) | Source Chamfer | Re-posed Chamfer (`full`) | Re-posed vtx pen. (%) | Cloth inside body (%) |
|---|---|---|---|---|---|
| PIXIE (ECON default) | 14.01 | 2.84 | 1.73 | 3.65 | 3.06 |
| Multi-HMR | 3.98 | 1.60 | 2.18 | 7.92 | 5.59 |
| Multi-HMR + silhouette, 2D joints, normals (used) | 8.42 | 2.37 | 1.39 | 1.52 | 0.94 |

A lower body error does not help re-posing: the Multi-HMR body pokes through ECON's surface.
Refining it to ECON's silhouette, joints and normals fits it to the reconstruction, and every
re-posing method gains (`full` 1.73 to 1.39 cm, lower on 72% of the pairs, the table above; `ours` reaches 1.36 cm with the refined fit; ECON's avatarizer with body
joints 1.75 to 1.38 cm; released avatarizer 3.18 to 2.14 cm). This refined fit is the Stage 1 of
every result below; the same evaluations with the PIXIE fit are in `results/pixie_fit/`.

Stage 1 cost per image on an RTX 4060 Ti 16 GB: Multi-HMR 0.9 s, body refinement 29 s (135 s with
`--fast_raster 0`, which every result here used; see below), ECON
reconstruction from that body 53 ± 2 s (it skips its own body optimisation; 98 s with PIXIE),
11.3 GiB peak PyTorch memory, 12.4 GiB on the device (`results/tables/compute.md`). The Multi-HMR time was observed during the runs and has no per-run file in `results/`. Stage 2 runs on
the CPU, 4.7 s per frame for the default (`ours`): one worker, 4 threads, RTX 4060 Ti for the cloth stage, all 544 wild frames, same metrics as `results/wild` up to box noise (mean M1 1.017 vs 1.018 %; `results/wild_time/`). The per-avatar setup is cached across the frames of a motion; on the same 12 frames of one box this took the default from 24.9 s to 5.0 s per frame (4.9 times faster, paired, `results/speed_paired/`). Before the cache: about 41 s per frame on loaded boxes (46 s mean in the main wild run), the 20-iteration variant about 32 s, the re-posing without refinement under 1 s. The 30-iteration cloth stage alone took 7 to 12 s per frame in the Round 13 runs (`results/stage2_vram.json` holds the older 15-iteration GPU measurement: about 1 s, 0.04 GiB peak; its probe script is not shipped).

A faster body refinement was tried and rejected (`results/refine_speed/`, 10 CAPE sources):
50 steps with the normal loss every 10th step takes 40 s instead of 134 s and lowers body PA-PVE
from 7.46 to 6.93 cm, but re-posed Chamfer rises from 1.423 to 1.584 cm (+0.161 [+0.109, +0.217],
p_S 2.0e-3, worse on every pair; vertex penetration a tie, p_S 0.19). The default stays.

Binned (coarse-to-fine) rasterisation in the refinement loop (`refine_body.py --fast_raster 1`, now the
default) cuts the refinement from 135 to 29 s per image (rendering normals 57.8 to 4.6 s, masks 56.5
to 4.0 s; `results/fast_raster/time_*.json`) and gives the same results within run-to-run noise
(`results/fast_raster/`, 10 CAPE sources, 40 pairs): body PA-PVE 7.44 against 7.46 cm; against a
same-settings rerun of the original fit it ties on Chamfer (+0.002 cm, p_S 0.85), P2S (+0.001, p_S 0.92)
and stretch (+0.07 [-0.23, +0.37], p_S 0.62). Against the stored fit it ties on stretch (+0.15 [-0.04,
+0.35], p_S 0.13) and is 0.014 cm lower in Chamfer (p_S 0.037), but the rerun alone is 0.015 cm lower
(p_S 0.11): the fit varies by that much from run to run. The tables keep the original fit.

### In the wild

34 in-the-wild images (ECON's test set), each re-posed to 16 frames of `rasputin` (544 meshes per
method). Full tables: `results/tables/*.md`; figures: `results/figures/`.

| Method | Area pen. (%) | Vertex pen. (%) | New pen. (%) | Stretch (%) | Face sim. 0° |
|---|---|---|---|---|---|
| ECON avatarizer (released) | 22.21 | 22.43 | 12.48 | 9.91 | 0.788 |
| ECON avatarizer, body joints | 10.93 | 8.32 | 2.32 | 9.86 | 0.868 |
| `full` (steps 1-4, no cloth stage) | 8.79 | 7.26 | 1.83 | 13.35 | 0.863 |
| `full_clear` (source penetration removed) | 2.90 | 0.61 | 1.80 | 14.28 | 0.807 |
| `ours` (default: + face kept, hands, smoothing, cloth stage) | 1.02 | 0.44 | 0.41 | 10.16 | 0.855 |

Most of the penetration left by `full` is already in ECON's reconstruction (7.4% of the area lies
inside the fitted body before any re-posing); `full_clear` removes it and keeps vertex penetration
below 1% in 82.4% of the frames (none for either avatarizer). Face similarity of the body-joint
avatarizer and `full` is now level (0.868 against 0.863 frontally, 0.661 against 0.653 at ±30°);
the released avatarizer stays lower (0.788) and loses the face in 21% of the renders. The
reconstructions agree with the images: silhouette IoU 0.94 ± 0.02, 2D landmark (joint) error 11.3 px (2.4% of
the person's height).

### CAPE (ground truth)

116 re-posing pairs per method (mean joint rotation 27°); means, cm / % of area or vertices.

| Method | Chamfer | P2S | Ch. joints | Normal | New pen. (%) | Vertex pen. (%) |
|---|---|---|---|---|---|---|
| ECON avatarizer (released) | 2.14 | 1.96 | 1.83 | 0.101 | 10.78 | 21.19 |
| ECON avatarizer, body joints | 1.38 | 1.30 | 1.45 | 0.074 | 0.76 | 2.07 |
| kNN weights + LBS | 1.39 | 1.33 | 1.44 | 0.076 | 1.68 | 2.57 |
| `full` (steps 1-4, no cloth stage) | 1.39 | 1.32 | 1.44 | 0.076 | 1.08 | 1.52 |
| `full_clear` (source penetration removed) | 1.39 | 1.32 | 1.45 | 0.076 | 1.08 | 0.58 |
| ours with DQS away from the body (`full_dqs`, ablation) | 1.41 | 1.33 | 1.46 | 0.077 | 1.03 | 1.50 |

Against the released avatarizer, `full` has lower Chamfer on every pair. Against the body-joint
variant the geometry is close but slightly worse per pair (lower Chamfer on 32% of the pairs, P2S
on 7%, normal on 12%; lower near-joint Chamfer on 65%), with fewer penetrating vertices (lower on
86% of the pairs). CAPE outfits are tight, so there is little loose clothing for the weights to act
on, and the avatarizer's smooth SMPL-X surface follows a well-fitting body closely. Using DQS
instead of LBS away from the body (`full_dqs`) costs 0.02 cm Chamfer. The sources reach 2.37 cm
Chamfer (median 2.18 cm). The full ablation is in `results/tables/cape_repose.md`.

### 4D-DRESS (ground truth, real images)

16 takes (4 subjects, Inner and Outer outfits), each reconstructed from the real capture image and
re-posed to four later frames (64 pairs per method, mean joint rotation 22°); means, cm / %.
Tables: `results/tables/4ddress_*`; raw results: `results/4ddress/`.

| Method | Chamfer | P2S | Ch. joints | Normal | New pen. (%) | Vertex pen. (%) | Chamfer Inner / Outer |
|---|---|---|---|---|---|---|---|
| ECON avatarizer (released) | 2.92 | 3.00 | 2.45 | 0.161 | 12.73 | 23.69 | 2.28 / 3.56 |
| ECON avatarizer, body joints | 1.56 | 1.60 | 1.31 | 0.097 | 0.69 | 7.57 | 1.33 / 1.80 |
| `full` (steps 1-4, no cloth stage) | 1.57 | 1.61 | 1.28 | 0.101 | 0.48 | 7.34 | 1.36 / 1.77 |
| `full_clear` (source penetration removed) | 1.50 | 1.54 | 1.19 | 0.098 | 0.48 | 0.35 | 1.30 / 1.71 |
| `full_clear` + cloth stage (`full_phys_clear`) | 1.50 | 1.55 | 1.16 | 0.097 | 0.22 | 0.04 | 1.28 / 1.71 |

On real images with loose outer garments, `full_clear` is lower than the body-joint avatarizer in
Chamfer on 83% of the pairs (P2S 61%, normal 72%) and in vertex penetration on all of them; with the
cloth stage, Chamfer is lower on 89%. The sources reach 2.78 cm Chamfer (Inner 2.47, Outer 3.09;
3.22 with PIXIE, where `full_clear` reaches 1.60 cm: `results/pixie_fit/tables/4ddress_*`).

All 52 takes (the 16 above, 16 further takes, 20 takes from the remaining raw archives; 208 pairs, mean joint
rotation 22°), means, cm / %. Tables: `results/tables/4ddress_all_*`; raw results: `results/4ddress/`, `results/4ddress_ext/`,
`results/4ddress_ext2/`.

| Method | Chamfer | P2S | Ch. joints | Normal | New pen. (%) | Vertex pen. (%) |
|---|---|---|---|---|---|---|
| ECON avatarizer (released) | 3.34 | 3.40 | 2.71 | 0.175 | 12.94 | 25.62 |
| ECON avatarizer, body joints | 1.57 | 1.61 | 1.32 | 0.097 | 0.78 | 8.07 |
| kNN weights + LBS | 1.62 | 1.63 | 1.30 | 0.103 | 5.30 | 10.94 |
| ours (`ours`) | 1.46 | 1.53 | 1.12 | 0.095 | 0.10 | 0.08 |

Against the body-joint avatarizer ours is lower in Chamfer (-0.107 [-0.132, -0.085] cm, p = 4e-10, 94% of the pairs), P2S,
near-joint Chamfer, new and vertex penetration and stretch (-1.28 [-1.87, -0.58] %, p = 6e-6) and normal error (-0.002 [-0.004, -0.001], p = 4e-5).
Against kNN + LBS and the released avatarizer every metric is lower. Every verdict survives the Holm correction
(`results/tables/stats.md`). On the 16 benchmark takes alone (the table above, whose rows are `full` variants, not the default) the Chamfer gain of ours survives it (-0.103 cm, p = 3e-5), the P2S and stretch gains do not (p = 4e-3 and 0.011) and normal error ties; the 52-source set is the headline.

### Oracle input (4D-DRESS scans)

`eval_4ddress_oracle.py` re-poses the ground-truth source scan of each of the 64 pairs with the
ground-truth SMPL-X bodies (rebuilt from the registered parameters, gender from `basic_info.pkl`) and
compares the result with the scan of the target frame, so the numbers isolate the re-posing step
from reconstruction error. Means, cm / %. Tables: `results/tables/4ddress_oracle*`; raw results:
`results/4ddress_oracle/`.

| Method | Chamfer | P2S | Ch. joints | Vtx pen. | New pen. | Stretch |
|---|---|---|---|---|---|---|
| kNN weights + LBS | 1.04 | 1.03 | 0.70 | 8.38 | 2.56 | 10.18 |
| kNN weights + DQS | 1.16 | 1.04 | 0.70 | 7.38 | 1.68 | 10.07 |
| nearest weights + LBS | 1.04 | 1.03 | 0.70 | 8.38 | 2.53 | 9.77 |
| gated + inpainted weights, LBS | 1.01 | 1.05 | 0.70 | 8.43 | 2.58 | 7.37 |
| + body-anchored transport | 0.98 | 1.02 | 0.66 | 6.71 | 0.28 | 9.32 |
| + penetration refinement | 0.98 | 1.02 | 0.65 | 6.40 | 0.17 | 9.44 |
| + contact handling (full) | 0.98 | 1.03 | 0.66 | 6.39 | 0.16 | 8.93 |
| full, source penetration also removed | 0.99 | 1.03 | 0.66 | 0.21 | 0.16 | 10.21 |
| full, source penetration removed + cloth physics | 0.97 | 1.02 | 0.65 | 0.03 | 0.08 | 6.30 |
| ours (`ours`, default) | 0.99 | 1.06 | 0.69 | 1.11 | 0.05 | 4.83 |

Chamfer is 0.98 cm for `full` against 1.57 cm from reconstructed sources, so most of the error
comes from reconstruction. The gain over kNN weights + LBS (1.04 cm) is small in Chamfer (lower on 92%
of the pairs) and larger near joints (0.66 against 0.70 cm, lower on 95%) and in new penetration (0.16%
against 2.56%). Vertex penetration of 6.4% comes from the scans themselves (0.21% with source
penetration removed). Plain DQS is worse in Chamfer (1.16 cm). The default (`ours`: 0.99 cm Chamfer, 1.06 P2S, 0.69 near joints, 1.11% vertex penetration, 0.05% new penetration, 4.83% stretch; last row of the table above) is lower than kNN + LBS in Chamfer (-0.052 [-0.073, -0.029] cm, p = 2e-3), a tie near joints (-0.013 [-0.044, +0.023], p = 0.25) and lower in new penetration and stretch; its Chamfer is 0.02 cm above the previous default (0.96 cm), because smoothing blurs the scan input.
The oracle runs on open scan meshes exposed a fault in the contact cut (it re-capped the scan's own
boundary holes); this is fixed. All ECON meshes are watertight, so the other results are unchanged.

### Cloth stage

Added to `full_clear` (`full_phys_clear`), in the wild (544 meshes) and on CAPE (116 pairs):

| | Wild vtx pen. (%) | Wild new pen. (%) | Wild stretch (%) | CAPE Chamfer (cm) | CAPE vtx pen. (%) |
|---|---|---|---|---|---|
| `full_clear` | 0.61 | 1.80 | 14.28 | 1.39 | 0.58 |
| `full_phys_clear` | 0.12 | 1.47 | 9.60 | 1.39 | 0.15 |

Vertex penetration is below 1% in 99.8% of the wild frames (82.4% without the stage) and on every
CAPE pair (78% without); stretch is lower on 99.6% of the wild frames. Collision does most of the
work (2.0% vertex penetration without it); bending, the gated attachment and the iteration count
barely matter (`results/tables/phys_ablation_*`). These rows use an earlier cloth stage with 15 iterations (about 1 s per frame on the GPU); the default uses edge-midpoint contacts and 30 iterations.

### Long motions

12 reconstructions through CAPE motion sequences (1617 frames), `results/tables/motion.md`. The temporal and
anchoring variants below were run with 20 refinement iterations (`ours_i20`, frozen rows in `results/i20/`) and are compared with
matching 20-iteration rows (`scripts/stats.py`); only the `ours` warm-start row uses the default (no temporal term), the other rows of ours keep 20 refinement iterations (the motion preset included), and the ECON + step row uses 40:

| Method | Vtx pen. (%) | New pen. (%) | Stretch (%) | Jitter (cm/step²) |
|---|---|---|---|---|
| ECON avatarizer (released) | 24.08 | 12.52 | 8.82 | 0.178 |
| ECON avatarizer, body joints | 7.98 | 1.47 | 8.77 | 0.024 |
| ECON avatarizer, body joints + our source-penetration step (`econ_avatar_bodyJ_clear`, `results/motion_clear`) | 0.96 | 0.98 | 9.73 | 0.042 |
| `ours_i20`, warm start from the previous frame (20 iterations; row from `results/i20`, `stats_extra.md`) | 0.50 | 2.50 | 8.74 | 0.095 |
| `ours` (default), warm start from the previous frame | 0.33 | 0.99 | 10.01 | 0.137 |
| `full` + cloth stage, cold start from the posed mesh (`full_phys_cold`) | 6.51 | 1.13 | 7.25 | 0.058 |
| `ours_t1` (temporal term, k_t = k_near, offset after refinement) | 0.50 | 1.03 | 7.48 | 0.052 |
| `ours_s3` (k_t = 3 k_near, offset from the skinned surface) | 0.53 | 0.89 | 7.60 | 0.038 |
| `ours_s10` (k_t = 10 k_near, same offset) | 0.56 | 0.88 | 8.08 | 0.035 |
| `ours_ab3` (`ours_s3` plus the anchored carry, weight = anchoring weight) | 0.53 | 0.93 | 7.50 | 0.036 |
| `ours_ab3_f5` (same, weight at least 0.5; the motion preset) | 0.53 | 0.93 | 7.62 | 0.030 |
| `ours_ab3_f5_n10` (`ours_ab3_f5` with k_t = k_near (3 + 7 a), a the anchoring weight) | 0.55 | 0.96 | 7.80 | 0.026 |
| `ours_ab3_f5_n30` (`ours_ab3_f5` with k_t = k_near (3 + 27 a)) | 0.56 | 1.14 | 8.28 | 0.024 |

The body-joint baseline jitters least (0.024 cm/step²) but leaves 8% of the vertices inside the body: with our source-penetration
step added it jitters 0.042 cm/step², and the motion preset beats it on jitter (-0.012 [-0.026, -0.005] cm, p = 0.009),
stretch (p = 0.005) and vertex penetration (0.53 vs 0.96%, p = 5e-4), with new penetration tied (`stats_extra.md`).

`ours_s3` lowers the jitter of the warm start to 0.038 cm (-0.057 [-0.077, -0.045] cm, p = 5e-4).
Measuring the offset from the skinned surface instead of the refined one is what brings it from 0.052
to 0.038 (`ours_s3` vs `ours_t1` -0.014 [-0.023, -0.009], p = 5e-4; refinement adds jitter of its own,
`results/tables/jitter_diag.md`). A stiffer term trades jitter for stretch: `ours_s10` gains 0.004 cm
but stretches more (+0.48 [+0.37, +0.64], p = 5e-4), and so does `ours_s5` (jitter -0.002, stretch +0.16
[+0.12, +0.22], p = 5e-4, `results/motion_temporal3/`).

The motion preset instead predicts each vertex from the previous frame's cloth carried in its
anchor frame on the body (the frame of the body-anchored transport), blended with the skinned-offset
prediction by w = max(anchoring weight, 0.5) (`results/motion_anchor/`, same 12 sequences, run beside
a fresh `ours_s3`). Against `ours_s3` it lowers jitter from 0.038 to 0.030 cm (-0.008 [-0.014, -0.003],
p = 5e-4, lower on 99% of frames) with stretch (+0.02 [-0.16, +0.22], p = 0.11), new penetration
(p = 0.91) and vertex penetration (p = 0.064) tied. Two in-the-wild outfits are worse on one metric
(stretch 9.6 to 10.7% on one, new penetration 4.9 to 5.9% on another); the CAPE sequences all improve.
Without the floor (`ours_ab3`) jitter falls only to 0.036 (stretch -0.10, p = 2e-3). Against the 20-iteration warm
start the motion preset lowers jitter (-0.065 [-0.085, -0.051]), new penetration (2.50 to 0.93%, p = 1e-3) and
stretch (8.74 to 7.62%, p = 1e-3) at 0.53% vertex penetration (+0.03, p = 2e-3), and against the cold
start jitter (-0.028 [-0.039, -0.021], p = 5e-4). It meets our 0.045 cm target and stays slightly above
the body-joint avatarizer (+0.006 [+0.002, +0.010], p = 0.016), whose smooth mesh has no free cloth. Most of that comes from the
refinement pushes near the body (`results/tables/jitter_diag.md`), so `ours_ab3_f5_n10` / `_n30` raise
the inertia only there, k_t = k_near (3 + n a) with a the anchoring weight (`results/motion_near/`, run
beside a fresh motion preset). They tie the body-joint avatarizer in jitter (0.026, p = 0.47; 0.024,
p = 0.42) and lower it against the motion preset (-0.004 [-0.006, -0.003] and -0.006 [-0.010, -0.004],
p = 5e-4), but stretch more (+0.18 [+0.14, +0.29] and +0.66 [+0.52, +0.99], p = 5e-4), so they stay
off. The default `ours` run with a warm start has lower vertex (0.33%) and new penetration (0.99%) than the motion preset but more jitter (0.137 against 0.030 cm) and stretch (10.0 against 7.6%), which is why sequences use the motion preset and single frames `ours`. The 12-source motion tests reach at best p = 4.9e-4 and none passes the Holm correction over
the 1128 secondary tests.

![Motion](results/figures/motion.gif)

One in-the-wild reconstruction driven through ECON's example motion (`scripts/make_motion_gif.py`):
ECON's released avatarizer (left) and ours (right, the single-frame default `ours`).

### Where the error is (CAPE and 4D-DRESS)

- Same input surface (20 refinement iterations, `ours_on_avatar`): run on the avatarizer's own source-pose mesh, ours beats the body-joint
  avatarizer on CAPE (1.338 against 1.376 cm, -0.038 [-0.055, -0.023], p = 4e-8) and 4D-DRESS (1.474
  against 1.565 cm, p = 6e-5). With the source pose as an extra target, our re-posing error (target
  minus source-pose Chamfer) on CAPE is lower (-0.017 [-0.024, -0.010] cm, p = 5e-5; a tie on
  4D-DRESS). Our output is 0.028 [+0.009, +0.049] cm further from the CAPE scan already in the
  source pose (p = 0.008): part of the CAPE Chamfer tie comes from the input surface, not from re-posing (the new default is 0.018 cm below the body-joint avatarizer on CAPE, still a tie, p = 0.07).
  Results: `results/p2b_cape/`, `results/p2b_4ddress/`.
- Smoothing alone does not explain it: smoothing our input like the avatarizer's surface (10 Humphrey
  iterations, `ours_sm`, 20 refinement iterations) lowers the normal error by 0.002 and CAPE Chamfer by 0.005 cm (p = 9e-5) but raises
  P2S on CAPE (+0.006 [+0.005, +0.007] cm, p = 4e-9) and 4D-DRESS (+0.012, p = 3e-5), so it stays off as a separate setting (the default uses 3 iterations on the body part with the head kept, adopted in Round 14 after the fixed rule, see `docs/rounds.md`); ours on
  the avatarizer's surface still beats it on CAPE (1.338 against 1.382 cm). Results: `results/smooth_cape/`,
  `results/smooth_4ddress/`.
- Fitted body hands: ECON's hand regions are webbed blobs (0.11-0.24 m2 against 0.08 m2 for the SMPL-X
  hand), so `ours_bh` (`Config.body_hands`) cuts the surface at the wrist and appends the fitted SMPL-X hand.
  On CAPE it lowers Chamfer by 0.020 cm (p = 2e-5) but raises P2S (+0.005 cm, p = 1e-6) and stretch
  (+0.23 points, p = 4e-9) and still only ties the body-joint avatarizer in Chamfer (-0.005, p = 0.92)
  with 20 refinement iterations. The default (`ours`) combines the fitted hands with smoothing 3 (head kept) and the 30-iteration cloth stage with midpoint contacts and passes the fixed rule (face similarity -0.003 against the penetration-first preset, no aggregate metric worse beyond its margin, see Round 14 below). Where a hand holds clothing (subject 1f7c92, a woman holding her skirt), the fitted hand replaces the scan hand and leaves skin-coloured fragments at the hem and forearm and loses the held cloth corner; the aggregates still favour ours. Old default against new default on motion frames 0, 24, 47: `results/figures/hand_holding_old_new.png` (see Held objects below). Results: `results/bh_cape/`, `results/bh_4ddress/`.
- Both together with 20 refinement iterations, the avatarizer's input processing inside our pipeline (`ours_bhsm`: fitted hands and 10 smoothing
  iterations, any reconstructor), `results/r5_*`: Chamfer is lower than the previous default on CAPE (1.366 against 1.387 cm,
  p = 5e-6) and on 52 4D-DRESS sources (1.476 against 1.497, p = 5e-6), and normal and near-joint error are lower, but
  CAPE P2S rises (+0.008 cm, p = 1e-7, lower on only 13% of pairs) and stretch is higher on CAPE (+0.10 points) and
  in the wild (+0.69, neither significant). It fails the fixed decision rule (no metric worse), so it stays an
  ablation; ours on the avatarizer's surface (`ours_on_avatar`, needs ECON's `econ.pt`) stretches more (CAPE +0.58
  points, p = 1e-4; wild +1.58, p = 7e-3). Weaker smoothing (`ours_bhsm3`, `ours_bhsm5`, `results/r6_*`) gives the same Chamfer gain (CAPE -0.021 / -0.020 cm, p = 4e-6 / 3e-5;
  52 4D-DRESS sources -0.022, p = 2e-7 / 7e-7) but CAPE P2S still rises (+0.007 cm, p = 8e-7 / 6e-7) and wild stretch is
  not lower (+0.70 / +1.34 points), so both fail the same rule and stay ablations (20 refinement iterations, `ours_i20`; the default `ours` has lower penetration than these).
- Pose change: the gain grows with the joint rotation. Oracle Chamfer against kNN + LBS: +0.5 / -4.8 /
  -9.7% for 6-19 / 19-26 / 26-40° (Spearman rho -0.61, p = 8e-8); CAPE Chamfer (bins 7-22 / 22-30 / 30-62°) against the
  body-joint avatarizer: +0.1 / -1.3 / -2.7% (rho -0.34, p = 2e-4). `results/figures/gain_vs_pose.json`.
- Garment labels (oracle, against kNN + LBS): lower on upper (-0.051 [-0.082, -0.017] cm, p = 9e-3) and lower garments (-0.060 cm, p = 3e-5);
  outer garments now tie (+0.006); higher on shoes (+0.136 [+0.059, +0.223] cm) and in the 0-5 cm band from the nearest joint
  (+0.102 [+0.042, +0.164] cm); the 5-20 cm bands tie (0.000 and -0.012); skin and hair tie. Re-posing to the next scan frame (1.8°) gives
  0.19 cm against 0.12 cm for kNN + LBS (+0.070 [+0.056, +0.087], was 0.15): the smoothing blurs the input, so the next-frame error is now above the reference. Scan noise is a small part of the 0.99 cm. `results/4ddress_regions/`.
- Heat maps of the target-to-result distance: `results/figures/heatmaps.png`.

### Outside baseline: Make-It-Animatable

Make-It-Animatable (Guo et al., CVPR 2025) rigs each ECON mesh once (its demo defaults); it is driven to exactly our target
bodies with its own skeleton (`mia`) and with its weights on the fitted-body joints (`mia_bodyJ`), through `scripts/rig_mia.py` and
`scripts/eval_mia.py` (results: `results/mia_*`, tables `results/tables/mia_*.md`, tests in `results/tables/stats_extra.md`). Means:

| Set | Method | Chamfer (cm) | Normal | Vertex pen. (%) | New pen. (%) | Stretch (%) | Volume (%) |
|---|---|---|---|---|---|---|---|
| CAPE | body-joint avatarizer | 1.38 | 0.074 | 2.07 | 0.76 | 7.58 | 1.44 |
| CAPE | `mia` / `mia_bodyJ` | 1.71 / 1.41 | 0.087 / 0.077 | 10.47 / 3.36 | 9.35 / 2.46 | 5.47 / 5.78 | 1.41 / 1.70 |
| CAPE | ours | 1.36 | 0.074 | 0.12 | 0.29 | 5.49 | 1.11 |
| 4D-DRESS (52) | `mia` / `mia_bodyJ` | 2.12 / 1.76 | 0.125 / 0.107 | 18.48 / 12.40 | 15.84 / 7.77 | 10.10 / 10.83 | 2.29 / 2.33 |
| 4D-DRESS (52) | ours | 1.46 | 0.095 | 0.08 | 0.10 | 7.22 | 3.94 |
| In the wild | `mia` / `mia_bodyJ` | - | - | 20.70 / 12.40 | 17.72 / 8.68 | 16.42 / 18.63 | 4.22 / 5.12 |
| In the wild | ours | - | - | 0.44 | 0.41 | 10.16 | 4.28 |

Ours is lower than both rows in Chamfer, P2S, near-joint Chamfer, vertex and new penetration on every set (p < 0.05 with CI
excluding 0). Ties: CAPE stretch against both, wild volume change against both,
CAPE volume against `mia`; CAPE normal error is lower for ours than for both; volume change is higher for ours on 4D-DRESS (3.94 against 2.29 / 2.33%). `mia_bodyJ` is the stronger row; failures are
LBS-type (skirts torn between the legs, stretched coats).

### Penetration target (default `ours`; ablation `ours_c1`, `ours_e1`, `ours_tri`)

The brief's cloth penetration target is below 1%. The default `ours` (since Round 14) reaches it for cloth-area penetration (`penetration_cloth`, using the skinning-weight mask and outward probe described above): 0.52% in the wild (0.49% on 40 frames), 0.25% on CAPE and 0.23% on 4D-DRESS. Full-surface area penetration (column Pen.) is 1.02% in the wild
(1.07% on 40 frames), so "< 1%" is claimed for cloth penetration only: a post-hoc split of the 544 wild frames (`scripts/diag_m1_split.py`, `results/diag_m1/`) gives cloth 0.46, skin under the front of the head 0.26 (already 0.33 between ECON's mesh and its own fitted body before re-posing), buried body overlap 0.21, back of head and neck 0.08 and hands 0.01 points; the dev attempts below (Rounds 15 and 16) could not clear more without costing identity, stretch or CAPE accuracy
(table `results/tables/penetration_first.md`; the previous default had 2.18 / 2.12 / 0.62 / 0.72%):

| Set | Setting | Pen. (%) | Cloth pen. (%) | Vtx pen. (%) | Chamfer | P2S | Normal | Stretch (%) | Volume (%) |
|---|---|---|---|---|---|---|---|---|---|
| In the wild, 16 frames | `ours` (default) | 1.02 | 0.52 | 0.44 | - | - | - | 10.16 | 4.28 |
|  | `ours_c1` (penetration-first) | 1.20 | 0.68 | 0.42 | - | - | - | 9.85 | 3.94 |
|  | `ours_i40` (previous default) | 2.79 | 2.18 | 0.53 | - | - | - | 9.53 | 3.42 |
| In the wild, 40 frames | `ours` (default) | 1.07 | 0.49 | 0.48 | - | - | - | 10.72 | 4.49 |
|  | `ours_c1` (penetration-first) | 1.24 | 0.63 | 0.46 | - | - | - | 10.43 | 4.08 |
|  | `ours_i40` (previous default) | 2.86 | 2.12 | 0.62 | - | - | - | 10.11 | 3.54 |
| CAPE | `ours` (default) | 0.51 | 0.25 | 0.12 | 1.36 | 1.30 | 0.074 | 5.49 | 1.11 |
|  | `ours_c1` (penetration-first) | 0.52 | 0.26 | 0.11 | 1.38 | 1.30 | 0.077 | 5.53 | 1.08 |
|  | `ours_i40` (previous default) | 1.10 | 0.62 | 0.24 | 1.39 | 1.31 | 0.076 | 5.23 | 1.18 |
| 4D-DRESS | `ours` (default) | 0.34 | 0.23 | 0.08 | 1.46 | 1.53 | 0.095 | 7.22 | 3.94 |
|  | `ours_c1` (penetration-first) | 0.38 | 0.25 | 0.08 | 1.49 | 1.54 | 0.096 | 7.68 | 4.05 |
|  | `ours_i40` (previous default) | 0.95 | 0.72 | 0.14 | 1.50 | 1.55 | 0.096 | 7.52 | 3.50 |

Ablation behind the default (rules written before each test run, data `results/r13_*`, `results/r14_*`, tests and rule output in `results/r13_stats/`, `results/r14_stats/`; M1 = area penetration, M2 = cloth penetration; wild = 16 frames, wild40 = 40 frames):

| Candidate | Components added to the method before it | Wild M1 / M2 (%) | Wild40 M1 / M2 (%) | Verdict |
|---|---|---|---|---|
| `ours_c1` | edge-midpoint contacts, 30 cloth iterations | 1.20 / 0.68 | 1.24 / 0.63 | passes (Round 13) |
| `ours_e1` | `ours_c1` + fitted body hands + smoothing 3 | 1.02 / 0.52 | 1.07 / 0.50 | best geometry (CAPE Chamfer -0.027 cm, 4D-DRESS -0.032 against the previous default) but fails the face guard (-0.0138, lower bound -0.0303) |
| `ours_tri` | `ours_c1` + repair of penetrating triangle interiors | 1.55 / 0.82 | 1.67 / 0.77 | passes, higher M1 than `ours_c1` |
| `ours` | `ours_e1` + head kept as reconstructed | 1.02 / 0.52 | 1.07 / 0.49 | passes against `ours_c1` (Round 14), picked: the default |
| `ours_e1kh` | `ours_c1` + smoothing 3, head kept, no hands | 1.18 / 0.65 | 1.21 / 0.60 | passes, higher M1 than `ours` |

Rule (fixed before the runs): M2 below 1% on both wild sets, M1 not higher than the reference, and non-inferiority bounds on CAPE and 4D-DRESS Chamfer, P2S and normal and on face similarity; the lowest wild M1 among the passing candidates wins.
Disclosure: `ours_e1` had been run on the test sets in Round 13 and `ours` (its head-kept version) was designed after those results, so its geometry gain over `ours_c1` is not an independent confirmation; what was new in Round 14 is the face guard against `ours_c1` (-0.0027 [-0.0077, +0.0004], 34 subjects, n.s.). The rule text with the time it was fixed, the candidates, the decision and the two development-only failures of Round 15 are in `docs/rounds.md`; the rules are applied by `scripts/r13_rule.py` and `scripts/r14_rule.py` (outputs equal `results/r13_stats/rule_output.txt` and `results/r14_stats/rule_output.txt`).
The sets are those already used; nothing is claimed beyond them.

Gains of the default against `ours_c1`: CAPE Chamfer -0.021 cm, normal -0.0024 and 4D-DRESS Chamfer -0.021 cm pass Holm; wild M1 -0.18 [-0.34, -0.04] (p = 0.009; wild40 -0.17) and wild new penetration do not pass Holm in the 1128-test family. Costs: stretch +0.31 and volume +0.34 points on the wild set (intervals include 0),
vertex-rate penetration +0.025 points on wild (p = 2.5e-6, passes Holm), +0.027 on wild40 (passes Holm), +0.013 on CAPE (p = 5e-3) and +0.004 on 4D-DRESS (p = 7e-4; both fail Holm), CAPE P2S +0.007 cm (passes Holm, inside its +0.015 margin). Other costs of the default: face similarity below `full` (0.855 against 0.873 paired per source, 0.855 against 0.863 pooled over renders, p_S = 0.018, not after Holm), oracle Chamfer 0.99 cm (was 0.96),
higher error in the 0-5 cm joint band and on shoes than kNN + LBS, next-frame error 0.19 cm, and the hand-holding limitation below. On CAPE the Chamfer difference to the body-joint avatarizer remains a tie (p_S = 0.069).
Two later ideas were stopped at their dev gates and not run on the test sets: a triangle repair on top of `ours` (`ours_e1kt`, wild dev M1 1.18-1.21 against a gate of 0.90) and a coherent face shift of at most 3 mm (`ours_e1kf`, M1 gain -0.101 and -0.082 on the two dev panels against a gate of -0.10 on each, face similarity -0.033 at -30°).
Earlier, a cloth stage only where the cloth meets the body (`ours_d1` to `ours_d3`, `results/r12_*`) also failed the rule.

### Held objects

A held-object detector (`full_rigid`: a thin, elongated surface component more than 5 cm from the
body, attached at a hand and reaching past it, bound rigidly to that wrist) fires on none of the 79
sources (34 wild, 29 CAPE, 16 4D-DRESS), so it has no false positives. Without the elongation rule it
fired on one CAPE squat without an object (a reconstructed hand 21 cm off the fitted body); without
the reach rule, on one 4D-DRESS hand. It also misses the umbrella: ECON fuses it to the leg (within
5 cm of the body), so no surface piece leaves the body at the hand. `full_rigid` therefore equals
`full` on every source and cannot reduce the stretch of the held object; it stays off and held
objects remain a failure case
(`results/held/held.json`, `results/figures/failure.png`).

Limitation of the default (hands holding cloth): where a hand holds clothing, replacing the hand with the fitted body hand leaves skin-coloured fragments and loses the held cloth corner (subject 1f7c92, a woman holding her skirt); the aggregates still favour ours. Previous default (top) against the new default (bottom), motion frames 0, 24 and 47:

![Hand holding cloth, previous and new default](results/figures/hand_holding_old_new.png)

### LHM baseline (CAPE, 4D-DRESS and in the wild)

LHM is run on the same CAPE renders, 4D-DRESS images (52 takes) and in-the-wild images (results: `results/lhm_cape/`,
`results/lhm_4dd/`, `results/lhm_wild/`), with its own body estimate and skinning, about 25 s per subject.

| | Chamfer (cm) | P2S (cm) | near-joint (cm) | normal err. | ours lower Chamfer / normal |
|---|---|---|---|---|---|
| CAPE, LHM | 2.20 | 2.25 | 1.82 | 0.123 | 100% / 100% of pairs |
| CAPE, ours (`ours`) | 1.36 | 1.30 | 1.41 | 0.074 | |
| 4D-DRESS, LHM | 1.58 | 1.61 | 1.28 | 0.113 | p 0.02 / p 1e-6 (per take) |
| 4D-DRESS, ours (`ours`) | 1.46 | 1.53 | 1.12 | 0.095 | |

In the wild (34 subjects, 16 frames) LHM's mesh stretches by 11.5% (ours 10.2%) and changes its
volume by 12.9% (ours 4.3%). Its surface follows its own body estimate, not ours, so penetration
against our body is not comparable and is not reported.

### Kaggle notebook

`notebooks/repose_kaggle.ipynb` runs the whole pipeline on one image in a free Kaggle session (option "GPU T4 x2"; the notebook uses one of the two GPUs), with the
same Stage 1 as the report (`BODY = "mhmr"`: Multi-HMR checkpoint download, body refinement,
`scripts/stage1.sh`) and our method in Stage 2 (the animation uses the motion preset `ours_ab3_f5`; the ablation table includes the default `ours`); `BODY = "pixie"` switches to ECON's own
body fit. On 2026-12-15 the current notebook ran end to end on one Kaggle T4 in 0.93 h (Multi-HMR path; Stage 1 432 s with ECON
152 s per image, ECON peak 11.3 GiB PyTorch / 12.0 GiB on the device; record in `results/kaggle/t4_1215/`); the same notebook took
0.55 h on an RTX 4060 Ti 16 GB (`results/kaggle/gpu24_1214/`). Its one-image demo table differs between the two machines (penetration of
the released avatarizer vs ours: 30.0 vs 3.9 % on Kaggle, 26.7 vs 2.7 % on the 4060 Ti) because ECON's reconstruction of the image differs;
these are not the report's numbers. The older run in `results/kaggle/` (before 2026-11-28, 1.38 h of a "T4 x2" session) used older code
and predates the Round 14 default. [results/kaggle/RUNS.md](results/kaggle/RUNS.md) records each run, and the notebook writes the measured
times to `compute.json`. The reported results were computed in the Python 3.8 environment (`ECON_PY=3.8`); on Kaggle 178 unit
tests pass and one golden-output test fails under both Python 3.10 and 3.8 (above).
The notebook copies this repository from an attached Kaggle dataset when one is present
(any input folder containing `repose/__init__.py`) and otherwise clones
https://github.com/sricharanreddycheruku/repose-track-c.

## Repository layout

| Path | Contents |
|---|---|
| `repose/` | the method: `skinning.py` (weights, contact cuts), `deform.py` (LBS/DQS, anchored transport, penetration refinement), `physics.py` (cloth stage), `pipeline.py` (presets), `metrics.py`, `body.py`, `geometry.py`, `econ_io.py`, `bodyfit.py` (Stage 1 body refinement) |
| `scripts/` | ECON batch runner with compute logging, evaluation scripts (in the wild, CAPE, long motions, body fit, LHM), body refinement, LHM runner, table builder, animation, rendering and the motion GIF; `phys_dev.py` was used to tune the cloth stage |
| `configs/` | ECON configuration used for Stage 1 (`econ_paper.yaml`, the paper setting, no Sapiens) and for reconstructing from a given body (`econ_refined.yaml`) |
| `env/` | environment setup scripts (ECON, LHM) and version pins |
| `tests/` | unit tests of the pipeline on synthetic bodies |
| `results/` | JSON results, generated tables and figures (refined Stage 1); `results/pixie_fit/` holds the same evaluations with ECON's PIXIE fit |
| `notebooks/` | Kaggle notebook that runs the pipeline end to end on one image |
| `report/` | 5-page report and supplement (`latexmk -pdf supplement.tex main.tex`, then `latexmk -pdf supplement.tex` again for the cross-references) |

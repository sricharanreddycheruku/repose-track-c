# Runs of the Track C notebook (`notebooks/repose_kaggle.ipynb`, sections 1-9)

Facts only; filled in from the run records. Times are wall-clock. "Peak GPU" is whole-device memory from
`nvidia-smi`; "peak PyTorch" is `torch.cuda.max_memory_allocated` as logged by `scripts/run_econ_batch.sh`.

Summary: with the Python 3.10 environment (`env/setup_econ.sh`, default since 5c3a436) the notebook ran end to end
on 2026-12-14/15 on one Kaggle T4 (0.93 GPU-h, ECON peak 11.3 GiB PyTorch / 12.0 GiB device; one golden-output unit
test fails there: one point of 18,920 can differ by 0.44 mm depending on the CPU and thread count, see below) and on an RTX 4060 Ti 16 GB (0.55 h, 179/179 tests). The Python 3.8 environment of the
reported results still builds, with the mediapipe 0.10.11 wheel installed by URL because the PyPI index no longer lists it (Run 4). The notebook of this repository ran end to end again on 2026-12-15 (Run 5, 0.78 h). Run 1 (1.4 GPU-h) is an older
notebook and code on a T4 x2 session.

## Code of these runs and of this repository

Runs 2, 3a and 3b used commit 5c3a436 (3b: its notebook b363e7f) of the earlier all-tracks repository
`sricharanreddycheruku/repose`; this repository was split from it for Track C. Checked with `git diff 5c3a436 <this
commit>` over everything sections 1-9 call (`repose/`, `scripts/stage1.sh`, `scripts/animate.py`,
`scripts/eval_wild.py`, `scripts/make_tables.py`, `scripts/render_meshes.py`, `env/`, `tests/`):

- Re-posing code: the same. `repose/pipeline.py` differs in one comment; `repose/metrics.py` gains
  `cloth_vertices()`, and `cloth_faces()` now calls it with the same result.
- `scripts/eval_wild.py` additionally writes the cloth-vertex penetration (`penetration_cloth_vtx`; one signed-distance
  call is shared by both vertex rates) and exits with an error code when an evaluation fails;
  `scripts/make_tables.py`, which writes the demo table, is unchanged.
- `tests/test_repose.py`: two added assertions on `cloth_vertices()` in an existing test (179 tests either way).
- Notebook: the same cells 0-21 except the text of the introduction (the evaluated methods listed, `REPO_URL`, the
  DINOv2 note) and the comment on the failing test; Track A/B cells (sections 10-11) are not in this repository.

## Run 1: Kaggle, before 2026-11-28 (record in this folder: `compute.json`, `repose-track-c.log`)

- Where: Kaggle, teammate's account, session "GPU T4 x2" (`compute.json`: `"Tesla T4\nTesla T4"`). The notebook
  then set no `CUDA_VISIBLE_DEVICES`; the pipeline runs on GPU 0.
- Code: repository copied from the teammate's Kaggle dataset `repose-code`; its commit is not recorded. The record
  was committed in 978fe74 (2026-11-28). The notebook of that time animated with `full` (14d20a7) or `ours_s3`
  (cf7519a); the preset of this run is not recorded. Not today's notebook or default method.
- Environment: Python 3.8 (mediapipe 0.10.11 was still on PyPI then), built in 9.6 min.
- Stage 1 596 s (body refinement 225 s, ECON 151 s, avatarizer 122 s); peak PyTorch 11.3 GiB, peak GPU 10.7 GiB
  (during ECON); 30-frame animation 1141 s; notebook 1.38 h of the session (1.38 GPU-h of Kaggle quota).

## Run 2: gpu24, 2026-12-14 (RTX 4060 Ti 16 GB)

- Code 5c3a436 (git bundle of branch `submission-fixes`), notebook cells 0-21 run with
  `jupyter nbconvert --execute` (kernel: Python 3.13), `NB_ROOT`/`NB_OUT`/`REPO_SRC` under
  `~/3dcv-uplift/nb_sub/run_s2/`, `ECON_DATA_DIR` = gpu24's copy of ECON's `data/` (stays on gpu24). ECON env built
  fresh with `ECON_PY=3.10` (miniforge, conda, pip). One GPU, no other GPU user during the run (watcher log clean).
- 2026-12-14 17:19:34-17:52:17 UTC, **nbconvert rc 0, no error cells, all sections ok**. Record: `gpu24_1214/`
  (`compute.json`, `tables/`, `animation.png`, `gpu_mem_2s.csv`).

| Stage | Time | Peak GPU memory |
|---|---|---|
| 1. Code (repository copy, ECON clone) | 74 s | - |
| 2. Environment (`setup_econ.sh`, Python 3.10) | 14.5 min | - |
| 3. ECON model files | 4 s | - |
| 3b. Multi-HMR | 3.2 min | - |
| 4. Unit tests (CPU, 24 cores) | 245 s; **179 passed** | 0.7 GiB device |
| 5. Stage 1 | 237 s (refinement 29 s, ECON 67 s, avatarizer 66 s) | ECON: 11.3 GiB PyTorch, 12.4 GiB device (`run_econ_batch.sh`) |
| 6. 30-frame animation, `ours_ab3_f5` | 97 s | 0.1 GiB device sampled |
| 7. Evaluation, 7 methods x 16 frames (6 in the table) | 236 s | 0.1 GiB device sampled |
| 8. Render | 5 s | 0.9 GiB device sampled |
| **Notebook total** | **0.545 h** (33 min) | |

"Sampled" = whole-device `nvidia-smi` every 2 s (`gpu_mem_2s.csv`; 0.14 GiB of it is the host's desktop); short
peaks can be missed (it saw only 6.9 GiB during Stage 1, against ECON's own 12.4 GiB record). Demo table (one image):
penetration 26.7% (released ECON avatarizer) vs 2.7% (ours). The Kaggle T4 run gives other numbers (30.0 / 3.9%):
ECON's reconstruction of the same image differs between the two GPUs/runs.

## Run 3a: Kaggle, 2026-12-14, private kernel `<user>/repose-track-c-t4` version 1: ERROR

- Where: Kaggle, account <user>, machine shape `NvidiaTeslaT4` ("GPU T4 x2", the only T4 option; the
  session showed two Tesla T4 15360 MiB); the notebook sets `CUDA_VISIBLE_DEVICES=0`, so one T4 is used.
- Code: repository from the private dataset `repose-code-private` (`git archive` of 5c3a436, no data or weights);
  ECON's licensed `data/` from the private dataset `econ-data-private` (5.5 GB: gpu24's copy without the PyMAF-X
  checkpoint, which the PIXIE path does not load). Notebook cells 0-21 (sections 1-9) of 5c3a436.
- Environment (Python 3.10, `ECON_PY=3.10`) built in 9.1 min; model files 1.5 min; Multi-HMR 0.8 min.
- Stopped in section 4 (unit tests, CPU, 744 s): 178 passed, 1 failed:
  `tests/test_speed.py::test_default_preset_output_unchanged` (golden output, tolerance 5e-5 m, fixture
  `tests/data/ours_fixture.npz` recorded in the Python 3.8 environment). The cell then stopped the notebook.
  Session time 1834 s. Stage 1 and later did not run.

## Run 3b: Kaggle, 2026-12-15, same kernel, version 2 (notebook b363e7f)

Same setup as 3a (one T4 of a "GPU T4 x2" session, `CUDA_VISIBLE_DEVICES=0`; repository code 5c3a436, which equals
b363e7f except for the notebook; notebook cells 0-21 of b363e7f; Python 3.10 environment). A failing test no longer
stops the notebook; its summary goes into `compute.json` (`unit_tests`). Ran 2026-12-15 04:22-05:19 UTC:
**COMPLETE**, all sections 1-9 ran. Record: `t4_1215/` (`compute.json`, `tables/`, `animation.png`, kernel logs of
versions 1 and 2).

| Stage | Time | Peak GPU memory |
|---|---|---|
| 0. Code (repository copy, ECON clone) | 6 min | - |
| 2. Environment (`setup_econ.sh`, Python 3.10) | 9.6 min | - |
| 3. ECON model files (copied from the private dataset) | 0.8 min | - |
| 3b. Multi-HMR code and checkpoint | 1.0 min | - |
| 4. Unit tests (CPU) | 786 s; 178 passed, 1 failed (`test_default_preset_output_unchanged`) | - |
| 5. Stage 1: Multi-HMR + body refinement + ECON + avatarizer | 432 s (refinement 70 s, ECON 152 s, avatarizer 117 s) | ECON: 11.3 GiB PyTorch, 12.0 GiB device (nvidia-smi) |
| 6. 30-frame animation, `ours_ab3_f5` | 288 s | not measured |
| 7. Evaluation, 7 methods x 16 frames (6 in the table), 1 image | 784 s | not measured |
| 8-9. Render, compute record | about 11 s | - |
| **Notebook total** (cell 1 to cell 21) | **0.931 h** (session 56 min) | |

GPU-hours: 0.93 h on one T4 (Kaggle bills the whole "T4 x2" session: 56 min of quota). Peak memory was measured
only for ECON (`scripts/run_econ_batch.sh`); the other stages have no per-stage GPU record. Demo table (one image,
16 frames, `t4_1215/tables/wild.md`): penetration 30.0% (released ECON avatarizer) vs 3.9% (ours). One image in the
Python 3.10 environment, so these are not the report's numbers.

Kernel versions 1 and 2 used 0.51 h + 0.94 h of Kaggle GPU quota.

## Run 4: Kaggle, 2026-12-15, Python 3.8 environment: ERROR at the unit tests

- Where: Kaggle, private kernel `<user>/repose-track-c` version 6, one "GPU T4 x2" session.
- Code: commit 47496ef of this repository plus the wheel URL for mediapipe 0.10.11 in `env/setup_econ.sh` and the
  SMPL mean parameters copied from ECON's data in the notebook. That notebook still stopped on a failing test.
- The Python 3.8 environment built in 9.4 min, model files 0.9 min, Multi-HMR 0.7 min. Unit tests: 178 passed, 1 failed in
  761 s, the same `test_default_preset_output_unchanged`. Stage 1 and later did not run. Log: `py38_1215/repose-track-c_v6.log`.

## Run 5: Kaggle, 2026-12-15, same kernel, version 7 (the notebook of this repository): COMPLETE

- Code: commit c6d59e0 of this repository, one "GPU T4 x2" session, one T4 used, Python 3.10 environment (the default).
  Commits after it change only text (report, README, these notes, one notebook heading).
- All sections 1-9 ran. Record: `final_1215/` (`compute.json`, `tables/`, `animation.png`, log).

| Stage | Time | Peak GPU memory |
|---|---|---|
| 2. Environment | 8.5 min | - |
| 3. Model files, Multi-HMR | 1.0 min + 0.7 min | - |
| 4. Unit tests (CPU) | 733 s; 178 passed, 1 failed (`test_default_preset_output_unchanged`, as in Run 3b) | - |
| 5. Stage 1 | 428 s (refinement 73 s, ECON 147 s, avatarizer 122 s) | ECON: 11.3 GiB PyTorch, 10.7 GiB sampled on the device |
| 6. 30-frame animation | 265 s | not measured |
| 7. Evaluation, 1 image | about 730 s | not measured |
| **Notebook total** | **0.777 h** (session 47 min) | |

Demo table (one image, 16 frames, `final_1215/tables/wild.md`): area penetration 30.3% (released ECON avatarizer) vs 2.7% (ours);
Run 3b gave 30.0 vs 3.9%. Stage 1 is not bit-identical between sessions, and one image is not the report's number. The device
memory is sampled, so it can read lower than the PyTorch peak.

## The failing unit test (diagnostic kernel `<user>/repose-test-diag`, 2026-12-15, 0.28 h)

Same environment, `test_default_preset_output_unchanged` alone (log: `t4_1215/repose-test-diag.log`). Python 3.10.14,
numpy 1.23.5, scipy 1.10.1, torch 1.13.0 (the same versions as the Python 3.8 pins).

| BLAS threads | faces equal | max abs diff | vertices > 5e-5 m | mean vertex distance | result |
|---|---|---|---|---|---|
| 2 (Kaggle default) | yes | 4.4e-4 m | 1 of 18,920 | 1.8e-7 m | fails (tolerance 5e-5 m) |
| 1 (`OMP_NUM_THREADS=MKL_NUM_THREADS=1`) | yes | 1.3e-5 m | 0 | 1.4e-7 m | passes |

The thread count is not a reliable fix: on another machine a teammate found the opposite (1 thread fails with the
same 0.44 mm, 2 and 4 threads pass). So: one point of 18,920 can differ by 0.44 mm depending on the CPU and thread
count, the numerical effect the test's own comment describes ("up to ~2e-5 m seen"), here larger; not a change of the
method. The test and its tolerance are unchanged.

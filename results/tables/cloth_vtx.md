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

Cloth-vertex penetration: share of cloth vertices (not skinned to head, neck or hands) more than 2 mm inside the target body, no exclusions; per-source means, diff = ours - baseline, two-level bootstrap, Wilcoxon.

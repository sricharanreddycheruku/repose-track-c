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

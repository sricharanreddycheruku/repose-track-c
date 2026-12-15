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

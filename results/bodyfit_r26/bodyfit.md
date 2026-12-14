# R26D body proxy variants (rule A, results/bodyfit_r26)

## cape_test: 29 items (means over the items each fit has; n = items scored)

| fit | n | PA-PVE (cm) | PA-MPJPE (cm) | beta drift | PVE drift (cm) | area pen. vs GT body (%) | vtx pen. vs GT body (%) | area pen. own body (%) | source cloth in GT body (%) | Chamfer (cm) | P2S (cm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| init (no refinement) | 29 | 3.978 | 3.465 | 0.000 | 0.000 | 7.131 | 5.802 | 1.038 | 13.940 | 2.123 | 1.785 |
| old (pre-R26 default) | 29 | 14.008 | 11.712 | 2.378 | 13.478 | 10.575 | 9.200 | 1.175 | 22.039 | 1.610 | 1.438 |
| cur (default) | 29 | 13.832 | 11.492 | 2.375 | 13.268 | 10.652 | 9.562 | 0.988 | 21.857 | 1.573 | 1.435 |
| F (shape fixed) | 29 | 8.083 | 6.884 | 0.000 | 6.628 | 7.322 | 6.366 | 0.557 | 19.139 | 1.706 | 1.632 |
| P0.1 | 29 | 7.990 | 6.826 | 0.189 | 6.650 | 9.734 | 8.732 | 0.546 | 20.575 | 1.566 | 1.508 |
| P1 | 29 | 7.956 | 6.788 | 0.021 | 6.591 | 9.079 | 8.013 | 0.561 | 19.576 | 1.639 | 1.577 |
| P10 | 29 | 7.923 | 6.753 | 0.002 | 6.569 | 8.867 | 7.851 | 0.575 | 19.380 | 1.647 | 1.583 |

## cape_dev: 8 items (means over the items each fit has; n = items scored)

| fit | n | PA-PVE (cm) | PA-MPJPE (cm) | beta drift | PVE drift (cm) | area pen. vs GT body (%) | vtx pen. vs GT body (%) | area pen. own body (%) | source cloth in GT body (%) | Chamfer (cm) | P2S (cm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| init (no refinement) | 8 | 4.132 | 3.680 | 0.000 | 0.000 | 6.604 | 5.145 | 1.619 | 18.055 | 2.043 | 1.894 |
| old (pre-R26 default) | 8 | 5.733 | 4.965 | 1.236 | 4.497 | 9.490 | 8.202 | 0.627 | 24.843 | 1.702 | 1.601 |
| cur (default) | 8 | 5.744 | 4.984 | 1.242 | 4.499 | 9.455 | 8.114 | 0.675 | 25.206 | 1.695 | 1.597 |
| F (shape fixed) | 8 | 5.537 | 4.725 | 0.000 | 4.031 | 7.503 | 6.209 | 0.877 | 17.999 | 2.001 | 1.889 |
| P0.1 | 8 | 5.241 | 4.460 | 0.108 | 3.838 | 7.828 | 6.829 | 0.709 | 17.518 | 1.923 | 1.823 |
| P1 | 8 | 5.134 | 4.355 | 0.012 | 3.770 | 7.805 | 6.654 | 0.823 | 16.229 | 1.968 | 1.871 |
| P10 | 8 | 5.132 | 4.358 | 0.001 | 3.763 | 7.740 | 6.687 | 0.846 | 16.334 | 1.973 | 1.875 |

## Rule A against cur (paired by item)

| variant | n test / dev | dChamfer test | dChamfer dev | dPA-PVE test | dPA-PVE dev | dPen_gt_area test | (i) | (ii) | (iii) | pass |
|---|---|---|---|---|---|---|---|---|---|---|
| F (shape fixed) | 29 / 8 | +0.133 | +0.305 | -5.749 | -0.207 | -3.329 | False | True | True | False |
| P0.1 | 29 / 8 | -0.007 | +0.228 | -5.841 | -0.504 | -0.918 | False | True | True | False |
| P1 | 29 / 8 | +0.066 | +0.272 | -5.876 | -0.611 | -1.572 | False | True | True | False |
| P10 | 29 / 8 | +0.073 | +0.277 | -5.908 | -0.612 | -1.785 | False | True | True | False |

Passing variants: none. PROPOSED DEFAULT: none; cur stays the default.
Costs are the paired differences above; cape_test was used for the original stage-1 design, so this is a design trade-off measurement, not a held-out claim.

# R26E: fast=True vs fast=False (preset ours_e1k, DEV)

## Metrics, 4dd_dev (mean over 36 rows; relative difference to the CPU path, %)

| metric | CPU | fast | fast vs CPU % | noise floor % |
|---|---|---|---|---|
| chamfer | 1.9233 | 1.9227 | -0.032 | -0.016 |
| chamfer_joint | 1.7565 | 1.756 | -0.032 | -0.140 |
| normal | 0.086956 | 0.086947 | -0.010 | -0.002 |
| p2s | 2.4652 | 2.4651 | -0.002 | -0.000 |
| p2s_joint | 2.2793 | 2.2792 | -0.006 | +0.000 |
| penetration | 0.77497 | 0.77431 | -0.086 | -0.613 |
| penetration_cloth | 0.39322 | 0.39537 | +0.547 | -0.550 |
| penetration_new | 0.19578 | 0.19625 | +0.241 | -2.696 |
| penetration_self | 0.16069 | 0.15869 | -1.245 | -2.939 |
| penetration_vtx | 0.33286 | 0.33444 | +0.474 | +0.312 |
| stretch | 6.7535 | 6.7514 | -0.030 | -0.054 |
| volume | 4.7764 | 4.7772 | +0.018 | +0.071 |

## Metrics, wild_dev (mean over 48 rows; relative difference to the CPU path, %)

| metric | CPU | fast | fast vs CPU % | noise floor % |
|---|---|---|---|---|
| penetration | 1.2804 | 1.2856 | +0.404 | -0.127 |
| penetration_cloth | 0.37363 | 0.37619 | +0.683 | -0.213 |
| penetration_new | 0.30113 | 0.30427 | +1.045 | -0.394 |
| penetration_self | 0.25846 | 0.25833 | -0.048 | -0.943 |
| penetration_vtx | 0.9148 | 0.91491 | +0.013 | +0.826 |
| stretch | 9.5589 | 9.5859 | +0.283 | +0.043 |
| volume | 3.7334 | 3.7285 | -0.131 | -0.096 |

## Vertex differences after the cloth stage (m)

| set | frames | refine max | fast max | noise max | fast frac>1e-4 | noise frac>1e-4 | fast p99 | noise p99 |
|---|---|---|---|---|---|---|---|---|
| 4dd | 36 | 1.2e-03 | 5.1e-02 | 2.4e-02 | 0.0180 | 0.0089 | 3.4e-04 | 2.0e-04 |
| wild | 48 | 3.1e-02 | 5.1e-02 | 5.1e-02 | 0.0455 | 0.0213 | 1.0e-03 | 4.1e-04 |

## Warm time per frame (s, median of 3, same box, alternating)

| set | item | box load | verts | CPU | fast | speed-up |
|---|---|---|---|---|---|---|
| 4dd | 00147_Inner_Ta | nan | 29051 | 8.20 | 1.71 | 4.78 |
| 4dd | 00147_Outer_Ta | nan | 29695 | 9.38 | 2.69 | 3.48 |
| 4dd | 00147_Outer_Ta | nan | 29772 | 6.53 | 1.60 | 4.08 |
| 4dd | 00170_Outer_Ta | nan | 30568 | 6.92 | 1.72 | 4.02 |
| 4dd | 00175_Inner_Ta | nan | 30874 | 7.23 | 2.60 | 2.78 |
| 4dd | 00175_Outer_Ta | nan | 30963 | 6.00 | 1.89 | 3.18 |
| 4dd | 00179_Inner_Ta | nan | 31397 | 5.64 | 1.56 | 3.62 |
| 4dd | 00185_Outer_Ta | nan | 28766 | 5.95 | 2.25 | 2.65 |
| 4dd | 00188_Inner_Ta | nan | 30318 | 4.70 | 1.30 | 3.61 |
| wild | 02986d0998ce01 | nan | 30304 | 15.06 | 4.30 | 3.50 |
| wild | 0a64d9c7ac4a86 | nan | 31531 | 13.63 | 3.32 | 4.10 |
| wild | 105545f93dcaec | nan | 30973 | 6.74 | 1.80 | 3.75 |

4dd: median speed-up 3.61x (smallest item 2.65x), CPU 6.53 s, fast 1.72 s per frame
wild: median speed-up 3.75x (smallest item 3.50x), CPU 13.63 s, fast 3.32 s per frame

(a1) literal 1e-4 m on all vertices: False   (a2) calibrated: False   (b) metrics < 0.5%: False   (d) speed >= 2x: True
(c) pytest: run separately.

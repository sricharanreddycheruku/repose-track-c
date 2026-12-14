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
| + midpoint contacts, 30 cloth it., 40 it., hands, smoothing (ours) | 1.465 | -0.032 [-0.055, -0.017] | 1.121 | 0.23 |

4D-DRESS, 52 takes; step diff = row - previous row (cm).

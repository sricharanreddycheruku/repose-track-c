# Collision and cloth-stage diagnostics: 22 takes, 44 re-posed frames (4D-DRESS DEV)

Convention: phi positive outside the target body; floor c_i = min(margin_i, eps), refine_eps = 2.0 mm, phys_margin = 2.0 mm are clearances outside the surface (phi >= +eps); margin is +inf for cleared cloth, so the floor is eps except on the head (source depth kept; 0.7% of vertices). Residual r_i = max(c_i - phi(y_i), 0). Area metrics use the slack phi < -2 mm.

## Refinement stopping and release

- stopped by convergence (no free vertex with r > 1e-5): 0 of 44 frames; iteration cap reached: 44.
- iterations run (mean / max, cap 40): 40.0 / 40
- released vertices (3 cm push budget): mean 0.103% of vertices, cloth area share mean 0.127% (max 1.598%)

## Residual depth r (mm), vertices with r > 1e-5, mean over frames of the per-frame statistic

| stage | set | frames with r>0 | vertices r>0 (share) | area share | p50 | p95 | max (mean) | max (worst frame) |
|---|---|---|---|---|---|---|---|---|
| after refinement | all | 44/44 | 6.503% | 3.360% | 0.51 | 3.93 | 24.32 | 80.94 |
| after refinement | released | 21/21 | 85.545% | 84.035% | 15.39 | 23.50 | 27.01 | 42.49 |
| after cloth stage | all | 44/44 | 0.363% | 0.358% | 0.33 | 2.01 | 3.28 | 7.83 |
| after cloth stage | released | 15/21 | 39.198% | 38.473% | 1.66 | 3.08 | 3.66 | 7.83 |

## Penetration provenance (phi < -2 mm at the pose of each surface; source = source-stage mesh)

Vertex columns are counts per frame averaged over frames; area columns are fractions of the sampled area of the region (100k samples per frame, mean over frames). inherited = also inside at the source; new = inside only at the target; cleared = inside at the source only.

| region | vertices | v in source | v in target | v inherited | v new | v cleared | area in source | area in target | area inherited | area new | area cleared | share of surface |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 30265 | 901 | 51 | 48 | 3 | 853 | 4.28% | 0.45% | 0.32% | 0.14% | 3.97% | 100.0% |
| cap | 491 | 20 | 0 | 0 | 0 | 20 | 11.03% | 0.48% | 0.44% | 0.04% | 10.59% | 1.4% |
| cloth | 25373 | 808 | 3 | 0 | 3 | 808 | 4.47% | 0.36% | 0.21% | 0.16% | 4.26% | 86.6% |
| hand | 1599 | 0 | 0 | 0 | 0 | 0 | 0.01% | 0.03% | 0.00% | 0.03% | 0.01% | 4.2% |
| head | 2802 | 74 | 48 | 48 | 0 | 26 | 2.70% | 1.77% | 1.76% | 0.01% | 0.94% | 7.9% |

## Triangle interiors (7 interior points per cloth face, buried body parts excluded)

- cloth faces per frame: 51256
- area share with a vertex deeper than 2 mm: 0.264%
- area share of interior-only faces (all vertices clear, an interior point deeper than 2 mm): mean 0.3824%, worst frame 4.4043%
- depth of those interior points (mm), mean of per-frame p95 / worst max: 11.18 / 53.35

Worst five frames by interior-only area share: 00185_Outer_Take17_f00011 frame 00071: 4.4043%; 00179_Inner_Take8_f00021 frame 00081: 1.6736%; 00175_Inner_Take4_f00011 frame 00071: 1.3563%; 00147_Outer_Take16_f00026 frame 00086: 1.3270%; 00135_Inner_Take7_f00016 frame 00046: 0.9712%

## Cloth stage convergence and attachment

- projective-dynamics rounds: 35; relative residual of the last global solve (mean / max over frames): 9.42e-07 / 5.53e-06
- largest vertex move in the first / last round (mm, mean over frames): 63.11 / 11.105
- edge strain against the source rest length after the last round (rest edges > 0.1 mm; short edges per frame: 39): mean 5.56%, p95 19.30%, max 1919.4%
- dihedral deviation after the last round (rad): p95 0.240, max 3.12
- attachment stiffness: k_far 490.5, k_near 3000 (per unit mass); area share with anchoring weight < 0.05 (held only by k_far): 0.8%, >= 0.5: 84.8%
- penetration (area, < -2 mm): 0.454%; stretch 5.82%

## Remeshing robustness (9 people, first target of the first take; difference to the 2 cm default)

| max_edge | faces | refinement stop (converged/cap) | released area | residual p95 (mm) | penetration (area) | d penetration | surface distance to default (mm, Chamfer / P2S) | stretch |
|---|---|---|---|---|---|---|---|---|
| 1.5 cm | 80082 | 0/9 | 0.226% | 4.78 | 0.622% | +0.046 | 0.42 / 0.41 | 6.88% |
| 2.0 cm | 60023 | 0/9 | 0.247% | 4.54 | 0.575% | +nan | nan / nan | 6.17% |
| 2.5 cm | 55166 | 0/9 | 0.272% | 4.63 | 0.612% | +0.037 | 0.42 / 0.39 | 6.11% |

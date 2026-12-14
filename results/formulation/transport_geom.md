# Transport geometry: 22 takes, 66 target frames, 9 DEV people (person-averaged, area-weighted over cloth)

| cloth subset | area share | anchor interior | interior and offset within 1 deg of face normal | within 5 deg | edge/vertex anchor | tangential > 5 mm | mean |offset| mm | anchored normal-vs-full mean / p95 (mm) | anchored lbs-vs-full mean / p95 (mm) | blended normal-vs-full mean / p95 / max (mm) | blended lbs-vs-full mean / p95 (mm) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 100.0% | 77.4% | 77.3% | 77.3% | 22.6% | 4.0% | 16.5 | 1.54 / 4.57 | 5.29 / 12.69 | 0.90 / 2.38 / 28.0 | 3.21 / 7.98 |
| alpha_ge_0.5 | 84.1% | 80.8% | 80.7% | 80.7% | 19.2% | 1.6% | 12.6 | 1.22 / 3.49 | 4.10 / 9.26 | 0.89 / 2.38 / 28.0 | 3.27 / 7.71 |
| alpha_ge_0.05 | 99.0% | 77.7% | 77.6% | 77.6% | 22.3% | 3.6% | 15.9 | 1.50 / 4.40 | 5.09 / 11.38 | 0.90 / 2.39 / 28.0 | 3.24 / 8.02 |

## Strata by tangential offset |o - (o.n)n| (cloth with anchoring weight >= 0.5)

| bin (mm / cm) | area share | anchored normal-vs-full mean (mm) | anchored lbs-vs-full mean (mm) |
|---|---|---|---|
| 0-5 mm | 98.44% | 1.13 | 4.09 |
| 5-10 mm | 1.44% | 6.29 | 3.78 |
| 10-20 mm | 0.11% | 12.46 | 12.54 |
| 20-1000 mm | 0.01% | nan | nan |

## Strata by distance to the nearest body joint (cloth with anchoring weight >= 0.5)

| bin (mm / cm) | area share | anchored normal-vs-full mean (mm) | anchored lbs-vs-full mean (mm) |
|---|---|---|---|
| 0-5 cm | 2.62% | 0.81 | 4.17 |
| 5-10 cm | 21.10% | 1.43 | 4.64 |
| 10-20 cm | 57.83% | 1.20 | 4.05 |
| 20-1000 cm | 18.44% | 1.09 | 3.64 |

## Rotation rule

- angle psi between Q n_s and n_t at the anchor (deg): median 0.02, p95 0.19, max 145.6; area with psi > 60 deg: 0.003%
- normal correction at body vertices (deg): p95 12.4, max 176.6
- norm of the blended quaternion before normalisation: min 0.282, 1st percentile 0.997; area below 0.5: 0.001%
- anchor faces with a nearly opposite normal pair (R n_s . n_t < -0.999): 0 over 66 frames
- anchoring weight range: [5.18e-05, 1.000]

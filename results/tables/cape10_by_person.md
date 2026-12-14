| Person | Sequences | Chamfer bodyJ | Chamfer ours | Chamfer diff | Near-joint bodyJ | Near-joint ours | Near-joint diff | Vtx pen bodyJ | Vtx pen ours | Vtx pen diff | Chamfer gain [95% CI] | p | Improve/tie/worsen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00032 | 8 | 1.51 | 1.50 | +0.01 | 1.58 | 1.53 | +0.05 | 2.05 | 0.11 | +1.94 | +0.006 [-0.011, +0.028] | 7.4e-01 | 2/1/5 |
| 00122 | 8 | 1.63 | 1.61 | +0.02 | 1.77 | 1.70 | +0.07 | 2.74 | 0.15 | +2.59 | +0.021 [-0.019, +0.066] | 7.4e-01 | 3/1/4 |
| 00127 | 6 | 1.40 | 1.39 | +0.01 | 1.62 | 1.52 | +0.10 | 2.51 | 0.25 | +2.26 | +0.014 [-0.006, +0.031] | 2.2e-01 | 3/2/1 |
| 00145 | 4 | 1.80 | 1.84 | -0.03 | 1.88 | 1.90 | -0.01 | 3.02 | 0.32 | +2.70 | -0.033 [-0.051, -0.015] | 1.2e-01 | 0/0/4 |
| 00159 | 12 | 1.34 | 1.30 | +0.04 | 1.38 | 1.31 | +0.07 | 1.68 | 0.09 | +1.59 | +0.037 [+0.015, +0.059] | 6.8e-03 | 8/3/1 |
| 02474 | 8 | 1.65 | 1.64 | +0.02 | 1.72 | 1.70 | +0.02 | 3.41 | 0.33 | +3.09 | +0.015 [-0.015, +0.048] | 4.6e-01 | 5/0/3 |
| 03284 | 8 | 1.53 | 1.53 | +0.00 | 1.50 | 1.43 | +0.07 | 2.78 | 0.10 | +2.68 | +0.004 [-0.011, +0.019] | 7.4e-01 | 4/1/3 |
| 03331 | 10 | 1.26 | 1.25 | +0.02 | 1.42 | 1.38 | +0.04 | 2.20 | 0.10 | +2.10 | +0.016 [-0.006, +0.040] | 3.8e-01 | 5/2/3 |
| 03383 | 3 | 1.33 | 1.32 | +0.01 | 1.28 | 1.25 | +0.03 | 1.93 | 0.09 | +1.83 | +0.014 [+0.006, +0.028] | 2.5e-01 | 3/0/0 |
| 03394 | 8 | 1.58 | 1.55 | +0.03 | 1.53 | 1.46 | +0.07 | 2.24 | 0.33 | +1.91 | +0.033 [+0.018, +0.051] | 7.8e-03 | 8/0/0 |
| All | 75 | 1.49 | 1.47 | +0.02 | 1.56 | 1.50 | +0.05 | 2.41 | 0.18 | +2.23 | +0.016 [+0.003, +0.029] | 2.9e-03 | 41/10/24 |

Chamfer and near-joint in cm, vertex penetration in %; targets averaged within each sequence, then sequences within a person. diff = bodyJ - ours (positive: ours better). Tie: |Chamfer diff| < 0.005 cm. CI: bootstrap over the person's sequences; All: people resampled, then sequences within them (10000 draws). p: two-sided Wilcoxon over sequences.

Mean Chamfer gain over all sequences +0.016 cm; leave-one-person-out gain: without 00032: +0.018; without 00122: +0.016; without 00127: +0.017; without 00145: +0.019; without 00159: +0.013; without 02474: +0.017; without 03284: +0.018; without 03331: +0.017; without 03383: +0.016; without 03394: +0.014 cm.

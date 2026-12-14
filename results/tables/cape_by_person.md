| Person | Sequences | Chamfer bodyJ | Chamfer ours | Chamfer diff | Near-joint bodyJ | Near-joint ours | Near-joint diff | Vtx pen bodyJ | Vtx pen ours | Vtx pen diff | Chamfer gain [95% CI] | p | Improve/tie/worsen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00145 | 4 | 1.80 | 1.84 | -0.03 | 1.88 | 1.90 | -0.02 | 3.02 | 0.31 | +2.71 | -0.033 [-0.050, -0.015] | 1.2e-01 | 0/0/4 |
| 00159 | 12 | 1.34 | 1.30 | +0.04 | 1.38 | 1.31 | +0.07 | 1.68 | 0.09 | +1.59 | +0.036 [+0.015, +0.060] | 6.8e-03 | 8/3/1 |
| 03331 | 10 | 1.26 | 1.25 | +0.02 | 1.42 | 1.38 | +0.04 | 2.20 | 0.10 | +2.10 | +0.016 [-0.006, +0.040] | 4.3e-01 | 5/1/4 |
| 03383 | 3 | 1.33 | 1.32 | +0.01 | 1.28 | 1.25 | +0.03 | 1.93 | 0.09 | +1.83 | +0.013 [+0.004, +0.029] | 2.5e-01 | 2/1/0 |
| All | 29 | 1.38 | 1.36 | +0.02 | 1.45 | 1.41 | +0.04 | 2.07 | 0.12 | +1.94 | +0.018 [-0.017, +0.038] | 6.9e-02 | 15/5/9 |

Chamfer and near-joint in cm, vertex penetration in %; targets averaged within each sequence, then sequences within a person. diff = bodyJ - ours (positive: ours better). Tie: |Chamfer diff| < 0.005 cm. CI: bootstrap over the person's sequences; All: people resampled, then sequences within them (10000 draws). p: two-sided Wilcoxon over sequences.

Mean Chamfer gain over all sequences +0.018 cm; leave-one-person-out gain: without 00145: +0.026; without 00159: +0.004; without 03331: +0.018; without 03383: +0.018 cm.

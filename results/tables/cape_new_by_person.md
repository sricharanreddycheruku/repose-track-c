| Person | Sequences | Chamfer bodyJ | Chamfer ours | Chamfer diff | Near-joint bodyJ | Near-joint ours | Near-joint diff | Vtx pen bodyJ | Vtx pen ours | Vtx pen diff | Chamfer gain [95% CI] | p | Improve/tie/worsen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00032 | 8 | 1.51 | 1.50 | +0.01 | 1.58 | 1.53 | +0.05 | 2.05 | 0.11 | +1.94 | +0.006 [-0.011, +0.028] | 7.4e-01 | 2/1/5 |
| 00122 | 8 | 1.63 | 1.61 | +0.02 | 1.77 | 1.70 | +0.07 | 2.74 | 0.15 | +2.59 | +0.021 [-0.019, +0.066] | 7.4e-01 | 3/1/4 |
| 00127 | 6 | 1.40 | 1.39 | +0.01 | 1.62 | 1.52 | +0.10 | 2.51 | 0.25 | +2.26 | +0.014 [-0.006, +0.031] | 2.2e-01 | 3/2/1 |
| 02474 | 8 | 1.65 | 1.64 | +0.02 | 1.72 | 1.70 | +0.02 | 3.41 | 0.33 | +3.09 | +0.015 [-0.016, +0.047] | 4.6e-01 | 5/0/3 |
| 03284 | 8 | 1.53 | 1.53 | +0.00 | 1.50 | 1.43 | +0.07 | 2.78 | 0.10 | +2.68 | +0.004 [-0.011, +0.018] | 7.4e-01 | 4/1/3 |
| 03394 | 8 | 1.58 | 1.55 | +0.03 | 1.53 | 1.46 | +0.07 | 2.24 | 0.33 | +1.91 | +0.033 [+0.018, +0.051] | 7.8e-03 | 8/0/0 |
| All | 46 | 1.56 | 1.54 | +0.02 | 1.62 | 1.56 | +0.06 | 2.63 | 0.21 | +2.42 | +0.016 [+0.003, +0.030] | 2.2e-02 | 25/5/16 |

Chamfer and near-joint in cm, vertex penetration in %; targets averaged within each sequence, then sequences within a person. diff = bodyJ - ours (positive: ours better). Tie: |Chamfer diff| < 0.005 cm. CI: bootstrap over the person's sequences; All: people resampled, then sequences within them (10000 draws). p: two-sided Wilcoxon over sequences.

Mean Chamfer gain over all sequences +0.016 cm; leave-one-person-out gain: without 00032: +0.018; without 00122: +0.015; without 00127: +0.016; without 02474: +0.016; without 03284: +0.018; without 03394: +0.012 cm.

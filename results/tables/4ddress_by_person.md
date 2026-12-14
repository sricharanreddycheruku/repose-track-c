| Person | Takes | Chamfer bodyJ | Chamfer ours | Chamfer diff | Near-joint bodyJ | Near-joint ours | Near-joint diff | Vtx pen bodyJ | Vtx pen ours | Vtx pen diff | Chamfer gain [95% CI] | p | Improve/tie/worsen |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 00122 | 11 | 1.64 | 1.48 | +0.16 | 1.39 | 1.05 | +0.34 | 7.87 | 0.02 | +7.85 | +0.162 [+0.097, +0.240] | 9.8e-04 | 11/0/0 |
| 00123 | 12 | 1.17 | 1.04 | +0.13 | 1.08 | 0.93 | +0.15 | 5.95 | 0.18 | +5.77 | +0.126 [+0.094, +0.165] | 4.9e-04 | 12/0/0 |
| 00134 | 15 | 1.64 | 1.54 | +0.10 | 1.41 | 1.23 | +0.18 | 11.25 | 0.04 | +11.21 | +0.102 [+0.066, +0.144] | 6.1e-05 | 15/0/0 |
| 00190 | 14 | 1.79 | 1.74 | +0.05 | 1.38 | 1.24 | +0.14 | 6.64 | 0.10 | +6.54 | +0.054 [+0.033, +0.079] | 1.2e-04 | 14/0/0 |
| All | 52 | 1.57 | 1.46 | +0.11 | 1.32 | 1.12 | +0.20 | 8.07 | 0.08 | +7.99 | +0.107 [+0.068, +0.155] | 3.5e-10 | 52/0/0 |

Chamfer and near-joint in cm, vertex penetration in %; targets averaged within each take, then takes within a person. diff = bodyJ - ours (positive: ours better). Tie: |Chamfer diff| < 0.005 cm. CI: bootstrap over the person's takes; All: people resampled, then takes within them (10000 draws). p: two-sided Wilcoxon over takes.

Mean Chamfer gain over all takes +0.107 cm; leave-one-person-out gain: without 00122: +0.093; without 00123: +0.102; without 00134: +0.110; without 00190: +0.127 cm.

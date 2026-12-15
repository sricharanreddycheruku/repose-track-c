| People | Sequences | Metric | Ours | Baseline | Baseline value | Diff [95% CI] | p |
|---|---|---|---|---|---|---|---|
| 6 new | 46 | Chamfer (cm) | 1.543 | body joints | 1.559 | -0.016 [-0.030, -0.003] | 2.2e-02 |
| 6 new | 46 | Chamfer (cm) | 1.543 | body joints + clear step | 1.522 | +0.021 [+0.005, +0.036] | 1.1e-06 |
| 6 new | 46 | Cloth pen. (%) | 0.27 | body joints | 3.99 | -3.71 [-4.28, -3.15] | 2.8e-14 |
| All 10 | 75 | Chamfer (cm) | 1.472 | body joints | 1.488 | -0.016 [-0.029, -0.003] | 2.9e-03 |
| All 10 | 75 | Chamfer (cm) | 1.472 | body joints + clear step | 1.454 | +0.018 [+0.007, +0.029] | 2.7e-09 |
| All 10 | 75 | Cloth pen. (%) | 0.26 | body joints | 3.91 | -3.65 [-4.09, -3.22] | 5.3e-14 |

Diff = ours - baseline per CAPE sequence (targets averaged within a sequence first); CI: people resampled, then sequences within them (10000 draws, seed 0 for each row); p: two-sided Wilcoxon over sequences.

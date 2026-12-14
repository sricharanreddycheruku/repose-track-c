| Method | Chamfer | P2S | Ch. joints | Vtx pen. | New pen. | Stretch |
|---|---|---|---|---|---|---|
| kNN weights + LBS | 1.04 | 1.03 | 0.70 | 8.38 | 2.56 | 10.18 |
| kNN weights + DQS | 1.16 | 1.04 | 0.70 | 7.38 | 1.68 | 10.07 |
| nearest weights + LBS | 1.04 | 1.03 | 0.70 | 8.38 | 2.53 | 9.77 |
| gated + inpainted weights, LBS | 1.01 | 1.05 | 0.70 | 8.43 | 2.58 | 7.37 |
| + body-anchored transport | 0.98 | 1.02 | 0.66 | 6.71 | 0.28 | 9.32 |
| + penetration refinement | 0.98 | 1.02 | 0.65 | 6.40 | 0.17 | 9.44 |
| + contact handling (full) | 0.98 | 1.03 | 0.66 | 6.39 | 0.16 | 8.93 |
| full, source penetration also removed | 0.99 | 1.03 | 0.66 | 0.21 | 0.16 | 10.21 |
| full, source penetration removed + cloth physics | 0.97 | 1.02 | 0.65 | 0.03 | 0.08 | 6.30 |
| Ours (full + cloth stage) | 0.99 | 1.06 | 0.69 | 1.11 | 0.05 | 4.83 |
| Ours, canonical far path | 0.97 | 1.02 | 0.65 | 0.97 | 0.08 | 6.16 |

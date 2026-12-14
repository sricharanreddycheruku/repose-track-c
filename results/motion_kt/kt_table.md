# R26D sequence mode: k_t = phys_temporal in {0, 1, 3, 6} (preset ours_ab3_f5)

## stride 2, CAPE sequences (ground truth available): 4 sequences, 613 frames per k_t

| k_t | Chamfer (cm) | P2S (cm) | Jitter | Vtx pen. (%) | Area pen. (%) | Stretch (%) | Vol. (%) | lag xcorr | lag xcorr (median) | lag reversal |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.247 | 1.176 | 0.063 | 0.239 | 2.761 | 6.093 | 1.470 | 0.0061 | 0.0011 | 0.0066 |
| 1 | 1.253 | 1.183 | 0.016 | 0.256 | 0.995 | 4.721 | 1.175 | 0.0025 | 0.0017 | 0.0021 |
| 3 | 1.254 | 1.184 | 0.012 | 0.261 | 0.937 | 4.722 | 1.153 | 0.0026 | 0.0032 | 0.0020 |
| 6 | 1.255 | 1.185 | 0.010 | 0.266 | 0.914 | 4.794 | 1.134 | 0.0023 | 0.0038 | 0.0010 |

## stride 2, wild sequences (no ground truth): 8 sequences, 1004 frames per k_t

| k_t | Jitter | Vtx pen. (%) | Area pen. (%) | Stretch (%) | Vol. (%) | lag xcorr | lag xcorr (median) | lag reversal |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.115 | 0.658 | 4.381 | 10.384 | 3.879 | 0.0198 | 0.0022 | -0.0033 |
| 1 | 0.049 | 0.682 | 2.764 | 9.130 | 3.886 | 0.0054 | 0.0014 | -0.0074 |
| 3 | 0.041 | 0.696 | 2.761 | 9.389 | 3.847 | 0.0050 | 0.0001 | -0.0079 |
| 6 | 0.037 | 0.711 | 2.781 | 9.730 | 3.820 | 0.0038 | -0.0010 | -0.0083 |

## stride 4, CAPE sequences (ground truth available): 4 sequences, 307 frames per k_t

| k_t | Chamfer (cm) | P2S (cm) | Jitter | Vtx pen. (%) | Area pen. (%) | Stretch (%) | Vol. (%) | lag xcorr | lag xcorr (median) | lag reversal |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1.242 | 1.166 | 0.178 | 0.237 | 4.908 | 7.938 | 1.949 | 0.0063 | 0.0010 | 0.0076 |
| 1 | 1.253 | 1.183 | 0.033 | 0.263 | 1.010 | 4.752 | 1.173 | 0.0014 | 0.0013 | 0.0002 |
| 3 | 1.255 | 1.185 | 0.024 | 0.271 | 0.955 | 4.797 | 1.155 | 0.0014 | 0.0020 | -0.0006 |
| 6 | 1.257 | 1.187 | 0.020 | 0.287 | 0.931 | 4.901 | 1.133 | 0.0012 | 0.0019 | -0.0001 |

## stride 4, wild sequences (no ground truth): 8 sequences, 504 frames per k_t

| k_t | Jitter | Vtx pen. (%) | Area pen. (%) | Stretch (%) | Vol. (%) | lag xcorr | lag xcorr (median) | lag reversal |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.292 | 0.654 | 5.933 | 11.935 | 3.887 | 0.0138 | 0.0017 | 0.0012 |
| 1 | 0.114 | 0.691 | 2.917 | 9.247 | 3.875 | 0.0035 | 0.0007 | -0.0028 |
| 3 | 0.097 | 0.713 | 3.013 | 9.688 | 3.828 | 0.0024 | -0.0000 | -0.0050 |
| 6 | 0.089 | 0.726 | 3.029 | 10.165 | 3.802 | 0.0028 | -0.0003 | -0.0059 |

Lag is in frames of the evaluated sequence (stride 2 or 4 source frames per step); positive = cloth behind the body.

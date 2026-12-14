# R19 guards, DEV preset rows of the min-cut rule (ours_r27_cut, ours_r27_cut9 vs ours)

Data: 55 4DD-DEV takes (14 people), 6 CAPE dev sources, 3 wild dev subjects; R27B_RULES.md guard list (4DD, CAPE, wild;
identity is not part of that list and was not run). Selector: r19_dev/select.py (unchanged), --ref ours.

```
4DD DEV people: 14 of 14, takes 55
reference ours; candidates ['ours_r27_cut', 'ours_r27_cut9']

== ours_r27_cut
  4DD DEV Chamfer diff -0.0077 cm  95% CI [-0.0261, +0.0072]  (14 people, 55 takes)
    [PASS] 4DD p2s <= +0.005: -0.0025  CI [-0.0316, +0.0159]
    [PASS] 4DD normal <= +0.0003: -0.0007  CI [-0.0014, -0.0001]
    [PASS] 4DD penetration_cloth <= +0.05: -0.1457  CI [-0.2676, -0.0481]
    [FAIL] CAPE chamfer <= +0.005: +0.0069  CI [-0.0014, +0.0150]  (6 sources)
    [FAIL] CAPE p2s <= +0.005: +0.0076  CI [+0.0004, +0.0157]  (6 sources)
    [PASS] CAPE normal <= +0.0003: -0.0004  CI [-0.0006, -0.0003]  (6 sources)
    [FAIL] wild penetration <= +0.05: +0.2200  (3 subjects)
    [PASS] wild penetration_cloth <= +0.02: -0.0051  (3 subjects)
    [FAIL] wild stretch <= +0.3: +3.3997  (3 subjects)
    [FAIL] wild volume <= +0.3: +3.3339  (3 subjects)
  all guards pass: False
  geometry track (Chamfer <= -0.01, CI upper < 0, guards): not eligible

== ours_r27_cut9
  4DD DEV Chamfer diff -0.0051 cm  95% CI [-0.0184, +0.0072]  (14 people, 55 takes)
    [PASS] 4DD p2s <= +0.005: +0.0032  CI [-0.0146, +0.0160]
    [PASS] 4DD normal <= +0.0003: -0.0004  CI [-0.0011, +0.0002]
    [PASS] 4DD penetration_cloth <= +0.05: -0.1444  CI [-0.2644, -0.0484]
    [FAIL] CAPE chamfer <= +0.005: +0.0069  CI [-0.0014, +0.0150]  (6 sources)
    [FAIL] CAPE p2s <= +0.005: +0.0075  CI [+0.0004, +0.0156]  (6 sources)
    [PASS] CAPE normal <= +0.0003: -0.0004  CI [-0.0005, -0.0003]  (6 sources)
    [FAIL] wild penetration <= +0.05: +0.2008  (3 subjects)
    [PASS] wild penetration_cloth <= +0.02: -0.0157  (3 subjects)
    [FAIL] wild stretch <= +0.3: +3.4386  (3 subjects)
    [FAIL] wild volume <= +0.3: +3.0720  (3 subjects)
  all guards pass: False
  geometry track (Chamfer <= -0.01, CI upper < 0, guards): not eligible

== decision
  geometry winner: none

FINAL CANDIDATE: none (ours stays)
```

Result: both pass every 4DD guard (4DD cloth penetration -0.146 / -0.144 points, CI upper < 0) but fail CAPE Chamfer
(+0.0069 cm) and P2S (+0.0076 cm), and wild M1 (+0.22 / +0.20 points), stretch (+3.40 / +3.44) and volume (+3.33 / +3.07).
The bench rule failed too (bench_dev.md). PROPOSED DEFAULT: no; opt-in mode with these measured costs.

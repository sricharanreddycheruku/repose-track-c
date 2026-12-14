# Contact bench, DEV (min-cut rule vs comparators; same shells and labels)

DEV takes 55 of 55 run, people 14; labelled false 4132, intact 2608. Rates pooled over takes; 95% two-level person bootstrap (2000 draws, seed 0).

| method | false removed | intact damaged | J | J 95% CI | wrong side | local stretch | pen near |
|---|---|---|---|---|---|---|---|
| none | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0.277 | 37.44 | 0.59 |
| abd | 0.000 | 0.000 | +0.000 | [+0.000, +0.000] | 0.278 | 37.10 | 0.59 |
| parts | 0.009 | 0.000 | +0.009 | [+0.000, +0.033] | 0.277 | 37.57 | 0.60 |
| old | 0.826 | 0.741 | +0.085 | [-0.065, +0.236] | 0.274 | 17.68 | 1.60 |
| r26 | 0.365 | 0.424 | -0.059 | [-0.212, +0.092] | 0.276 | 31.57 | 0.77 |
| cut | 0.037 | 0.016 | +0.020 | [-0.019, +0.067] | 0.279 | 35.61 | 0.71 |
| cut9 | 0.067 | 0.056 | +0.011 | [-0.059, +0.075] | 0.278 | 35.31 | 0.73 |
| geo | 0.152 | 0.096 | +0.056 | [-0.083, +0.213] | 0.278 | 33.80 | 0.64 |
| geob | 0.306 | 0.210 | +0.096 | [-0.069, +0.252] | 0.278 | 32.69 | 0.64 |
| geo20 | 0.577 | 0.461 | +0.116 | [-0.073, +0.289] | 0.277 | 27.76 | 0.61 |
| geo20w | 0.696 | 0.517 | +0.179 | [-0.001, +0.344] | 0.276 | 19.88 | 0.65 |

Best comparator on DEV: old (J +0.085).

**cut**: J - J_old = -0.064 [-0.216, +0.087] -> rule 1 FAIL; safety (deleted faces without a zone corner 0) PASS; no leakage (leaks 0, w_min 0.00e+00, row-sum err 4.4e-16, takes with a negative used conductance 0) PASS; unseeded components 0 (0 vertices, fallback); zone components cut/joined/kept 8/227/8, deleted faces 922.

**cut9**: J - J_old = -0.073 [-0.208, +0.075] -> rule 1 FAIL; safety (deleted faces without a zone corner 0) PASS; no leakage (leaks 0, w_min 0.00e+00, row-sum err 4.4e-16, takes with a negative used conductance 0) PASS; unseeded components 0 (0 vertices, fallback); zone components cut/joined/kept 22/259/12, deleted faces 2249.

VERDICT: none eligible (best candidate cut J +0.020 vs old +0.085). PROPOSED DEFAULT: no (needs the R19 guards on DEV preset rows; the main chat decides).

R28: second DEV selection round (rules R28B_RULES.md, written after the R27 rows and a DEV diagnosis; the HELD confirm decides later).

**geob**: J - J_old = +0.011 [-0.177, +0.198] -> rule 1 FAIL; safety (deleted faces without a zone corner 0) PASS; no leakage (leaks 0, w_min 0.00e+00, row-sum err 4.4e-16, takes with a negative used conductance 0) PASS; unseeded components 14 (42 vertices, fallback); zone components cut/joined/kept 111/0/49, deleted faces 7831.

**geo20**: J - J_old = +0.032 [-0.156, +0.211] -> rule 1 FAIL; safety (deleted faces without a zone corner 0) PASS; no leakage (leaks 0, w_min 0.00e+00, row-sum err 4.4e-16, takes with a negative used conductance 0) PASS; unseeded components 35 (110 vertices, fallback); zone components cut/joined/kept 209/0/103, deleted faces 15684.

**geo20w**: J - J_old = +0.094 [-0.098, +0.283] -> rule 1 FAIL; safety (deleted faces without a zone corner 0) PASS; no leakage (leaks 0, w_min 0.00e+00, row-sum err 4.4e-16, takes with a negative used conductance 0) PASS; unseeded components 60 (188 vertices, fallback); zone components cut/joined/kept 160/0/231, deleted faces 23010. Not eligible: removes skirt wall faces in tests/test_mincut.py.

**geo**: J - J_old = -0.028 [-0.177, +0.119] -> rule 1 FAIL; safety (deleted faces without a zone corner 0) PASS; no leakage (leaks 0, w_min 0.00e+00, row-sum err 4.4e-16, takes with a negative used conductance 0) PASS; unseeded components 5 (15 vertices, fallback); zone components cut/joined/kept 47/64/49, deleted faces 4133.

VERDICT R28: none eligible (best candidate geo20w J +0.179 vs old +0.085). PROPOSED DEFAULT: no (needs the R19 guards on DEV preset rows; the main chat decides).

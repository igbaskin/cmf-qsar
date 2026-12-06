# Is an interface an object of its own? Bilayers of two-dimensional materials (plan item M16)

4,171 bilayers of 350 monolayers from the van der Waals Bilayer Database (4 to 84 stackings of each monolayer). The label is the interlayer binding energy in meV per square angstrom. Every fold holds out whole monolayers. The measure is q² (the cross-validated share of the variance that a model explains); intervals (95 %) resample monolayers.

The binding energy varies between materials (standard deviation of the monolayer means 9.36) and between the stackings of one material (standard deviation 2.38).

## Target: binding energy

| Description | q² | Root mean squared error | Monolayers whose strongest-bound stacking is named (chance) |
|---|---:|---:|---:|
| (i) plain cell | +0.252 | 6.873 | 0.18 (0.13) |
| (i) plain cell, row length kept | +0.434 | 5.976 | 0.19 (0.13) |
| (ii) declared normal | +0.028 | 7.830 | 0.47 (0.13) |
| (ii) declared normal, row length kept | -0.146 | 8.502 | 0.51 (0.13) |
| (iii) difference field | +0.017 | 7.881 | 0.24 (0.13) |
| (iii) difference field, row length kept | -0.010 | 7.985 | 0.27 (0.13) |
| (iv) field on the dividing surface | +0.669 | 4.571 | 0.66 (0.13) |
| reference | +0.410 | 6.103 | 0.68 (0.13) |
| reference + (i) | +0.282 | 6.731 | 0.63 (0.13) |
| reference + (ii) | +0.427 | 6.016 | 0.72 (0.13) |
| reference + (iii) | +0.384 | 6.236 | 0.63 (0.13) |
| reference + (iv) | +0.484 | 5.707 | 0.70 (0.13) |

| Comparison | Folds | Difference in q² (95 % interval) | Answer |
|---|---|---|---|
| reference + (ii) against reference | set 1 | +0.025 [-0.011, +0.057] | not decided |
| reference + (iii) against reference | set 1 | -0.018 [-0.042, -0.001] | not decided |
| reference + (iv) against reference | set 1 | +0.074 [+0.018, +0.134] | helps |
| reference + (i) against reference | set 1 | -0.108 [-0.221, -0.027] | is worse |
| reference + (ii) against reference + (i) | set 1 | +0.133 [+0.040, +0.246] | helps |
| reference + (iii) against reference + (i) | set 1 | +0.090 [+0.009, +0.192] | helps |
| (ii) declared normal against (i) plain cell | set 1 | -0.151 [-0.514, +0.214] | not decided |
| (iii) difference field against (i) plain cell | set 1 | -0.255 [-0.428, +0.004] | not decided |
| (i) plain cell against reference | set 1 | -0.176 [-0.497, +0.012] | not decided |
| reference + (ii) against reference | set 2 | +0.011 [-0.036, +0.049] | not decided |
| reference + (iii) against reference | set 2 | -0.012 [-0.034, +0.003] | not decided |
| reference + (iv) against reference | set 2 | +0.055 [+0.000, +0.111] | helps |
| reference + (i) against reference | set 2 | -0.123 [-0.267, -0.029] | is worse |
| reference + (ii) against reference + (i) | set 2 | +0.134 [+0.035, +0.253] | helps |
| reference + (iii) against reference + (i) | set 2 | +0.111 [+0.017, +0.247] | helps |
| (ii) declared normal against (i) plain cell | set 2 | -0.213 [-0.579, +0.160] | not decided |
| (iii) difference field against (i) plain cell | set 2 | -0.213 [-0.400, +0.059] | not decided |
| (i) plain cell against reference | set 2 | -0.262 [-0.583, -0.082] | is worse |

## Target: stacking effect

| Description | q² | Root mean squared error | Monolayers whose strongest-bound stacking is named (chance) |
|---|---:|---:|---:|
| (i) plain cell | +0.022 | 2.359 | 0.23 (0.13) |
| (i) plain cell, row length kept | +0.017 | 2.365 | 0.33 (0.13) |
| (ii) declared normal | +0.283 | 2.018 | 0.57 (0.13) |
| (ii) declared normal, row length kept | -0.239 | 2.653 | 0.59 (0.13) |
| (iii) difference field | +0.417 | 1.821 | 0.32 (0.13) |
| (iii) difference field, row length kept | +0.424 | 1.809 | 0.41 (0.13) |
| (iv) field on the dividing surface | +0.266 | 2.042 | 0.46 (0.13) |
| reference | -0.078 | 2.476 | 0.68 (0.13) |
| reference + (i) | -0.077 | 2.475 | 0.63 (0.13) |
| reference + (ii) | -0.364 | 2.785 | 0.70 (0.13) |
| reference + (iii) | +0.104 | 2.257 | 0.61 (0.13) |
| reference + (iv) | +0.192 | 2.143 | 0.69 (0.13) |

| Comparison | Folds | Difference in q² (95 % interval) | Answer |
|---|---|---|---|
| reference + (ii) against reference | set 1 | -0.244 [-0.472, +0.009] | not decided |
| reference + (iii) against reference | set 1 | +0.135 [+0.095, +0.181] | helps |
| reference + (iv) against reference | set 1 | +0.243 [+0.025, +0.479] | helps |
| reference + (i) against reference | set 1 | -0.026 [-0.199, +0.163] | not decided |
| reference + (ii) against reference + (i) | set 1 | -0.218 [-0.413, -0.027] | is worse |
| reference + (iii) against reference + (i) | set 1 | +0.161 [-0.028, +0.337] | not decided |
| (ii) declared normal against (i) plain cell | set 1 | +0.310 [+0.062, +0.522] | helps |
| (iii) difference field against (i) plain cell | set 1 | +0.400 [+0.285, +0.487] | helps |
| (i) plain cell against reference | set 1 | -0.021 [-0.217, +0.207] | not decided |
| reference + (ii) against reference | set 2 | -0.202 [-0.448, +0.103] | not decided |
| reference + (iii) against reference | set 2 | +0.169 [+0.104, +0.255] | helps |
| reference + (iv) against reference | set 2 | +0.210 [-0.020, +0.490] | not decided |
| reference + (i) against reference | set 2 | +0.011 [-0.181, +0.227] | not decided |
| reference + (ii) against reference + (i) | set 2 | -0.213 [-0.389, -0.033] | is worse |
| reference + (iii) against reference + (i) | set 2 | +0.158 [-0.008, +0.319] | not decided |
| (ii) declared normal against (i) plain cell | set 2 | +0.391 [+0.176, +0.569] | helps |
| (iii) difference field against (i) plain cell | set 2 | +0.401 [+0.281, +0.492] | helps |
| (i) plain cell against reference | set 2 | -0.039 [-0.260, +0.232] | not decided |

## Kernel correlation with the plain cell

| Description | Correlation of the kernel entries with description (i) |
|---|---:|
| (ii) declared normal | +0.705 |
| (iii) difference field | +0.086 |
| (iv) field on the dividing surface | +0.336 |

## The gate

| Target | Description added to the reference | (a) beats the reference (folds 1, 2) | (b) beats the plain cell (folds 1, 2) | (c) all four hold |
|---|---|---|---|---|
| binding energy | (ii) | not decided, not decided | helps, helps | no |
| binding energy | (iii) | not decided, not decided | helps, helps | no |
| stacking effect | (ii) | not decided, not decided | is worse, is worse | no |
| stacking effect | (iii) | helps, helps | not decided, not decided | no |

Parts passed, of 4 tries: (a) 1, (b) 2, (a), (b) and (c) together 0.

**Gate of item M16: not met.** Finding: an interface is a periodic cell and the kernel already sees it.

Rule: a difference helps if its interval lies wholly above zero, does not help if it lies inside plus or minus 0.02, and is worse if it lies wholly below minus 0.02; otherwise it is not decided.

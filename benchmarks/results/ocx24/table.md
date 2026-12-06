# A catalytic curve as one object: electrodes of the Open Catalyst Experiments 2024 (plan item EC9)

56 electrodes of 52 compositions, each with the voltage and the Faradaic efficiencies at 50, 100, 150, 200 and 300 mA per cm2 and an X-ray diffraction fit to known crystal phases. The set is small, because the structures of 136 other electrodes could not be fetched. Every fold holds out whole compositions. The measure is q² (the cross-validated share of the variance that a model explains); intervals (95 %) resample compositions.

Correlation of the kernel of the fields with the kernel of the composition: +0.260.

## Target: efficiency of carbon monoxide

Part B, a new catalyst (all five current densities known for the others):

| Model | q² | Root mean squared error |
|---|---:|---:|
| composition | +0.768 | 10.397 |
| composition + fields | +0.749 | 10.804 |
| fields | +0.290 | 18.176 |
| mean curve | +0.149 | 19.900 |

Part A, a new current density (150 and 200; fitted at 50, 100 and 300):

| Model | q² | Root mean squared error |
|---|---:|---:|
| mean curve | -0.064 | 20.939 |
| product kernel | +0.671 | 11.640 |
| product kernel, composition + fields | +0.632 | 12.314 |
| separate models | +0.610 | 12.676 |
| separate models, composition + fields | +0.569 | 13.333 |

| Part | Comparison | Folds | Difference in q² (95 % interval) | Answer |
|---|---|---|---|---|
| A | product kernel against separate models | set 1 | +0.061 [+0.003, +0.106] | helps |
| A | product kernel, composition + fields against separate models, composition + fields | set 1 | +0.063 [+0.022, +0.110] | helps |
| A | product kernel against mean curve | set 1 | +0.735 [+0.544, +0.934] | helps |
| A | product kernel against separate models | set 2 | +0.075 [+0.015, +0.123] | helps |
| A | product kernel, composition + fields against separate models, composition + fields | set 2 | +0.057 [-0.008, +0.116] | not decided |
| A | product kernel against mean curve | set 2 | +0.744 [+0.568, +0.940] | helps |
| B | composition + fields against composition | set 1 | -0.019 [-0.076, +0.065] | not decided |
| B | fields against composition | set 1 | -0.477 [-0.872, -0.151] | is worse |
| B | composition against mean curve | set 1 | +0.618 [+0.462, +0.745] | helps |
| B | composition + fields against composition | set 2 | -0.058 [-0.117, +0.010] | not decided |
| B | fields against composition | set 2 | -0.435 [-0.729, -0.161] | is worse |
| B | composition against mean curve | set 2 | +0.643 [+0.492, +0.767] | helps |

## Target: efficiency of hydrogen

Part B, a new catalyst (all five current densities known for the others):

| Model | q² | Root mean squared error |
|---|---:|---:|
| composition | +0.524 | 14.877 |
| composition + fields | +0.498 | 15.276 |
| fields | +0.235 | 18.857 |
| mean curve | +0.101 | 20.439 |

Part A, a new current density (150 and 200; fitted at 50, 100 and 300):

| Model | q² | Root mean squared error |
|---|---:|---:|
| mean curve | -0.090 | 22.350 |
| product kernel | +0.422 | 16.282 |
| product kernel, composition + fields | +0.384 | 16.807 |
| separate models | +0.367 | 17.039 |
| separate models, composition + fields | +0.387 | 16.760 |

| Part | Comparison | Folds | Difference in q² (95 % interval) | Answer |
|---|---|---|---|---|
| A | product kernel against separate models | set 1 | +0.055 [-0.038, +0.127] | not decided |
| A | product kernel, composition + fields against separate models, composition + fields | set 1 | -0.003 [-0.122, +0.092] | not decided |
| A | product kernel against mean curve | set 1 | +0.512 [+0.266, +0.766] | helps |
| A | product kernel against separate models | set 2 | +0.058 [+0.006, +0.103] | helps |
| A | product kernel, composition + fields against separate models, composition + fields | set 2 | +0.031 [-0.061, +0.118] | not decided |
| A | product kernel against mean curve | set 2 | +0.524 [+0.299, +0.750] | helps |
| B | composition + fields against composition | set 1 | -0.026 [-0.156, +0.092] | not decided |
| B | fields against composition | set 1 | -0.289 [-0.662, +0.033] | not decided |
| B | composition against mean curve | set 1 | +0.423 [+0.217, +0.617] | helps |
| B | composition + fields against composition | set 2 | -0.035 [-0.163, +0.088] | not decided |
| B | fields against composition | set 2 | -0.310 [-0.592, -0.064] | is worse |
| B | composition against mean curve | set 2 | +0.433 [+0.238, +0.612] | helps |

## Target: voltage

Part B, a new catalyst (all five current densities known for the others):

| Model | q² | Root mean squared error |
|---|---:|---:|
| composition | +0.844 | 0.119 |
| composition + fields | +0.780 | 0.141 |
| fields | +0.711 | 0.162 |
| mean curve | +0.796 | 0.136 |

Part A, a new current density (150 and 200; fitted at 50, 100 and 300):

| Model | q² | Root mean squared error |
|---|---:|---:|
| mean curve | +0.177 | 0.138 |
| product kernel | +0.414 | 0.116 |
| product kernel, composition + fields | +0.266 | 0.130 |
| separate models | +0.462 | 0.111 |
| separate models, composition + fields | +0.439 | 0.114 |

| Part | Comparison | Folds | Difference in q² (95 % interval) | Answer |
|---|---|---|---|---|
| A | product kernel against separate models | set 1 | -0.048 [-0.133, +0.008] | not decided |
| A | product kernel, composition + fields against separate models, composition + fields | set 1 | -0.172 [-0.351, -0.046] | is worse |
| A | product kernel against mean curve | set 1 | +0.237 [-0.011, +0.435] | not decided |
| A | product kernel against separate models | set 2 | -0.048 [-0.173, +0.027] | not decided |
| A | product kernel, composition + fields against separate models, composition + fields | set 2 | -0.072 [-0.179, +0.007] | not decided |
| A | product kernel against mean curve | set 2 | +0.254 [-0.006, +0.463] | not decided |
| B | composition + fields against composition | set 1 | -0.064 [-0.119, -0.005] | not decided |
| B | fields against composition | set 1 | -0.133 [-0.214, -0.042] | is worse |
| B | composition against mean curve | set 1 | +0.048 [-0.042, +0.124] | not decided |
| B | composition + fields against composition | set 2 | -0.036 [-0.079, +0.013] | not decided |
| B | fields against composition | set 2 | -0.100 [-0.174, -0.029] | is worse |
| B | composition against mean curve | set 2 | +0.062 [-0.019, +0.137] | not decided |

## The gate

| Target | (a) one model of the curve beats separate models (folds 1, 2) | (b) fields add to the composition (folds 1, 2) | (c) all four hold |
|---|---|---|---|
| voltage | not decided, not decided | not decided, not decided | no |
| efficiency of hydrogen | not decided, helps | not decided, not decided | no |
| efficiency of carbon monoxide | helps, helps | not decided, not decided | no |

Parts passed, of 3 targets: (a) 1, (b) 0, (a), (b) and (c) together 0.

**Gate of item EC9: not met.** Finding: the curve is modelled as a whole, but the fields add nothing to the composition.

Rule: a difference helps if its interval lies wholly above zero, does not help if it lies inside plus or minus 0.02, and is worse if it lies wholly below minus 0.02; otherwise it is not decided.

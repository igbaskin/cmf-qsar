# A flow on the landmark features as the density of a series (ND12)

Risk-coverage efficiency of each estimate of the error of the ridge model (1: the ordering the errors give; 0: no better than ignoring the estimate), on 1,000 held-out molecules, mean over 10 repeats. Each repeat draws its own test molecules and nested training sets. "Best one-class" is, at each size, the one-class score with the highest mean efficiency.

## COMPAS-1D

| training molecules | test RMSE (eV) | GP variance | best one-class (which) | Gaussian, 8 axes | flow | flow, 4 axes | flow, 16 axes | flow, no distance | random |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 0.279 | +0.069 | +0.140 (distance to the 5th neighbour) | +0.159 | +0.159 | +0.112 | +0.090 | +0.146 | +0.010 |
| 100 | 0.263 | +0.043 | +0.132 (distance to the centroid) | +0.177 | +0.177 | +0.080 | +0.115 | +0.179 | +0.004 |
| 200 | 0.250 | +0.020 | +0.137 (distance to the centroid) | +0.187 | +0.179 | +0.105 | +0.132 | +0.178 | -0.004 |
| 400 | 0.226 | -0.037 | +0.126 (distance to the centroid) | +0.163 | +0.157 | +0.125 | +0.108 | +0.174 | -0.004 |
| 800 | 0.209 | -0.023 | +0.141 (distance to the centroid) | +0.165 | +0.041 | +0.025 | -0.041 | +0.053 | -0.018 |
| 1600 | 0.191 | +0.042 | +0.152 (distance to the centroid) | +0.155 | +0.032 | -0.027 | -0.043 | -0.024 | -0.011 |
| 3200 | 0.173 | +0.038 | +0.146 (distance to the centroid) | +0.154 | -0.005 | +0.000 | -0.040 | -0.023 | -0.010 |

Paired difference in efficiency over the repeats, with the 95 % bootstrap interval. The flow passes at a size when both of its first two differences lie above zero.

| training molecules | flow minus GP variance | flow minus best one-class | flow passes | flow minus Gaussian | share of fits where the flow beat the Gaussian on its held-out tenth |
|---:|---|---|:---:|---|---:|
| 50 | +0.090 [+0.056, +0.125] | +0.019 [-0.014, +0.052] | no | +0.000 [+0.000, +0.000] | 0% |
| 100 | +0.134 [+0.105, +0.163] | +0.045 [+0.016, +0.077] | yes | +0.000 [+0.000, +0.000] | 0% |
| 200 | +0.158 [+0.114, +0.198] | +0.041 [+0.010, +0.072] | yes | -0.008 [-0.021, +0.000] | 20% |
| 400 | +0.193 [+0.157, +0.231] | +0.030 [+0.003, +0.054] | yes | -0.006 [-0.016, +0.002] | 80% |
| 800 | +0.064 [+0.027, +0.104] | -0.100 [-0.147, -0.055] | no | -0.124 [-0.170, -0.076] | 100% |
| 1600 | -0.010 [-0.055, +0.038] | -0.120 [-0.173, -0.065] | no | -0.123 [-0.183, -0.059] | 100% |
| 3200 | -0.043 [-0.067, -0.016] | -0.152 [-0.173, -0.131] | no | -0.159 [-0.180, -0.137] | 100% |

## COMPAS-2D

| training molecules | test RMSE (eV) | GP variance | best one-class (which) | Gaussian, 8 axes | flow | flow, 4 axes | flow, 16 axes | flow, no distance | random |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 0.643 | +0.079 | +0.121 (distance to the centroid) | +0.039 | +0.039 | +0.026 | +0.056 | +0.033 | +0.011 |
| 100 | 0.600 | +0.051 | +0.113 (distance to the centroid) | +0.046 | +0.046 | +0.014 | +0.067 | +0.056 | +0.013 |
| 200 | 0.557 | +0.038 | +0.120 (distance to the centroid) | +0.064 | +0.064 | +0.035 | +0.087 | +0.064 | +0.002 |
| 400 | 0.535 | +0.024 | +0.127 (distance to the centroid) | +0.073 | +0.074 | +0.054 | +0.089 | +0.073 | +0.005 |
| 800 | 0.521 | +0.009 | +0.128 (distance to the centroid) | +0.078 | +0.078 | +0.063 | +0.063 | +0.072 | +0.006 |
| 1600 | 0.507 | -0.008 | +0.130 (distance to the centroid) | +0.083 | +0.064 | +0.063 | +0.050 | +0.070 | +0.011 |
| 3200 | 0.501 | -0.016 | +0.136 (distance to the centroid) | +0.084 | +0.065 | +0.058 | +0.050 | +0.061 | +0.014 |

Paired difference in efficiency over the repeats, with the 95 % bootstrap interval. The flow passes at a size when both of its first two differences lie above zero.

| training molecules | flow minus GP variance | flow minus best one-class | flow passes | flow minus Gaussian | share of fits where the flow beat the Gaussian on its held-out tenth |
|---:|---|---|:---:|---|---:|
| 50 | -0.040 [-0.070, -0.009] | -0.082 [-0.106, -0.059] | no | +0.000 [+0.000, +0.000] | 0% |
| 100 | -0.006 [-0.038, +0.026] | -0.067 [-0.088, -0.044] | no | +0.000 [+0.000, +0.000] | 0% |
| 200 | +0.027 [-0.006, +0.057] | -0.056 [-0.073, -0.038] | no | +0.000 [+0.000, +0.000] | 10% |
| 400 | +0.050 [+0.011, +0.088] | -0.053 [-0.076, -0.029] | no | +0.001 [-0.000, +0.003] | 30% |
| 800 | +0.069 [+0.041, +0.094] | -0.050 [-0.070, -0.031] | no | +0.000 [-0.025, +0.023] | 100% |
| 1600 | +0.072 [+0.040, +0.105] | -0.066 [-0.083, -0.044] | no | -0.018 [-0.049, +0.015] | 100% |
| 3200 | +0.080 [+0.050, +0.112] | -0.071 [-0.095, -0.047] | no | -0.020 [-0.066, +0.027] | 100% |

## COMPAS-3D

| training molecules | test RMSE (eV) | GP variance | best one-class (which) | Gaussian, 8 axes | flow | flow, 4 axes | flow, 16 axes | flow, no distance | random |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 50 | 0.414 | -0.060 | +0.004 (distance from the kernel-PCA subspace) | -0.015 | -0.016 | -0.026 | -0.009 | -0.016 | -0.014 |
| 100 | 0.385 | -0.066 | +0.006 (distance from the kernel-PCA subspace) | -0.023 | -0.021 | -0.046 | -0.026 | -0.022 | -0.012 |
| 200 | 0.367 | -0.024 | +0.014 (distance to the 5th neighbour) | -0.009 | +0.005 | -0.016 | +0.007 | -0.010 | -0.005 |
| 400 | 0.343 | -0.041 | +0.005 (distance to the centroid) | -0.001 | +0.017 | -0.029 | +0.011 | -0.011 | -0.014 |
| 800 | 0.323 | -0.038 | +0.020 (distance to the centroid) | +0.017 | +0.014 | -0.036 | -0.010 | +0.001 | -0.024 |
| 1600 | 0.307 | -0.056 | +0.014 (distance to the centroid) | -0.005 | -0.013 | -0.056 | -0.049 | -0.014 | -0.023 |
| 3200 | 0.296 | -0.030 | +0.026 (one-class GP) | +0.005 | -0.026 | -0.042 | -0.024 | +0.002 | -0.029 |

Paired difference in efficiency over the repeats, with the 95 % bootstrap interval. The flow passes at a size when both of its first two differences lie above zero.

| training molecules | flow minus GP variance | flow minus best one-class | flow passes | flow minus Gaussian | share of fits where the flow beat the Gaussian on its held-out tenth |
|---:|---|---|:---:|---|---:|
| 50 | +0.044 [+0.019, +0.074] | -0.020 [-0.062, +0.025] | no | -0.000 [-0.001, +0.000] | 10% |
| 100 | +0.045 [+0.021, +0.071] | -0.027 [-0.053, +0.001] | no | +0.002 [+0.000, +0.005] | 10% |
| 200 | +0.028 [-0.008, +0.068] | -0.009 [-0.044, +0.022] | no | +0.014 [-0.006, +0.040] | 80% |
| 400 | +0.057 [+0.026, +0.091] | +0.012 [-0.009, +0.032] | no | +0.017 [-0.004, +0.039] | 100% |
| 800 | +0.052 [+0.017, +0.086] | -0.006 [-0.030, +0.017] | no | -0.004 [-0.034, +0.026] | 100% |
| 1600 | +0.043 [+0.007, +0.076] | -0.028 [-0.056, -0.003] | no | -0.009 [-0.037, +0.017] | 100% |
| 3200 | +0.004 [-0.035, +0.040] | -0.052 [-0.096, -0.011] | no | -0.031 [-0.059, -0.007] | 100% |

## The gate

* 1D: the flow passes at no size from which it keeps passing.
* 2D: the flow passes at no size from which it keeps passing.
* 3D: the flow passes at no size from which it keeps passing.

**The gate is not met.** The flow passes from some size on 0 of 3 sets; the gate needs two of the three.

The same test for the Gaussian density on the same coordinates: 1D never, 2D never, 3D never. Where the Gaussian passes as the flow does, the density helps and the flow adds nothing to it; the column "flow minus Gaussian" is the direct comparison.

## Trained on small molecules, tested on larger ones

Mean efficiency over three flow seeds; not part of the gate.

| set | test rings | training molecules | test RMSE (eV) | GP variance | best one-class | Gaussian, 8 axes | flow |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1D | 8 | 179 | 0.269 | +0.185 | +0.189 (distance from the kernel-PCA subspace) | +0.080 | +0.055 |
| 1D | 9 | 619 | 0.251 | +0.264 | +0.202 (distance to the centroid) | +0.100 | +0.081 |
| 1D | 10 | 2270 | 0.282 | +0.419 | +0.346 (distance to the centroid) | +0.236 | +0.160 |
| 2D | 8 | 2910 | 0.522 | +0.144 | +0.208 (distance to the centroid) | +0.108 | +0.084 |
| 2D | 9 | 3200 | 0.494 | +0.059 | +0.097 (distance to the centroid) | +0.015 | +0.074 |
| 2D | 10 | 3200 | 0.507 | -0.017 | +0.080 (1-SVM) | +0.026 | +0.069 |
| 3D | 8 | 87 | 0.458 | +0.087 | +0.130 (distance to the centroid) | +0.188 | +0.199 |
| 3D | 9 | 416 | 0.408 | +0.012 | +0.129 (distance from the kernel-PCA subspace) | +0.061 | +0.092 |
| 3D | 10 | 1953 | 0.384 | +0.018 | +0.112 (distance to the centroid) | +0.037 | +0.048 |

## The eight Sutherland series (small training sets)

Five random 70/30 splits per series, the protocol of the error-estimate benchmark. Not part of the gate; a flow is not expected to work on so few molecules.

| series | molecules | GP variance | best one-class | Gaussian, 8 axes | flow |
|---|---:|---:|---:|---:|---:|
| ACE | 114 | +0.062 | +0.088 (distance from the kernel-PCA subspace) | -0.078 | -0.002 |
| AChE | 111 | +0.380 | +0.423 (distance from the kernel-PCA subspace) | +0.128 | +0.193 |
| BZR | 147 | +0.214 | +0.261 (one-class GP) | +0.151 | +0.209 |
| COX2 | 282 | +0.125 | +0.090 (distance to the centroid) | -0.116 | -0.056 |
| DHFR | 361 | +0.315 | +0.263 (distance from the kernel-PCA subspace) | +0.125 | +0.225 |
| GPB | 66 | +0.213 | +0.287 (1-SVM) | +0.022 | +0.074 |
| THER | 76 | -0.057 | -0.054 (1-SVM) | -0.008 | -0.008 |
| THR | 88 | +0.329 | +0.398 (one-class GP) | +0.202 | +0.201 |
| **mean** |  | **+0.198** | **+0.220** | **+0.053** | **+0.105** |



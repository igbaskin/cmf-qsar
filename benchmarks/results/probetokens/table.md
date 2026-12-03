# Learned probe tokens (plan item ND4c)

A probe is a Gaussian in the frame of the superposition. The response of a molecule at a probe is the overlap of its field with the Gaussian. A ridge regression reads the responses of all fields at all probes. Here the training moves the probes and changes their widths (`cmfqsar/probetokens.py`). The question is whether moving the probes improves the model compared with the same probes left where they start. The number of probes is chosen so that the model has about as many columns as ND14a has landmark molecules. The sets, the splits, the attenuations and the objective are those of ND14a. Every score is on the test rows. The rows of ND14a are copied from its result files for the same test rows.

## COMPAS-1D (8678 molecules, 5 seeds, 111 probes in each of 9 fields)

The gap between the highest occupied and the lowest unoccupied orbital, in eV. Mean ± standard deviation over the seeds.

| Model | Test R² | Mean absolute error, eV |
|---|---:|---:|
| ND14a: fixed amplitudes | +0.863 ± 0.012 | 0.114 ± 0.003 |
| ND14a: one amplitude per atom | +0.918 ± 0.012 | 0.085 ± 0.003 |
| fixed probes | +0.449 ± 0.857 | 0.112 ± 0.008 |
| trained probes | -0.932 ± 3.629 | 0.113 ± 0.014 |
| trained probes, two layers | +0.856 ± 0.142 | 0.083 ± 0.004 |

### Paired differences on COMPAS-1D

Difference of the absolute error on the same test molecules, in eV, with a 95 % bootstrap interval. A negative value means that the first model has the smaller error.

| Number | Comparison | Difference, eV |
|---:|---|---:|
| 1 | trained probes against fixed probes | +0.0021 [-0.0034, +0.0121] (includes zero) |
| 2 | trained probes against ND14a: one amplitude per atom | +0.0294 [+0.0194, +0.0476] |
| 3 | trained probes against ND14a: fixed amplitudes | +0.0021 [-0.0075, +0.0202] (includes zero) |
| 4 | fixed probes against ND14a: fixed amplitudes | +0.0000 [-0.0048, +0.0086] (includes zero) |
| 5 | trained probes, two layers against trained probes | -0.0308 [-0.0463, -0.0222] |
| 6 | trained probes, two layers against ND14a: one amplitude per atom | -0.0014 [-0.0044, +0.0024] (includes zero) |

### What the training changed on COMPAS-1D

The criterion is the out-of-fold squared error inside the training part, divided by the variance of the activity. The validation error is in eV.

| Model | Numbers trained | Criterion at the start | Criterion of the kept model | Validation RMSE at the start | Validation RMSE of the kept model | Share of the trainings in which early stopping kept the start | Evaluations | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ND14a: fixed amplitudes | 0 | 0.1402 | 0.1371 | 0.1474 | 0.1455 | 20 % | 11 | 42 |
| ND14a: one amplitude per atom | 1428 | 0.1402 | 0.0775 | 0.1474 | 0.1119 | 0 % | 39 | 2398 |
| fixed probes | 1 | 0.1488 | 0.2390 | 0.1543 | 0.1381 | 0 % | 9 | 42 |
| trained probes | 445 | 0.1488 | 0.1287 | 0.1543 | 0.1381 | 0 % | 37 | 443 |
| trained probes, two layers | 32445 | 0.1488 | 0.0687 | 0.1543 | 0.1061 | 0 % | 35 | 438 |

How far the training moved the probes (all fields share the probes):

| Model | Mean move of a centre, angstrom | Largest move, angstrom | Share of the centres that moved more than 1 angstrom | Smallest width factor | Largest width factor |
|---|---:|---:|---:|---:|---:|
| trained probes | 0.61 | 3.99 | 20 % | 0.22 | 4.48 |
| trained probes, two layers | 0.32 | 2.54 | 4 % | 0.22 | 4.48 |

## The Sutherland series (8 series, 10 seeds each)

Every training molecule is a landmark in ND14a. The number of probes is the number of training molecules divided by 5, in each of the 5 fields. Test R², mean over the seeds. The column before the last is the mean over the series. The last column is the median over all splits of all series. The series of the gate is DHFR, named before any run.

| Model | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | Mean over the series | Median over all splits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ND14a: fixed amplitudes | +0.631 | +0.332 | +0.135 | +0.486 | +0.645 | +0.450 | +0.275 | +0.443 | +0.425 | +0.522 |
| ND14a: one amplitude per atom | +0.666 | +0.307 | +0.189 | +0.480 | +0.649 | +0.411 | +0.440 | +0.475 | +0.452 | +0.538 |
| fixed probes | +0.619 | +0.092 | +0.184 | +0.420 | +0.511 | +0.338 | +0.106 | +0.126 | +0.299 | +0.369 |
| trained probes | +0.592 | -0.389 | +0.105 | +0.367 | +0.537 | +0.149 | -0.051 | +0.056 | +0.171 | +0.382 |
| trained probes, two layers | +0.560 | -0.274 | +0.049 | +0.384 | +0.552 | +0.192 | -0.282 | -0.005 | +0.147 | +0.376 |

### Paired differences on the Sutherland series

Difference of the absolute error on the same test molecules, in units of the activity (the negative decimal logarithm of a concentration), with a 95 % bootstrap interval. A negative value means that the first model has the smaller error.

| Number | Comparison | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | Series better | Series worse |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | trained probes against fixed probes | +0.090 [+0.003, +0.178] | +0.082 [-0.075, +0.258] | +0.019 [-0.032, +0.071] | +0.006 [-0.031, +0.046] | -0.003 [-0.040, +0.033] | +0.019 [-0.043, +0.083] | -0.122 [-0.331, +0.088] | -0.004 [-0.091, +0.090] | 0 | 1 |
| 2 | trained probes against ND14a: one amplitude per atom | +0.228 [+0.090, +0.354] | +0.222 [+0.068, +0.388] | +0.007 [-0.048, +0.062] | +0.042 [+0.001, +0.089] | +0.128 [+0.090, +0.169] | +0.101 [+0.010, +0.187] | +0.246 [+0.014, +0.495] | +0.116 [+0.026, +0.208] | 0 | 7 |
| 3 | trained probes against ND14a: fixed amplitudes | +0.147 [+0.018, +0.274] | +0.227 [+0.081, +0.386] | +0.001 [-0.058, +0.058] | +0.045 [+0.008, +0.086] | +0.094 [+0.059, +0.131] | +0.100 [+0.029, +0.169] | +0.027 [-0.194, +0.260] | +0.107 [+0.015, +0.201] | 0 | 6 |
| 4 | fixed probes against ND14a: fixed amplitudes | +0.057 [-0.068, +0.189] | +0.145 [+0.022, +0.262] | -0.018 [-0.085, +0.038] | +0.039 [+0.007, +0.071] | +0.096 [+0.060, +0.138] | +0.081 [-0.003, +0.163] | +0.149 [-0.088, +0.415] | +0.111 [-0.001, +0.225] | 0 | 3 |
| 5 | trained probes, two layers against trained probes | +0.001 [-0.071, +0.068] | -0.050 [-0.154, +0.042] | +0.022 [-0.005, +0.049] | +0.002 [-0.030, +0.031] | -0.023 [-0.053, +0.006] | +0.003 [-0.052, +0.056] | +0.176 [+0.054, +0.318] | -0.013 [-0.060, +0.032] | 0 | 1 |
| 6 | trained probes, two layers against ND14a: one amplitude per atom | +0.230 [+0.089, +0.353] | +0.172 [+0.032, +0.312] | +0.029 [-0.024, +0.080] | +0.045 [+0.006, +0.084] | +0.105 [+0.065, +0.143] | +0.104 [+0.010, +0.193] | +0.423 [+0.155, +0.692] | +0.103 [+0.004, +0.208] | 0 | 7 |

### What the training changed on the Sutherland series

Means over all series and seeds. The criterion is the out-of-fold squared error inside the training part, divided by the variance of the activity.

| Model | Numbers trained | Criterion at the start | Criterion of the kept model | Validation RMSE at the start | Validation RMSE of the kept model | Share of the trainings in which early stopping kept the start | Evaluations | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ND14a: fixed amplitudes | 0 | 0.7381 | 0.7278 | 0.8180 | 0.8139 | 52 % | 6 | 1 |
| ND14a: one amplitude per atom | 1493 | 0.7381 | 0.4800 | 0.8180 | 0.7489 | 24 % | 38 | 20 |
| fixed probes | 1 | 1.0888 | 0.7241 | 1.0711 | 0.9648 | 29 % | 7 | 1 |
| trained probes | 65 | 1.0888 | 0.5136 | 1.0711 | 0.8995 | 11 % | 34 | 6 |
| trained probes, two layers | 2657 | 1.0900 | 0.4452 | 1.0714 | 0.9181 | 11 % | 33 | 6 |

How far the training moved the probes:

| Model | Mean move of a centre, angstrom | Largest move, angstrom | Share of the centres that moved more than 1 angstrom | Smallest width factor | Largest width factor |
|---|---:|---:|---:|---:|---:|
| trained probes | 0.67 | 4.76 | 22 % | 0.22 | 4.48 |
| trained probes, two layers | 0.54 | 4.55 | 18 % | 0.22 | 4.48 |

## The gate

The item continues only if *trained probes* has a smaller absolute error than *fixed probes* on COMPAS-1D and on DHFR, with an interval that excludes zero on both. The last column shows comparison 2, which is not part of the gate.

| Set | trained probes against fixed probes | Gate | trained probes against ND14a: one amplitude per atom |
|---|---:|---|---:|
| COMPAS-1D | +0.0021 [-0.0034, +0.0121] (includes zero) | not met | +0.0294 [+0.0194, +0.0476] |
| DHFR | -0.0030 [-0.0399, +0.0330] (includes zero) | not met | +0.1277 [+0.0898, +0.1695] |

The gate is not met.


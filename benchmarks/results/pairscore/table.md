# A learned atom-pair score inside the kernel (plan item ND4b)

In every field a pair of atoms adds the product of their two amplitudes times the overlap of their Gaussians. Plan item ND14a let a network produce the amplitude of an atom. Here the product of two amplitudes is replaced by the inner product of two learned atom embeddings, which have one channel (the amplitude of ND14a) and one to four extra channels (`cmfqsar/amplitudes.py`, argument `channels`). The kernel is the sum over the channels of a field kernel, so it is positive definite, it stays in closed form, and the model keeps one co-field for every channel. The extra channels start small (standard deviation of the output weights 0.2) and a penalty holds them near zero. The network, the penalty, the sets, the splits and the starting values are those of plan item ND14a. Every score is on the test rows. The rows of ND14a are copied from its result files for the same test rows.

## The start size of the extra channels

Chosen on the validation rows of the first split of DHFR with 3 channels, before any other run. Validation RMSE, in units of the activity.

| Standard deviation of the output weights at the start | Validation RMSE at the start | Validation RMSE of the kept model | Evaluation kept |
|---:|---:|---:|---:|
| 0.02 | 0.6463 | 0.6261 | 2 |
| 0.05 | 0.6441 | 0.6254 | 10 |
| 0.2 (chosen) | 0.6308 | 0.6206 | 5 |

## COMPAS-1D (8678 molecules, 5 seeds, 1000 landmark molecules)

The gap between the highest occupied and the lowest unoccupied orbital, in eV. Mean ± standard deviation over the seeds. The amplitudes of `steric`, `prop:q_xtb`, `cif:C.H`, `cif:C.2r` are learned; the ring fields stay fixed.

| Model | Test R² | Mean absolute error, eV |
|---|---:|---:|
| fixed amplitudes | +0.863 ± 0.012 | 0.114 ± 0.003 |
| ND14a: one amplitude per atom | +0.918 ± 0.012 | 0.085 ± 0.003 |
| embedding, 3 channels | +0.902 ± 0.044 | 0.085 ± 0.003 |

### Paired differences on COMPAS-1D

Difference of the absolute error on the same test molecules, in eV, with a 95 % bootstrap interval. A negative value means that the first model has the smaller error.

| Number | Comparison | Difference, eV |
|---:|---|---:|
| 1 | embedding, 3 channels against ND14a: one amplitude per atom | -0.0005 [-0.0015, +0.0010] (includes zero) |
| 2 | embedding, 3 channels against fixed amplitudes | -0.0277 [-0.0302, -0.0253] |

### What the training changed on COMPAS-1D

The criterion is the out-of-fold squared error inside the training part, divided by the variance of the activity. The validation error is in eV.

| Model | Weights of the network | Criterion at the start | Criterion of the kept model | Validation RMSE at the start | Validation RMSE of the kept model | Share of the trainings in which early stopping kept the start | Evaluations | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed amplitudes | 0 | 0.1402 | 0.1371 | 0.1474 | 0.1455 | 20 % | 11 | 42 |
| ND14a: one amplitude per atom | 1428 | 0.1402 | 0.0775 | 0.1474 | 0.1119 | 0 % | 39 | 2398 |
| embedding, 3 channels | 1564 | 0.1316 | 0.0754 | 0.1345 | 0.1100 | 0 % | 41 | 4109 |

Root mean square of every channel over the learned atoms of the training molecules, in units of the field scale (the root mean square of the fixed amplitude):

| Model | Channel | steric | prop:q_xtb | cif:C.H | cif:C.2r |
|---|---|---:|---:|---:|---:|
| embedding, 3 channels | first (the correction) | 0.01 | 0.02 | 0.03 | 0.01 |
| embedding, 3 channels | 1 | 0.11 | 0.10 | 0.09 | 0.07 |
| embedding, 3 channels | 2 | 0.09 | 0.08 | 0.09 | 0.06 |

What the extra channels hold, over the atoms of the landmark molecules; means over the seeds:

| Field | Share of the squared amplitude in the extra channels | Correlation of channel 1 with the first channel | Correlation of channel 2 with the first channel |
|---|---:|---:|---:|
| steric | 2.1 % | +0.03 | +0.16 |
| prop:q_xtb | 1.8 % | -0.02 | +0.27 |
| cif:C.H | 1.8 % | -0.25 | +0.02 |
| cif:C.2r | 1.1 % | +0.18 | +0.22 |

Root mean square of each extra channel for every atom type that holds at least 1 % of the learned atoms, in units of the field scale:

| Atom type | steric, channel 1 | steric, channel 2 | prop:q_xtb, channel 1 | prop:q_xtb, channel 2 | cif:C.H, channel 1 | cif:C.H, channel 2 | cif:C.2r, channel 1 | cif:C.2r, channel 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C.2r | 0.16 | 0.07 | 0.11 | 0.10 | - | - | 0.08 | 0.07 |
| C.H | 0.08 | 0.12 | 0.13 | 0.09 | 0.09 | 0.10 | - | - |
| H | 0.11 | 0.08 | 0.08 | 0.07 | - | - | - | - |

## The Sutherland series (8 series, 10 seeds each)

Every training molecule is a landmark. The amplitudes of all five fields are learned. Test R², mean over the seeds; the models of 2 and 5 channels have five seeds, so the rows of the same five seeds are given for the other models. The column before the last is the mean over the series. The last column is the median over all splits of all series. The series of the gate is DHFR, named before any run.

| Model | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | Mean over the series | Median over all splits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed amplitudes | +0.631 | +0.332 | +0.135 | +0.486 | +0.645 | +0.450 | +0.275 | +0.443 | +0.425 | +0.522 |
| ND14a: one amplitude per atom | +0.666 | +0.307 | +0.189 | +0.480 | +0.649 | +0.411 | +0.440 | +0.475 | +0.452 | +0.538 |
| embedding, 2 channels | +0.711 | +0.341 | +0.347 | +0.539 | +0.644 | +0.577 | +0.489 | +0.331 | +0.497 | +0.556 |
| embedding, 3 channels | +0.687 | +0.248 | +0.379 | +0.465 | +0.672 | +0.413 | +0.361 | +0.452 | +0.460 | +0.545 |
| embedding, 5 channels | +0.651 | +0.429 | +0.375 | +0.519 | +0.633 | +0.600 | +0.301 | +0.368 | +0.484 | +0.512 |
| fixed amplitudes (first 5 seeds) | +0.624 | +0.396 | +0.192 | +0.521 | +0.613 | +0.616 | +0.283 | +0.402 | +0.456 | +0.535 |
| ND14a: one amplitude per atom (first 5 seeds) | +0.667 | +0.314 | +0.216 | +0.512 | +0.600 | +0.620 | +0.562 | +0.448 | +0.492 | +0.539 |
| embedding, 3 channels (first 5 seeds) | +0.690 | +0.319 | +0.433 | +0.488 | +0.638 | +0.567 | +0.389 | +0.421 | +0.493 | +0.535 |

### Paired differences on the Sutherland series

Difference of the absolute error on the same test molecules, in units of the activity (the negative decimal logarithm of a concentration), with a 95 % bootstrap interval. A negative value means that the first model has the smaller error.

| Number | Comparison | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | Series better | Series worse |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | embedding, 3 channels against ND14a: one amplitude per atom | -0.051 [-0.128, +0.023] | +0.007 [-0.057, +0.063] | -0.052 [-0.096, -0.009] | +0.002 [-0.031, +0.035] | -0.005 [-0.028, +0.019] | +0.028 [-0.045, +0.100] | +0.102 [-0.053, +0.259] | -0.024 [-0.070, +0.025] | 1 | 0 |
| 2 | embedding, 3 channels against fixed amplitudes | -0.132 [-0.228, -0.036] | +0.012 [-0.050, +0.067] | -0.058 [-0.109, -0.008] | +0.004 [-0.027, +0.038] | -0.039 [-0.067, -0.012] | +0.027 [-0.029, +0.089] | -0.118 [-0.272, +0.033] | -0.033 [-0.084, +0.025] | 3 | 0 |
| 3 | embedding, 2 channels against ND14a: one amplitude per atom | -0.063 [-0.178, +0.048] | -0.008 [-0.077, +0.063] | -0.059 [-0.122, +0.002] | -0.023 [-0.060, +0.014] | -0.019 [-0.050, +0.012] | +0.055 [-0.070, +0.177] | -0.003 [-0.194, +0.191] | -0.060 [-0.141, +0.035] | 0 | 0 |
| 4 | embedding, 5 channels against ND14a: one amplitude per atom | +0.005 [-0.114, +0.126] | -0.064 [-0.163, +0.037] | -0.057 [-0.127, +0.015] | -0.010 [-0.050, +0.028] | -0.022 [-0.055, +0.013] | +0.030 [-0.081, +0.138] | +0.257 [+0.036, +0.467] | -0.051 [-0.117, +0.024] | 0 | 1 |
| 5 | embedding, 5 channels against embedding, 3 channels | +0.068 [-0.023, +0.166] | -0.046 [-0.141, +0.041] | +0.046 [+0.011, +0.083] | -0.012 [-0.059, +0.036] | -0.008 [-0.028, +0.012] | -0.057 [-0.144, +0.028] | +0.123 [-0.015, +0.273] | -0.009 [-0.080, +0.063] | 0 | 1 |

The models of 2 and 5 channels were trained on the first five seeds of every series; the paired differences and the means of their rows use those seeds only.

### What the training changed on the Sutherland series

Means over all series and seeds. The criterion is the out-of-fold squared error inside the training part, divided by the variance of the activity.

| Model | Weights of the network | Criterion at the start | Criterion of the kept model | Validation RMSE at the start | Validation RMSE of the kept model | Share of the trainings in which early stopping kept the start | Evaluations | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed amplitudes | 0 | 0.7381 | 0.7278 | 0.8180 | 0.8139 | 52 % | 6 | 1 |
| ND14a: one amplitude per atom | 1493 | 0.7381 | 0.4800 | 0.8180 | 0.7489 | 24 % | 38 | 20 |
| embedding, 2 channels | 1578 | 0.7077 | 0.4080 | 0.8460 | 0.7763 | 15 % | 35 | 41 |
| embedding, 3 channels | 1663 | 0.6030 | 0.3856 | 0.8352 | 0.7555 | 11 % | 34 | 40 |
| embedding, 5 channels | 1833 | 0.6140 | 0.3509 | 0.8596 | 0.7814 | 12 % | 33 | 42 |

Root mean square of every channel over the learned atoms of the training molecules, in units of the field scale:

| Model | Channel | electrostatic | steric | hydrophobic | hba | hbd |
|---|---|---:|---:|---:|---:|---:|
| embedding, 2 channels | first (the correction) | 0.27 | 0.14 | 0.26 | 0.26 | 0.14 |
| embedding, 2 channels | 1 | 0.35 | 0.28 | 0.33 | 0.28 | 0.21 |
| embedding, 3 channels | first (the correction) | 0.18 | 0.11 | 0.21 | 0.24 | 0.12 |
| embedding, 3 channels | 1 | 0.29 | 0.23 | 0.30 | 0.26 | 0.20 |
| embedding, 3 channels | 2 | 0.32 | 0.27 | 0.34 | 0.26 | 0.19 |
| embedding, 5 channels | first (the correction) | 0.14 | 0.11 | 0.18 | 0.19 | 0.15 |
| embedding, 5 channels | 1 | 0.21 | 0.21 | 0.23 | 0.19 | 0.11 |
| embedding, 5 channels | 2 | 0.26 | 0.21 | 0.25 | 0.18 | 0.13 |
| embedding, 5 channels | 3 | 0.25 | 0.20 | 0.26 | 0.22 | 0.16 |
| embedding, 5 channels | 4 | 0.26 | 0.19 | 0.20 | 0.22 | 0.14 |

What the extra channels hold on DHFR; means over the seeds:

| Field | Share of the squared amplitude in the extra channels | Correlation of channel 1 with the first channel | Correlation of channel 2 with the first channel |
|---|---:|---:|---:|
| electrostatic | 18.3 % | +0.10 | +0.28 |
| steric | 10.3 % | +0.22 | +0.05 |
| hydrophobic | 9.1 % | -0.25 | -0.10 |
| hba | 12.0 % | +0.12 | +0.00 |
| hbd | 4.0 % | +0.04 | -0.01 |

Root mean square of each extra channel on DHFR for every atom type that holds at least 1 % of the learned atoms, in units of the field scale:

| Atom type | electrostatic, channel 1 | electrostatic, channel 2 | steric, channel 1 | steric, channel 2 | hydrophobic, channel 1 | hydrophobic, channel 2 | hba, channel 1 | hba, channel 2 | hbd, channel 1 | hbd, channel 2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C.3 | 0.44 | 0.46 | 0.30 | 0.33 | 0.30 | 0.34 | - | - | - | - |
| C.ar | 0.42 | 0.32 | 0.29 | 0.32 | 0.28 | 0.28 | - | - | - | - |
| H | 0.29 | 0.22 | 0.12 | 0.18 | 0.15 | 0.19 | - | - | 0.18 | 0.12 |
| N.ar | 0.25 | 0.27 | 0.27 | 0.26 | 0.20 | 0.30 | 0.24 | 0.23 | - | - |
| N.pl3 | 0.34 | 0.37 | 0.27 | 0.31 | 0.26 | 0.33 | 0.28 | 0.26 | - | - |
| O.3 | 0.36 | 0.21 | 0.19 | 0.24 | 0.21 | 0.28 | 0.23 | 0.20 | - | - |

## The gate

The item continues only if *embedding, 3 channels* has a smaller absolute error than *ND14a: one amplitude per atom* on COMPAS-1D and on DHFR, with an interval that excludes zero on both.

| Set | Difference of the absolute error | Gate |
|---|---:|---|
| COMPAS-1D | -0.0005 [-0.0015, +0.0010] (includes zero) | not met |
| DHFR | -0.0047 [-0.0279, +0.0191] (includes zero) | not met |


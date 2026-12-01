# A machine-learned potential as a source of geometries and charges (ND5)

Ridge regression on the five fields, ten-fold cross-validation, the grid of `run_xtb.py`. Every row of a series uses the same molecules. `base` is the reference of rule 1: Gasteiger charges and the geometry of the file. Differences are in q2 with the 95 % bootstrap interval of the molecules.

## The readout of the charges

UMA has no output for charges. A ridge regression from the 384 invariant features of an atom to the Hirshfeld charge of ORCA was trained on 338 molecules (9,481 atoms; 1 charged). Ten folds, whole molecules held out; the ridge setting 1e-05 was chosen by the same folds. The charges of a molecule are shifted to sum to its formal charge.

| source of the charge | correlation with the Hirshfeld charge | mean absolute error (e) |
|---|---:|---:|
| readout on the hidden state of UMA (held-out molecules) | 0.996 | 0.0044 |
| Gasteiger (best straight line) | 0.851 | 0.0279 |
| GFN2-xTB (best straight line; 338 molecules) | 0.948 | 0.0196 |

A harder test: a whole calculation is left out and the readout is trained on the others (a different kind of molecule).

| left out | molecules | atoms | correlation | mean absolute error (e) |
|---|---:|---:|---:|---:|
| corrosion | 174 | 5448 | 0.992 | 0.0076 |
| hammett | 95 | 1706 | 0.995 | 0.0051 |
| phenazine | 69 | 2327 | 0.991 | 0.0125 |

Mean absolute error of the readout by element (held-out molecules): B 0.039 (1 atoms), Br 0.011 (13 atoms), C 0.005 (4225 atoms), Cl 0.007 (38 atoms), F 0.005 (157 atoms), H 0.003 (3773 atoms), I 0.035 (2 atoms), N 0.005 (776 atoms), O 0.010 (348 atoms), P 0.042 (8 atoms), S 0.010 (137 atoms), Se 0.013 (1 atoms), Si 0.049 (2 atoms).

## The geometry after the relaxation

| series | molecules | converged in 150 steps | mean steps | mean energy drop (eV) | heavy-atom distance after the fit, median (Å) | 90th percentile (Å) | largest (Å) | same for the MMFF control, median (Å) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ACE | 114 | 14 % | 144 | 4.7 | 0.34 | 0.54 | 1.22 | 1.27 |
| AChE | 111 | 97 % | 92 | 1.7 | 0.14 | 0.21 | 0.28 | 0.90 |
| BZR | 147 | 89 % | 68 | 0.4 | 0.06 | 0.15 | 0.23 | 0.15 |
| COX2 | 282 | 99 % | 53 | 0.4 | 0.06 | 0.08 | 0.22 | 0.32 |
| DHFR | 361 | 80 % | 88 | 2.1 | 0.10 | 0.19 | 0.31 | 0.74 |
| GPB | 66 | 67 % | 107 | 0.7 | 0.12 | 0.20 | 0.29 | 0.61 |
| THER | 75 | 19 % | 140 | 2.7 | 0.25 | 0.35 | 0.58 | 1.35 |
| THR | 88 | 93 % | 90 | 1.4 | 0.09 | 0.13 | 0.21 | 1.44 |

## Cross-validated q2 of the seven rows

| series | molecules | base | xtb | uma_q | uma_geom | uma_geom_xtb | uma_geom_q | mmff_geom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ACE | 114 | 0.651 | 0.649 | 0.657 | 0.677 | 0.677 | 0.684 | 0.639 |
| AChE | 111 | 0.547 | 0.539 | 0.523 | 0.584 | 0.562 | 0.546 | 0.585 |
| BZR | 147 | 0.424 | 0.410 | 0.395 | 0.478 | 0.444 | 0.428 | 0.447 |
| COX2 | 282 | 0.552 | 0.544 | 0.559 | 0.558 | 0.548 | 0.564 | 0.544 |
| DHFR | 361 | 0.651 | 0.663 | 0.664 | 0.664 | 0.671 | 0.670 | 0.661 |
| GPB | 66 | 0.593 | 0.588 | 0.591 | 0.566 | 0.559 | 0.559 | 0.525 |
| THER | 75 | 0.498 | 0.506 | 0.459 | 0.585 | 0.573 | 0.509 | 0.431 |
| THR | 88 | 0.701 | 0.674 | 0.681 | 0.706 | 0.695 | 0.696 | 0.549 |

## Difference in q2 against `base` (Gasteiger, geometry of the file)

| series | xtb | uma_q | uma_geom | uma_geom_xtb | uma_geom_q | mmff_geom |
|---|---:|---:|---:|---:|---:|---:|
| ACE | -0.001 [-0.010, +0.007] | +0.007 [-0.012, +0.024] | +0.026 [+0.001, +0.053] | +0.027 [-0.001, +0.055] | +0.033 [+0.007, +0.061] | -0.011 [-0.088, +0.059] |
| AChE | -0.008 [-0.080, +0.055] | -0.024 [-0.102, +0.041] | +0.037 [-0.007, +0.085] | +0.015 [-0.039, +0.069] | -0.001 [-0.062, +0.054] | +0.038 [-0.090, +0.174] |
| BZR | -0.014 [-0.078, +0.048] | -0.028 [-0.090, +0.027] | +0.054 [-0.012, +0.133] | +0.020 [-0.054, +0.110] | +0.005 [-0.068, +0.092] | +0.024 [-0.078, +0.133] |
| COX2 | -0.008 [-0.027, +0.012] | +0.007 [-0.012, +0.028] | +0.005 [-0.000, +0.011] | -0.004 [-0.023, +0.016] | +0.012 [-0.007, +0.033] | -0.008 [-0.051, +0.034] |
| DHFR | +0.012 [+0.003, +0.020] | +0.012 [+0.004, +0.021] | +0.013 [-0.027, +0.053] | +0.020 [-0.021, +0.060] | +0.018 [-0.022, +0.059] | +0.009 [-0.031, +0.051] |
| GPB | -0.004 [-0.012, +0.006] | -0.002 [-0.011, +0.010] | -0.027 [-0.062, -0.004] | -0.034 [-0.069, -0.011] | -0.034 [-0.071, -0.010] | -0.068 [-0.178, +0.010] |
| THER | +0.008 [-0.076, +0.096] | -0.040 [-0.139, +0.053] | +0.087 [-0.056, +0.224] | +0.075 [-0.019, +0.194] | +0.010 [-0.099, +0.139] | -0.068 [-0.333, +0.141] |
| THR | -0.028 [-0.121, +0.058] | -0.020 [-0.099, +0.049] | +0.004 [-0.013, +0.026] | -0.006 [-0.042, +0.026] | -0.005 [-0.081, +0.062] | -0.152 [-0.243, -0.084] |

## Difference in q2 against `xtb` (GFN2 charges, geometry of the file)

| series | base | uma_q | uma_geom | uma_geom_xtb | uma_geom_q | mmff_geom |
|---|---:|---:|---:|---:|---:|---:|
| ACE | +0.001 [-0.007, +0.010] | +0.008 [-0.012, +0.028] | +0.028 [+0.002, +0.055] | +0.028 [+0.002, +0.056] | +0.035 [+0.009, +0.062] | -0.010 [-0.086, +0.061] |
| AChE | +0.008 [-0.055, +0.080] | -0.016 [-0.038, -0.000] | +0.045 [-0.020, +0.127] | +0.023 [-0.041, +0.100] | +0.007 [-0.042, +0.062] | +0.046 [-0.091, +0.206] |
| BZR | +0.014 [-0.048, +0.078] | -0.014 [-0.038, +0.010] | +0.068 [-0.031, +0.178] | +0.034 [-0.024, +0.116] | +0.019 [-0.043, +0.103] | +0.038 [-0.094, +0.178] |
| COX2 | +0.008 [-0.012, +0.027] | +0.015 [+0.005, +0.026] | +0.013 [-0.008, +0.034] | +0.003 [+0.000, +0.007] | +0.020 [+0.009, +0.033] | -0.000 [-0.035, +0.031] |
| DHFR | -0.012 [-0.020, -0.003] | +0.001 [-0.003, +0.004] | +0.001 [-0.036, +0.038] | +0.008 [-0.030, +0.045] | +0.007 [-0.032, +0.044] | -0.002 [-0.041, +0.038] |
| GPB | +0.004 [-0.006, +0.012] | +0.002 [-0.003, +0.007] | -0.023 [-0.062, +0.002] | -0.030 [-0.066, -0.007] | -0.029 [-0.068, -0.005] | -0.064 [-0.176, +0.016] |
| THER | -0.008 [-0.096, +0.076] | -0.047 [-0.174, +0.088] | +0.079 [-0.111, +0.266] | +0.067 [-0.038, +0.204] | +0.003 [-0.139, +0.159] | -0.075 [-0.356, +0.165] |
| THR | +0.028 [-0.058, +0.121] | +0.008 [-0.070, +0.086] | +0.032 [-0.063, +0.138] | +0.022 [-0.058, +0.113] | +0.023 [-0.069, +0.115] | -0.125 [-0.238, -0.023] |

## Cost per molecule (seconds)

| series | UMA, one forward pass | UMA, relaxation | xTB, file geometry | xTB, relaxed geometry |
|---|---:|---:|---:|---:|
| ACE | 0.15 | 18.2 | 0.54 | n/a |
| AChE | 0.16 | 12.6 | 0.54 | 0.89 |
| BZR | 0.14 | 7.9 | 0.40 | 0.69 |
| COX2 | 0.14 | 6.2 | 0.53 | 0.72 |
| DHFR | 0.14 | 10.8 | 0.51 | 0.72 |
| GPB | 0.15 | 12.0 | 0.23 | 0.52 |
| THER | 0.13 | 11.2 | 0.81 | 1.02 |
| THR | 0.12 | 7.7 | 0.95 | 0.91 |

The time of xTB is the time of the run that wrote the row; molecules whose xtb result was kept from an earlier run have no new time and the stored value is shown. The model runs on a GPU, xtb on the processor.

## The gate

A source beats xTB on a series when the interval of its q2 minus the q2 of `xtb` is above zero and it costs fewer seconds per molecule. The gate is met when a source does so on at least 2 of the eight series.

| series | charges only (`uma_q`): difference | cheaper | beats xTB | geometry and charges (`uma_geom_q`): difference | cheaper | beats xTB |
|---|---|:---:|:---:|---|:---:|:---:|
| ACE | +0.008 [-0.012, +0.028] | yes | no | +0.035 [+0.009, +0.062] | no | no |
| AChE | -0.016 [-0.038, -0.000] | yes | no | +0.007 [-0.042, +0.062] | no | no |
| BZR | -0.014 [-0.038, +0.010] | yes | no | +0.019 [-0.043, +0.103] | no | no |
| COX2 | +0.015 [+0.005, +0.026] | yes | yes | +0.020 [+0.009, +0.033] | no | no |
| DHFR | +0.001 [-0.003, +0.004] | yes | no | +0.007 [-0.032, +0.044] | no | no |
| GPB | +0.002 [-0.003, +0.007] | yes | no | -0.029 [-0.068, -0.005] | no | no |
| THER | -0.047 [-0.174, +0.088] | yes | no | +0.003 [-0.139, +0.159] | no | no |
| THR | +0.008 [-0.070, +0.086] | yes | no | +0.023 [-0.069, +0.115] | no | no |

Series where the source beats xTB (of 8 run): charges only 1, geometry and charges 0.

**The gate is not met.** The potential is recorded as a third source of geometries and charges.


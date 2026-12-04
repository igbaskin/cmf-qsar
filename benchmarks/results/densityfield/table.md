# A density field from GFN2-xTB (plan item ND10)

The electrons of a GFN2-xTB calculation are divided over sites: the atoms and the midpoints of the bonds. The charge of a bond site is minus the electrons that the two atoms share. The sites are Gaussians, so the field is a field of the program. Protocol of plan items ND7 and ND8: the evidence chooses the weights of the fields and the ridge, every variant has the same ten folds, and a difference is a paired difference of the absolute error with a 95 % bootstrap interval over the molecules.

## The gate

The item continues only if the density field as a sixth field has a smaller absolute error than the reference on COMPAS-1D and on DHFR, with an interval that excludes zero on both. The reference is the fields with the xTB charges (on COMPAS-1D the fields already have them). The unit of the error is eV on COMPAS-1D and the activity (the negative decimal logarithm of a concentration) on a series.

| Set | Reference | fields + density against the reference | Gate |
|---|---|---:|---|
| COMPAS-1D | fields | -0.0072 [-0.0089, -0.0055] | met |
| DHFR | fields, xTB charges | -0.016 [-0.036, +0.004] (includes zero) | not met |

The gate is not met.

## COMPAS-1D

2,000 molecules, the gap between the highest occupied and the lowest unoccupied orbital, in eV.

| Variant | Test R2 (ten folds) | Mean absolute error, eV | Share of the density field |
|---|---:|---:|---:|
| fields | +0.439 | 0.2394 | - |
| fields + density | +0.475 | 0.2322 | 0% |
| fields + density, atoms only | +0.450 | 0.2373 | 0% |
| fields + density with dipoles | +0.470 | 0.2330 | 0% |
| density instead of electrostatic | +0.416 | 0.2437 | - |

## The Sutherland series

Cross-validated R2 over ten folds.

| Variant | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fields | +0.688 | +0.587 | +0.401 | +0.565 | +0.641 | +0.604 | +0.474 | +0.723 | +0.585 |
| fields, xTB charges | +0.678 | +0.539 | +0.392 | +0.561 | +0.640 | +0.558 | +0.519 | +0.723 | +0.576 |
| fields + density | +0.690 | +0.595 | +0.440 | +0.564 | +0.665 | +0.603 | +0.486 | +0.730 | +0.597 |
| fields + density, atoms only | +0.688 | +0.585 | +0.416 | +0.566 | +0.639 | +0.601 | +0.526 | +0.725 | +0.593 |
| fields + density with dipoles | +0.704 | +0.595 | +0.455 | +0.566 | +0.672 | +0.604 | +0.567 | +0.726 | +0.611 |
| density instead of electrostatic | +0.683 | +0.592 | +0.431 | +0.560 | +0.667 | +0.556 | +0.467 | +0.729 | +0.586 |
| fields, xTB charges + density | +0.682 | +0.581 | +0.432 | +0.563 | +0.665 | +0.554 | +0.528 | +0.730 | +0.592 |

## Paired differences

Difference of the absolute error on the same molecules (eV on COMPAS-1D, activity units on a series), with a 95 % bootstrap interval. A negative value means that the first model has the smaller error.

| Number | Comparison | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | COMPAS-1D | Sets better | Sets worse |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | fields + density against the reference (the gate of the item) | -0.025 [-0.052, +0.002] (includes zero) | -0.040 [-0.114, +0.026] (includes zero) | -0.024 [-0.041, -0.007] | +0.001 [-0.007, +0.009] (includes zero) | -0.016 [-0.036, +0.004] (includes zero) | +0.003 [-0.050, +0.050] (includes zero) | +0.027 [-0.020, +0.073] (includes zero) | -0.002 [-0.014, +0.009] (includes zero) | -0.0072 [-0.0089, -0.0055] | 2 | 0 |
| 2 | fields + density against fields (against the point charges of the file) | -0.010 [-0.022, +0.002] (includes zero) | -0.010 [-0.064, +0.043] (includes zero) | -0.027 [-0.046, -0.008] | -0.001 [-0.006, +0.003] (includes zero) | -0.016 [-0.036, +0.002] (includes zero) | +0.002 [-0.004, +0.008] (includes zero) | -0.008 [-0.026, +0.011] (includes zero) | -0.003 [-0.014, +0.008] (includes zero) | -0.0072 [-0.0089, -0.0055] | 2 | 0 |
| 3 | fields + density against fields + density, atoms only (what the bond sites add) | -0.006 [-0.014, +0.001] (includes zero) | -0.011 [-0.065, +0.040] (includes zero) | -0.016 [-0.029, -0.003] | +0.001 [-0.002, +0.005] (includes zero) | -0.016 [-0.035, +0.002] (includes zero) | -0.000 [-0.005, +0.005] (includes zero) | +0.029 [-0.008, +0.068] (includes zero) | -0.000 [-0.009, +0.008] (includes zero) | -0.0051 [-0.0066, -0.0035] | 2 | 0 |
| 4 | fields + density with dipoles against fields + density (what the dipoles add) | -0.009 [-0.036, +0.020] (includes zero) | +0.016 [-0.024, +0.057] (includes zero) | +0.002 [-0.014, +0.017] (includes zero) | -0.003 [-0.007, -0.000] | -0.006 [-0.019, +0.006] (includes zero) | -0.001 [-0.005, +0.003] (includes zero) | -0.074 [-0.138, -0.007] | +0.003 [-0.002, +0.007] (includes zero) | +0.0007 [-0.0000, +0.0015] (includes zero) | 2 | 0 |
| 5 | density instead of electrostatic against the reference (the replacement test) | -0.005 [-0.021, +0.009] (includes zero) | -0.031 [-0.107, +0.038] (includes zero) | -0.016 [-0.031, -0.001] | +0.001 [-0.004, +0.007] (includes zero) | -0.015 [-0.036, +0.005] (includes zero) | +0.010 [-0.016, +0.035] (includes zero) | +0.067 [+0.020, +0.114] | -0.000 [-0.009, +0.008] (includes zero) | +0.0043 [+0.0022, +0.0063] | 1 | 2 |
| 6 | fields, xTB charges against fields (what the xtb charges add) | +0.015 [-0.007, +0.038] (includes zero) | +0.030 [-0.010, +0.073] (includes zero) | -0.003 [-0.018, +0.011] (includes zero) | -0.002 [-0.009, +0.005] (includes zero) | -0.000 [-0.011, +0.011] (includes zero) | -0.001 [-0.052, +0.056] (includes zero) | -0.034 [-0.088, +0.016] (includes zero) | -0.001 [-0.004, +0.002] (includes zero) | - | 0 | 0 |
| 7 | fields, xTB charges + density against fields, xTB charges (density beside the xtb charges) | -0.011 [-0.029, +0.008] (includes zero) | -0.024 [-0.102, +0.047] (includes zero) | -0.021 [-0.037, -0.005] | -0.002 [-0.006, +0.002] (includes zero) | -0.013 [-0.034, +0.006] (includes zero) | +0.009 [-0.014, +0.031] (includes zero) | -0.001 [-0.015, +0.013] (includes zero) | -0.002 [-0.014, +0.009] (includes zero) | - | 1 | 0 |

## What the evidence gave the density field

The share of the joint kernel that the evidence gives to the density field (the sum of the weights times the scales of the kernels is one).

| Variant | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | COMPAS-1D |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fields + density | 7% | 52% | 33% | 8% | 22% | 8% | 11% | 4% | 0% |
| fields + density, atoms only | 3% | 5% | 11% | 14% | 5% | 11% | 23% | 2% | 0% |
| fields + density with dipoles | 19% | 15% | 31% | 13% | 17% | 9% | 37% | 3% | 0% |
| fields, xTB charges + density | 11% | 62% | 36% | 8% | 23% | 8% | 7% | 4% | - |


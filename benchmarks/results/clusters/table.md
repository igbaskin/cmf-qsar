# Energies of metal clusters from the Quantum Cluster Database (plan item NT12)

2963 clusters of 6 metals (Cu, Ag, Au, Ni, Pd, Pt) in 318 systems (a metal at one size), 53 sizes from 3 to 55 atoms; DFT energies (VASP, PBE) from `examples/cluster_energies`. Five folds repeated three times; every fold holds out whole sizes, all metals together. The kernel width and the ridge are chosen by the evidence on the training block.

## Target: energy above the lowest cluster (eV)

Mean 1.089, spread 1.180, range 0.000 to 24.216.

| Description | q², mean of 3 repeats | Root mean squared error | Systems whose lowest cluster is found (chance) | Mean rank correlation inside a system |
|---|---:|---:|---:|---:|
| counts | +0.687 | 0.6596 | 0.48 (0.12) | +0.61 |
| counts with periodic fields | +0.724 | 0.6196 | 0.49 (0.12) | +0.66 |
| metal only | +0.030 | 1.1618 | 0.12 (0.12) | +nan |
| periodic fields | +0.227 | 1.0375 | 0.31 (0.12) | +0.41 |
| periodic fields with metal | +0.233 | 1.0331 | 0.38 (0.12) | +0.42 |
| size regression | +0.089 | 1.1261 | 0.12 (0.12) | +nan |

| Comparison | Difference in q² (95 % interval over sizes) | Answer |
|---|---|---|
| counts with periodic fields minus counts | +0.019 [+0.010, +0.035] | helps |
| periodic fields minus counts | -0.485 [-0.541, -0.398] | is worse |
| periodic fields with metal minus counts | -0.478 [-0.537, -0.391] | is worse |
| counts minus size regression | +0.629 [+0.522, +0.690] | helps |
| size regression minus metal only | +0.059 [+0.032, +0.087] | helps |

Random folds instead of folds that hold out sizes (the clusters of a size are then in both blocks):

| Description | q² with sizes held out | q² with random folds | Systems whose lowest cluster is found, random folds |
|---|---:|---:|---:|
| counts | +0.687 | +0.739 | 0.50 |
| counts with periodic fields | +0.724 | +0.751 | 0.51 |

counts with periodic fields minus counts with random folds: +0.004 [-0.006, +0.012].

## Target: energy per atom (eV per atom)

Mean -3.302, spread 1.052, range -5.181 to -1.035.

| Description | q², mean of 3 repeats | Root mean squared error | Systems whose lowest cluster is found (chance) | Mean rank correlation inside a system |
|---|---:|---:|---:|---:|
| counts | +0.999 | 0.0360 | 0.47 (0.12) | +0.66 |
| counts with periodic fields | +0.999 | 0.0315 | 0.53 (0.12) | +0.71 |
| metal only | +0.891 | 0.3472 | 0.12 (0.12) | +nan |
| periodic fields | +0.964 | 0.1992 | 0.21 (0.12) | +0.07 |
| periodic fields with metal | +0.998 | 0.0502 | 0.29 (0.12) | +0.25 |
| size regression | +0.997 | 0.0541 | 0.12 (0.12) | +nan |

| Comparison | Difference in q² (95 % interval over sizes) | Answer |
|---|---|---|
| counts with periodic fields minus counts | +0.0002 [+0.0001, +0.0005] | helps |
| periodic fields minus counts | -0.034 [-0.043, -0.028] | is worse |
| periodic fields with metal minus counts | -0.0012 [-0.0017, -0.0008] | does not help |
| counts minus size regression | +0.0016 [+0.0010, +0.0025] | helps |
| size regression minus metal only | +0.106 [+0.065, +0.157] | helps |

## The gate

| Question | Difference in q² (95 % interval) | Answer |
|---|---|---|
| Periodic fields added to the counts, energy above the lowest cluster | +0.019 [+0.010, +0.035] | **helps** |

Rule: helps where the interval lies wholly above zero; does not help where it lies wholly inside +/-0.02; not decided otherwise. Gate (helps): **met**.

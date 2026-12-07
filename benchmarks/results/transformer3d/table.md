# A transformer on the atoms, without superposition (plan item ND4d)

The transformer reads the elements and the distances between atoms. It needs no frame and has no co-field. Every error is on the same test molecules as the models of items ND1 and ND14a, whose errors are copied from their result files.

## COMPAS-1D (8678 molecules, 5 splits, 6074 training molecules each)

The gap between the highest occupied and the lowest unoccupied orbital, in eV. Mean and standard deviation over the splits.

| Model | Test R² | Mean absolute error, eV |
|---|---:|---:|
| transformer, 3D distances | +0.980 | 0.0321 ± 0.0062 |
| transformer, bond paths | +0.980 | 0.0263 ± 0.0059 |
| transformer, 3D distances, second start (1 split) | +0.983 | 0.0358 ± 0.0000 |
| ND14a: learned, with neighbours, layer | +0.962 | 0.0570 ± 0.0033 |
| ND14a: learned, with neighbours | +0.918 | 0.0854 ± 0.0030 |
| ND14a: fixed amplitudes, layer | +0.935 | 0.0746 ± 0.0007 |
| ND14a: fixed amplitudes | +0.863 | 0.1137 ± 0.0028 |
| ND1: device, message passing | +0.982 | 0.0353 ± 0.0020 |
| ND1: CMF vector + collectors, message passing network | +0.987 | 0.0294 ± 0.0015 |
| ND1: CMF kernel, Gaussian layer | +0.966 | 0.0533 ± 0.0013 |
| ND1: CMF kernel | +0.869 | 0.1107 ± 0.0026 |
| ND1: fingerprint | +0.939 | 0.0659 ± 0.0012 |

### Paired differences on COMPAS-1D

Difference of the absolute error on the same test molecules, in eV, with a 95 % bootstrap interval. A negative value means that the first model has the smaller error.

| Comparison | First model | Second model | Difference, eV |
|---|---|---|---:|
| 1 (the gate) | transformer, 3D distances | ND14a: learned, with neighbours, layer | -0.0249 [-0.0263, -0.0234] |
| 2 | transformer, 3D distances | ND14a: learned, with neighbours | -0.0530 [-0.0552, -0.0508] |
| 3 | transformer, 3D distances | ND1: device, message passing | -0.0031 [-0.0042, -0.0019] |
| 4 | transformer, 3D distances | transformer, bond paths | +0.0058 [+0.0047, +0.0069] |
| 5 (the noise of one training) | transformer, 3D distances | transformer, 3D distances, second start | -0.0111 [-0.0132, -0.0091] |
| extra | transformer, 3D distances | ND1: CMF vector + collectors, message passing network | +0.0028 [+0.0018, +0.0039] |
| extra | transformer, bond paths | ND14a: learned, with neighbours, layer | -0.0306 [-0.0321, -0.0292] |
| extra | transformer, bond paths | ND1: device, message passing | -0.0088 [-0.0099, -0.0078] |

A training of the transformer took 6381 seconds on average (210 epochs to the best state, 145761 weights).

## The sizes

Chosen on the validation rows of the first split only. The test rows were not read.

| Set | Width | Layers | Dropout | Validation error, eV | Chosen |
|---|---:|---:|---:|---:|---|
| compas-1D | 64 | 2 | 0.0 | 0.0412 |  |
| compas-1D | 64 | 4 | 0.0 | 0.0250 | yes |
| compas-1D | 128 | 2 | 0.0 | 0.0781 |  |
| compas-1D | 128 | 4 | 0.0 | 0.0432 |  |
| DHFR | 32 | 2 | 0.0 | 0.6259 |  |
| DHFR | 32 | 2 | 0.1 | 0.5784 | yes |
| DHFR | 64 | 2 | 0.0 | 0.6811 |  |
| DHFR | 64 | 2 | 0.1 | 0.7025 |  |

## Learning curve on the first split of COMPAS-1D

One training for each size; the training part is a random part of the 6,074 molecules. Test error in eV.

| Training molecules | Transformer, 3D distances | Transformer, bond paths |
|---:|---:|---:|
| 250 | 0.2045 | 0.3042 |
| 500 | 0.1320 | 0.3041 |
| 1000 | 0.0804 | 0.0865 |
| 2000 | 0.0550 | 0.0415 |
| 4000 | 0.0412 | 0.0312 |
| 6074 (the split of the table above) | 0.0247 | 0.0215 |

On the same split, trained on all 6,074 molecules: ND14a: learned, with neighbours, layer 0.0559, ND14a: learned, with neighbours 0.0881, ND1: device, message passing 0.0384.
The smallest training part for which the transformer with 3D distances has an error not above that of ND14a: learned, with neighbours, layer (trained on all 6,074 molecules): 2000 molecules.
The smallest training part for which the transformer with 3D distances has an error not above that of ND14a: learned, with neighbours (trained on all 6,074 molecules): 1000 molecules.
The transformer with 3D distances, trained on at most 4000 molecules, has an error above that of ND1: device, message passing (trained on all 6,074 molecules).

## The eight Sutherland series

Test R² (mean over the splits), and the paired difference of the absolute error in the units of the activity, with a 95 % bootstrap interval.

| Series | Splits | Molecules | Transformer, 3D distances | Transformer, bond paths | ND14a, learned, with neighbours | 3D against ND14a | 3D against bond paths |
|---|---:|---:|---:|---:|---:|---|---|
| ACE | 10 | 114 | +0.196 | +0.206 | +0.666 | +0.672 [+0.438, +0.913] | +0.042 [-0.073, +0.166] (includes zero) |
| AChE | 10 | 111 | -0.099 | -0.129 | +0.307 | +0.234 [+0.119, +0.353] | -0.044 [-0.116, +0.028] (includes zero) |
| BZR | 10 | 147 | +0.227 | +0.163 | +0.189 | +0.014 [-0.057, +0.081] (includes zero) | -0.008 [-0.044, +0.032] (includes zero) |
| COX2 | 10 | 282 | +0.213 | +0.203 | +0.480 | +0.133 [+0.072, +0.197] | -0.023 [-0.074, +0.025] (includes zero) |
| DHFR | 10 | 361 | +0.338 | +0.237 | +0.649 | +0.229 [+0.161, +0.297] | -0.058 [-0.114, -0.004] |
| GPB | 10 | 66 | -0.181 | -0.438 | +0.411 | +0.243 [+0.087, +0.411] | -0.064 [-0.141, +0.008] (includes zero) |
| THER | 10 | 76 | -0.084 | -0.076 | +0.440 | +0.413 [+0.119, +0.703] | -0.038 [-0.160, +0.073] (includes zero) |
| THR | 10 | 88 | -0.161 | -0.251 | +0.475 | +0.340 [+0.186, +0.500] | +0.004 [-0.052, +0.063] (includes zero) |

Mean test R² over the series: transformer, 3D distances +0.056, transformer, bond paths -0.011, ND14a: learned, with neighbours +0.452.

## The gate

The transformer with 3D distances against ND14a: learned, with neighbours, layer on COMPAS-1D: -0.0249 [-0.0263, -0.0234] eV.

**Gate of item ND4d: met.** The transformer is below the best field model and the interval excludes zero.

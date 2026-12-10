# Measured optical transitions of carbon nanotubes (plan item NT12)

437 measured transitions of 187 tube species, from the atlas of carbon nanotube optical transitions (Liu and colleagues, Nature Nanotechnology 7, 325, 2012): 367 measured by Rayleigh scattering and 70 by fluorescence. The target is the transition energy in eV (0.82 to 2.61, mean 1.95, spread 0.41). A tube is built from its chiral indices and is periodic along its axis only; the cells hold 40 to 10,156 atoms, 437,428 in all. One sample is one transition: a tube and the transition index p of the atlas (p = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10).

Folds hold out whole tubes: 5 folds repeated 5 times. The width of a Gaussian kernel and the ridge are chosen inside the training part by the evidence.

## Checks

| Check | Largest relative difference |
|---|---|
| One cell of (8,4) against three cells of it | 3.1e-14 |
| (10,5) against the same tube turned and shifted | 7.1e-15 |
| (10,0) as a chain against the same tube in a 20 A box | 1.3e+01 |
| Five tubes against `ase.build.nanotube` | 3.3e-14 |

The first two must be zero to rounding, and are. The third is not meant to be zero: a tube in a box is a crystal of tubes, and its neighbours are counted.

## What each description reaches

| Description | q² | Root mean squared error (eV) |
|---|---|---|
| the field and p divided by the diameter | 0.961 | 0.081 |
| the index and the diameter | 0.960 | 0.082 |
| p divided by the diameter | 0.950 | 0.091 |
| the inputs of the atlas formula | 0.949 | 0.092 |
| a straight line in p divided by the diameter | 0.941 | 0.099 |
| the field and the index | 0.916 | 0.119 |
| the index alone | 0.571 | 0.269 |
| the field alone | 0.222 | 0.361 |
| the mean of the training part | -0.008 | 0.412 |

## Differences, with whole tubes resampled

| Description | Against | Difference of q² | 95 % interval | Answer |
|---|---|---|---|---|
| the field and p divided by the diameter | p divided by the diameter | +0.010 | +0.005 to +0.017 | **helps** |
| the field and p divided by the diameter | the index and the diameter | +0.000 | -0.005 to +0.006 | **does not help** |
| the field and the index | the index alone | +0.349 | +0.278 to +0.432 | **helps** |
| the field and p divided by the diameter | the inputs of the atlas formula | +0.011 | +0.006 to +0.017 | **helps** |
| the inputs of the atlas formula | p divided by the diameter | -0.001 | -0.002 to +0.000 | **does not help** |
| the index and the diameter | p divided by the diameter | +0.010 | +0.000 to +0.021 | **helps** |
| the field alone | the index alone | -0.330 | -0.414 to -0.257 | **is worse** |

The pre-registered gate is the first row: the field added to p divided by the diameter helps if the interval lies above zero, does not help if it lies inside plus or minus 0.02. **Gate met.**

## Whole diameter bands held out instead of whole tubes

| Description | q² |
|---|---|
| the field and p divided by the diameter | 0.958 |
| p divided by the diameter | 0.948 |
| the index and the diameter | 0.948 |
| the inputs of the atlas formula | 0.947 |
| a straight line in p divided by the diameter | 0.938 |
| the field and the index | 0.425 |
| the index alone | 0.376 |
| the mean of the training part | -0.052 |
| the field alone | -0.073 |

With 10 diameter bands held out, the field and p divided by the diameter against p divided by the diameter gives +0.010 [+0.004, +0.018]: **helps**. This is not part of the gate.

Run: `python benchmarks/run_nanotube_gaps.py` (1.4 minutes with the channels of the tubes already in `benchmarks/cache/nanotube_gaps`, and about 5 minutes more when they have to be computed, on eight processes).

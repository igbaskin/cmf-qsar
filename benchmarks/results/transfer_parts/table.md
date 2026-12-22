# Two open parts of calibration transfer

Errors are root-mean-square errors divided by the standard deviation of the property, means over 20 splits.

## Part A. The centring against the number of target samples

### Corn: 40 samples to fit, 40 as the target

Mean over the cells (ordered pairs of instruments and properties).

| target samples in a batch, m | 2 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| measured error of the centred batch | 0.807 | 0.656 | 0.592 | 0.557 | 0.539 |
| error from the formula | 0.809 | 0.654 | 0.592 | 0.557 | 0.539 |

As measured, not centred: 2.070. PLS with PDS from 8 standards: 0.584.

| instruments | property | residual error e | formula within 10 % at every smaller m | samples needed | PLS with PDS | m at which the centring reaches PDS |
|---|---|---|---|---|---|---|
| m5 to mp5 | moisture | 0.708 | yes | 10 | 0.805 | 5 |
| m5 to mp6 | moisture | 0.792 | yes | 5 | 0.879 | 5 |
| m5 to mp5 | oil | 0.456 | yes | 20 | 0.642 | 5 |
| m5 to mp6 | oil | 0.446 | yes | 20 | 0.629 | 5 |
| m5 to mp5 | protein | 0.319 | yes | 40 | 0.337 | never |
| m5 to mp6 | protein | 0.317 | yes | 40 | 0.358 | never |
| m5 to mp5 | starch | 0.467 | yes | 20 | 0.547 | 20 |
| m5 to mp6 | starch | 0.477 | yes | 20 | 0.545 | 20 |
| mp5 to m5 | moisture | 0.669 | yes | 10 | 0.759 | 10 |
| mp5 to mp6 | moisture | 0.475 | yes | 20 | 0.572 | 20 |
| mp5 to m5 | oil | 0.594 | yes | 20 | 0.717 | 5 |
| mp5 to mp6 | oil | 0.601 | yes | 20 | 0.728 | 5 |
| mp5 to m5 | protein | 0.339 | yes | 40 | 0.415 | 40 |
| mp5 to mp6 | protein | 0.308 | yes | 40 | 0.392 | 40 |
| mp5 to m5 | starch | 0.440 | yes | 20 | 0.526 | 20 |
| mp5 to mp6 | starch | 0.506 | yes | 20 | 0.559 | 40 |
| mp6 to m5 | moisture | 0.619 | yes | 20 | 0.847 | 5 |
| mp6 to mp5 | moisture | 0.441 | yes | 20 | 0.487 | never |
| mp6 to m5 | oil | 0.629 | yes | 10 | 0.688 | 20 |
| mp6 to mp5 | oil | 0.613 | yes | 10 | 0.697 | 10 |
| mp6 to m5 | protein | 0.313 | yes | 40 | 0.375 | never |
| mp6 to mp5 | protein | 0.309 | yes | 40 | 0.346 | never |
| mp6 to m5 | starch | 0.473 | yes | 20 | 0.583 | 10 |
| mp6 to mp5 | starch | 0.529 | yes | 20 | 0.594 | 20 |

The formula holds in 100 % of the cells (80 % asked): holds on this set.

### Tablets: 155 samples to fit, 500 as the target

Mean over the cells (ordered pairs of instruments and properties).

| target samples in a batch, m | 2 | 5 | 10 | 20 | 40 | 80 | 160 | 320 | 500 |
|---|---|---|---|---|---|---|---|---|---|
| measured error of the centred batch | 0.775 | 0.535 | 0.464 | 0.404 | 0.374 | 0.359 | 0.349 | 0.344 | 0.343 |
| error from the formula | 0.749 | 0.542 | 0.452 | 0.400 | 0.371 | 0.356 | 0.348 | 0.344 | 0.343 |

As measured, not centred: 1.378. PLS with PDS from 8 standards: 0.406.

| instruments | property | residual error e | formula within 10 % at every smaller m | samples needed | PLS with PDS | m at which the centring reaches PDS |
|---|---|---|---|---|---|---|
| 1 to 2 | assay | 0.344 | yes | 160 | 0.379 | 80 |
| 2 to 1 | assay | 0.317 | yes | 80 | 0.432 | 20 |

The formula holds in 100 % of the cells (80 % asked): holds on this set.

## Part B. The glass standards of the corn set

60 samples to fit, 20 as the target.

| instruments | cosine of the glass difference with the mean corn difference | size of the glass difference (rms) | size of the corn difference (rms) | line of the glasses: offset, gain |
|---|---|---|---|---|
| m5 to mp5 | +0.997 | 0.0642 | 0.0444 | +0.0636, 1.0103 |
| m5 to mp6 | +0.998 | 0.0751 | 0.0561 | +0.0750, 0.9997 |
| mp5 to m5 | +0.997 | 0.0642 | 0.0444 | -0.0625, 0.9856 |
| mp5 to mp6 | +0.986 | 0.0111 | 0.0119 | +0.0113, 0.9893 |
| mp6 to m5 | +0.998 | 0.0751 | 0.0561 | -0.0744, 0.9953 |
| mp6 to mp5 | +0.986 | 0.0111 | 0.0119 | -0.0113, 1.0096 |

Mean error over the 24 cells.

| model | as measured | glass difference | glass offset and gain | mean difference of 8 corn standards | each instrument centred |
|---|---|---|---|---|---|
| kernel ridge on the slopes | 2.109 | 1.855 | 2.114 | 0.498 | 0.531 |
| PLS on the plain spectra | 2.404 | 2.166 | 2.429 | 0.543 | 0.567 |

| model | cells where the glass difference is below as measured | cells where it is within 1.1 times the corn standards | cells where offset and gain is worse than the difference |
|---|---|---|---|
| kernel ridge on the slopes | 13 of 24 | 0 of 24 | 13 of 24 |
| PLS on the plain spectra | 15 of 24 | 0 of 24 | 15 of 24 |

The glass helps (16 cells asked): no. The glass replaces corn standards (16 cells asked): no.

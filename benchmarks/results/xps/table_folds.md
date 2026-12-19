# C 1s binding energies: the spread over sets of folds (plan item LP6)

5 runs on 1000 computed molecules that differ only in the set of 5 folds (seeds 0, 1, 2, 3, 4). The folds decide the ridge parameter and the kernel width of a model. The model is then fitted on all computed atoms, so the folds change the errors on the measured molecules only through these two settings.

Mean absolute error in eV: the mean over the sets, and the lowest and the highest set in brackets. The last column lists the kernel widths that were chosen, in units of the median distance.

| Model | Computed set, cross-validation | Validation molecules | Evaluation molecules | Kernel widths chosen |
|---|---|---|---|---|
| mean of the training set | 1.332 (1.331 to 1.333) | 2.291 (2.291 to 2.291) | 2.241 (2.241 to 2.241) |  |
| lookup by bonded environment, 4 bonds | 0.550 (0.544 to 0.555) | 0.876 (0.876 to 0.876) | 1.074 (1.074 to 1.074) |  |
| linear regression on Gasteiger charge and potential | 0.633 (0.632 to 0.633) | 0.802 (0.802 to 0.802) | 0.740 (0.740 to 0.740) |  |
| Gaussian kernel on Gasteiger charge and potential | 0.593 (0.591 to 0.595) | 0.649 (0.649 to 0.649) | 0.593 (0.593 to 0.593) | 0.5 |
| linear regression on xtb charge and potential | 0.331 (0.330 to 0.331) | 0.473 (0.473 to 0.473) | 0.451 (0.451 to 0.451) |  |
| Gaussian kernel on xtb charge and potential | 0.305 (0.304 to 0.306) | 0.503 (0.503 to 0.503) | 0.511 (0.511 to 0.511) | 0.5 |
| atom-centred counts, linear | 0.350 (0.349 to 0.351) | 0.506 (0.506 to 0.506) | 0.500 (0.500 to 0.500) |  |
| atom-centred counts, Gaussian kernel | 0.237 (0.237 to 0.238) | 0.687 (0.592 to 0.710) | 1.153 (0.695 to 1.267) | 4, 8 |
| counts with xtb charge and potential, linear | 0.248 (0.247 to 0.250) | 0.546 (0.543 to 0.547) | 0.670 (0.666 to 0.672) |  |
| counts with xtb charge and potential, Gaussian | 0.118 (0.117 to 0.119) | 0.397 (0.397 to 0.397) | 0.708 (0.708 to 0.708) | 8 |
| counts to 1.8 A, linear | 0.554 (0.552 to 0.556) | 0.670 (0.670 to 0.670) | 0.702 (0.702 to 0.702) |  |
| counts to 1.8 A, Gaussian kernel | 0.484 (0.483 to 0.486) | 0.601 (0.598 to 0.606) | 0.648 (0.638 to 0.656) | 2, 4 |
| counts to 1.8 A, with xtb charge and potential, Gaussian | 0.174 (0.173 to 0.175) | 0.319 (0.319 to 0.319) | 0.302 (0.302 to 0.302) | 1 |
| counts to 2.8 A, linear | 0.484 (0.483 to 0.485) | 0.611 (0.610 to 0.615) | 0.666 (0.664 to 0.669) |  |
| counts to 2.8 A, Gaussian kernel | 0.381 (0.379 to 0.383) | 0.542 (0.542 to 0.542) | 0.541 (0.541 to 0.541) | 2 |
| counts to 2.8 A, with xtb charge and potential, Gaussian | 0.139 (0.137 to 0.140) | 0.324 (0.320 to 0.343) | 0.345 (0.344 to 0.348) | 2, 4 |
| counts to 3.8 A, linear | 0.417 (0.416 to 0.418) | 0.492 (0.489 to 0.494) | 0.603 (0.601 to 0.603) |  |
| counts to 3.8 A, Gaussian kernel | 0.299 (0.297 to 0.302) | 0.550 (0.549 to 0.552) | 0.493 (0.485 to 0.495) | 2 |
| counts to 3.8 A, with xtb charge and potential, Gaussian | 0.122 (0.122 to 0.123) | 0.343 (0.322 to 0.424) | 0.376 (0.368 to 0.404) | 2, 4 |
| local field, rho 0.25, linear | 0.450 (0.447 to 0.454) | 0.841 (0.841 to 0.841) | 0.758 (0.757 to 0.760) |  |
| local field, rho 0.25, Gaussian kernel | 0.312 (0.310 to 0.315) | 0.746 (0.746 to 0.746) | 0.883 (0.883 to 0.883) | 1 |
| local field, rho 0.25, with xtb charge and potential, Gaussian | 0.154 (0.148 to 0.157) | 0.386 (0.373 to 0.395) | 0.643 (0.576 to 0.744) | 2, 4 |
| local field, rho 0.5, linear | 0.379 (0.377 to 0.381) | 0.664 (0.664 to 0.664) | 0.609 (0.609 to 0.609) |  |
| local field, rho 0.5, Gaussian kernel | 0.307 (0.304 to 0.310) | 0.523 (0.523 to 0.523) | 0.693 (0.693 to 0.693) | 1 |
| local field, rho 0.5, with xtb charge and potential, Gaussian | 0.162 (0.161 to 0.163) | 0.300 (0.294 to 0.325) | 0.353 (0.337 to 0.419) | 2, 8 |
| local field, rho 1, linear | 0.371 (0.370 to 0.373) | 0.553 (0.553 to 0.553) | 0.559 (0.559 to 0.559) |  |
| local field, rho 1, Gaussian kernel | 0.322 (0.319 to 0.324) | 0.422 (0.422 to 0.422) | 0.465 (0.465 to 0.465) | 1 |
| local field, rho 1, with xtb charge and potential, Gaussian | 0.159 (0.158 to 0.163) | 0.277 (0.264 to 0.280) | 0.304 (0.303 to 0.310) | 4, 8 |
| local field, rho 2, linear | 0.398 (0.397 to 0.400) | 0.628 (0.628 to 0.628) | 0.614 (0.614 to 0.614) |  |
| local field, rho 2, Gaussian kernel | 0.360 (0.357 to 0.364) | 0.444 (0.444 to 0.444) | 0.478 (0.478 to 0.478) | 1 |
| local field, rho 2, with xtb charge and potential, Gaussian | 0.170 (0.167 to 0.172) | 0.317 (0.317 to 0.317) | 0.322 (0.322 to 0.322) | 4 |
| local field, rho 4, linear | 0.437 (0.436 to 0.439) | 0.644 (0.644 to 0.644) | 0.552 (0.552 to 0.552) |  |
| local field, rho 4, Gaussian kernel | 0.337 (0.336 to 0.338) | 0.469 (0.469 to 0.469) | 0.488 (0.488 to 0.488) | 0.5 |
| local field, rho 4, with xtb charge and potential, Gaussian | 0.159 (0.153 to 0.171) | 0.330 (0.316 to 0.333) | 0.331 (0.315 to 0.335) | 0.5, 1 |

## The comparison of the gate in each set of folds

The field model and the reference are chosen on the validation molecules. The difference is the mean absolute error of the field model minus that of the reference on the evaluation molecules, in eV, with a 95 % interval over molecules.

| Seed | Field model chosen | Reference chosen | Difference |
|---|---|---|---|
| 0 | local field, rho 1, with xtb charge and potential, Gaussian | counts to 1.8 A, with xtb charge and potential, Gaussian | +0.001 [-0.047, +0.058] |
| 1 | local field, rho 1, with xtb charge and potential, Gaussian | counts to 1.8 A, with xtb charge and potential, Gaussian | +0.001 [-0.048, +0.058] |
| 2 | local field, rho 1, with xtb charge and potential, Gaussian | counts to 1.8 A, with xtb charge and potential, Gaussian | +0.008 [-0.038, +0.059] |
| 3 | local field, rho 1, with xtb charge and potential, Gaussian | counts to 1.8 A, with xtb charge and potential, Gaussian | +0.001 [-0.049, +0.056] |
| 4 | local field, rho 1, with xtb charge and potential, Gaussian | counts to 1.8 A, with xtb charge and potential, Gaussian | +0.001 [-0.048, +0.057] |

## One fixed pair of models in each set of folds

Field model: local field, rho 1, with xtb charge and potential, Gaussian. Reference: counts to 1.8 A, with xtb charge and potential, Gaussian. No model is chosen here, so the difference shows the effect of the folds alone. Mean absolute error on the evaluation molecules, eV.

| Seed | Field model | Reference | Difference |
|---|---|---|---|
| 0 | 0.303 | 0.302 | +0.001 |
| 1 | 0.303 | 0.302 | +0.001 |
| 2 | 0.310 | 0.302 | +0.008 |
| 3 | 0.303 | 0.302 | +0.001 |
| 4 | 0.303 | 0.302 | +0.001 |

Mean difference +0.002 eV; standard deviation over the sets 0.003 eV; the field model is the better one in 0 of 5 sets.

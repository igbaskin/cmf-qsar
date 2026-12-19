# C 1s binding energies of carbon atoms (plan item LP6): all computed molecules

Training: 8637 carbon atoms of 2116 computed molecules of the AugerNet release (5 folds, whole molecules held out). Test: 570 measured values in 113 molecules, split by the release into validation and evaluation molecules. Standard deviation of the values: 1.65 eV computed, 2.57 eV measured.

Mean absolute error in eV. "Small" and "large" are the measured molecules with at most 9 and with more than 9 heavy atoms; the computed molecules have at most 9.

| Model | Computed set, cross-validation | Validation molecules | Evaluation molecules | Small molecules | Large molecules | Setting |
|---|---|---|---|---|---|---|
| mean of the training set | 1.345 | 2.305 | 2.267 | 2.115 | 2.461 |  |
| lookup by bonded environment, 4 bonds | 0.510 | 0.880 | 1.134 | 0.904 | 1.114 | measured atoms read at depth: {0: 134, 1: 295, 2: 115, 3: 8, 4: 18} |
| linear regression on Gasteiger charge and potential | 0.631 | 0.811 | 0.753 | 0.644 | 0.924 | E = 291.50 +10.56 q -0.39 V |
| Gaussian kernel on Gasteiger charge and potential | 0.584 | 0.697 | 0.602 | 0.503 | 0.800 | width 0.5 x median; ridge 0.1 |
| linear regression on xtb charge and potential | 0.330 | 0.469 | 0.447 | 0.382 | 0.535 | E = 291.31 +23.72 q +11.22 V |
| Gaussian kernel on xtb charge and potential | 0.305 | 0.465 | 0.486 | 0.344 | 0.610 | width 0.5 x median; ridge 0.001 |
| atom-centred counts, linear | 0.355 | 0.506 | 0.477 | 0.485 | 0.499 | 15 atom types in 6 shells; ridge 0.01 |
| atom-centred counts, Gaussian kernel | 0.210 | 0.638 | 0.863 | 0.417 | 1.095 | width 4 x median; ridge 0.0001 |
| counts with xtb charge and potential, linear | 0.250 | 0.564 | 0.655 | 0.498 | 0.724 | ridge 1e-09 |
| counts with xtb charge and potential, Gaussian | 0.106 | 0.389 | 0.785 | 0.315 | 0.866 | width 8 x median; ridge 1e-05 |
| counts to 1.8 A, linear | 0.558 | 0.716 | 0.733 | 0.621 | 0.831 | ridge 1e-09 |
| counts to 1.8 A, Gaussian kernel | 0.484 | 0.615 | 0.669 | 0.524 | 0.763 | width 2 x median; ridge 0.001 |
| counts to 1.8 A, with xtb charge and potential, Gaussian | 0.172 | 0.297 | 0.287 | 0.266 | 0.318 | width 1 x median; ridge 0.001 |
| counts to 2.8 A, linear | 0.491 | 0.612 | 0.672 | 0.579 | 0.707 | ridge 0.1 |
| counts to 2.8 A, Gaussian kernel | 0.367 | 0.523 | 0.531 | 0.438 | 0.619 | width 2 x median; ridge 0.001 |
| counts to 2.8 A, with xtb charge and potential, Gaussian | 0.126 | 0.288 | 0.296 | 0.323 | 0.261 | width 2 x median; ridge 0.0001 |
| counts to 3.8 A, linear | 0.426 | 0.495 | 0.598 | 0.517 | 0.576 | ridge 1e-09 |
| counts to 3.8 A, Gaussian kernel | 0.279 | 0.513 | 0.523 | 0.373 | 0.667 | width 1 x median; ridge 0.01 |
| counts to 3.8 A, with xtb charge and potential, Gaussian | 0.108 | 0.286 | 0.299 | 0.310 | 0.275 | width 2 x median; ridge 0.0001 |
| local field, rho 0.25, linear | 0.443 | 0.778 | 0.731 | 0.736 | 0.773 | 255 channels, 11.8 atoms per environment, features 5 s; ridge 1e-05 |
| local field, rho 0.25, Gaussian kernel | 0.262 | 0.597 | 0.694 | 0.436 | 0.860 | width 1 x median; ridge 0.01 |
| local field, rho 0.25, with xtb charge and potential, Gaussian | 0.130 | 0.365 | 0.508 | 0.295 | 0.582 | width 4 x median; ridge 0.0001 |
| local field, rho 0.5, linear | 0.378 | 0.635 | 0.579 | 0.550 | 0.666 | 255 channels, 10.8 atoms per environment, features 5 s; ridge 1e-09 |
| local field, rho 0.5, Gaussian kernel | 0.263 | 0.405 | 0.485 | 0.372 | 0.520 | width 1 x median; ridge 0.01 |
| local field, rho 0.5, with xtb charge and potential, Gaussian | 0.139 | 0.296 | 0.333 | 0.296 | 0.333 | width 2 x median; ridge 0.001 |
| local field, rho 1, linear | 0.373 | 0.544 | 0.554 | 0.536 | 0.563 | 255 channels, 8.2 atoms per environment, features 4 s; ridge 1e-09 |
| local field, rho 1, Gaussian kernel | 0.291 | 0.383 | 0.428 | 0.385 | 0.426 | width 1 x median; ridge 0.01 |
| local field, rho 1, with xtb charge and potential, Gaussian | 0.138 | 0.282 | 0.322 | 0.316 | 0.288 | width 4 x median; ridge 0.0001 |
| local field, rho 2, linear | 0.403 | 0.618 | 0.623 | 0.565 | 0.678 | 255 channels, 4.6 atoms per environment, features 4 s; ridge 1e-09 |
| local field, rho 2, Gaussian kernel | 0.324 | 0.529 | 0.612 | 0.536 | 0.606 | width 0.5 x median; ridge 0.01 |
| local field, rho 2, with xtb charge and potential, Gaussian | 0.157 | 0.283 | 0.307 | 0.278 | 0.313 | width 2 x median; ridge 0.001 |
| local field, rho 4, linear | 0.440 | 0.656 | 0.576 | 0.544 | 0.690 | 255 channels, 3.8 atoms per environment, features 4 s; ridge 1e-09 |
| local field, rho 4, Gaussian kernel | 0.315 | 0.461 | 0.504 | 0.469 | 0.496 | width 0.5 x median; ridge 0.01 |
| local field, rho 4, with xtb charge and potential, Gaussian | 0.138 | 0.330 | 0.320 | 0.363 | 0.286 | width 0.5 x median; ridge 0.001 |

Field model chosen on the validation molecules: local field, rho 1, with xtb charge and potential, Gaussian. Reference chosen on the validation molecules: counts to 3.8 A, with xtb charge and potential, Gaussian.

Field model minus reference, mean absolute error in eV with a 95 % interval over molecules: +0.023 [-0.013, +0.059] on the evaluation molecules, +0.009 [-0.022, +0.040] on all measured atoms.

Published network on the same split (arXiv 2604.27070, all 2,116 computed molecules): 0.27 eV on the validation and 0.33 eV on the evaluation molecules.

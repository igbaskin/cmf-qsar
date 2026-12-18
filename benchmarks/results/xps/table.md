# C 1s binding energies of carbon atoms (plan item LP6)

Training: 4074 carbon atoms of 1000 computed molecules of the AugerNet release (5 folds, whole molecules held out). Test: 570 measured values in 113 molecules, split by the release into validation and evaluation molecules. Standard deviation of the values: 1.62 eV computed, 2.57 eV measured.

Mean absolute error in eV. "Small" and "large" are the measured molecules with at most 9 and with more than 9 heavy atoms; the computed molecules have at most 9.

| Model | Computed set, cross-validation | Validation molecules | Evaluation molecules | Small molecules | Large molecules | Setting |
|---|---|---|---|---|---|---|
| mean of the training set | 1.331 | 2.291 | 2.241 | 2.093 | 2.444 |  |
| lookup by bonded environment, 4 bonds | 0.550 | 0.876 | 1.074 | 0.912 | 1.040 | measured atoms read at depth: {-1: 12, 0: 167, 1: 306, 2: 83, 3: 2} |
| linear regression on Gasteiger charge and potential | 0.632 | 0.802 | 0.740 | 0.638 | 0.909 | E = 291.49 +10.77 q -0.14 V |
| Gaussian kernel on Gasteiger charge and potential | 0.591 | 0.649 | 0.593 | 0.484 | 0.762 | width 0.5 x median; ridge 0.1 |
| linear regression on xtb charge and potential | 0.331 | 0.473 | 0.451 | 0.384 | 0.542 | E = 291.31 +23.92 q +11.36 V |
| Gaussian kernel on xtb charge and potential | 0.305 | 0.503 | 0.511 | 0.360 | 0.658 | width 0.5 x median; ridge 0.001 |
| atom-centred counts, linear | 0.350 | 0.506 | 0.500 | 0.505 | 0.501 | 15 atom types in 6 shells; ridge 0.1 |
| atom-centred counts, Gaussian kernel | 0.238 | 0.592 | 0.695 | 0.526 | 0.765 | width 4 x median; ridge 0.0001 |
| counts with xtb charge and potential, linear | 0.248 | 0.546 | 0.671 | 0.501 | 0.720 | ridge 0.0001 |
| counts with xtb charge and potential, Gaussian | 0.117 | 0.397 | 0.708 | 0.329 | 0.782 | width 8 x median; ridge 1e-05 |
| counts to 1.8 A, linear | 0.553 | 0.670 | 0.702 | 0.605 | 0.769 | ridge 1e-09 |
| counts to 1.8 A, Gaussian kernel | 0.484 | 0.598 | 0.638 | 0.508 | 0.732 | width 2 x median; ridge 0.01 |
| counts to 1.8 A, with xtb charge and potential, Gaussian | 0.175 | 0.319 | 0.302 | 0.291 | 0.331 | width 1 x median; ridge 0.001 |
| counts to 2.8 A, linear | 0.484 | 0.610 | 0.665 | 0.580 | 0.697 | ridge 0.01 |
| counts to 2.8 A, Gaussian kernel | 0.379 | 0.542 | 0.541 | 0.418 | 0.668 | width 2 x median; ridge 0.001 |
| counts to 2.8 A, with xtb charge and potential, Gaussian | 0.139 | 0.320 | 0.344 | 0.347 | 0.316 | width 2 x median; ridge 0.001 |
| counts to 3.8 A, linear | 0.418 | 0.489 | 0.602 | 0.524 | 0.568 | ridge 0.01 |
| counts to 3.8 A, Gaussian kernel | 0.297 | 0.549 | 0.495 | 0.421 | 0.626 | width 2 x median; ridge 0.001 |
| counts to 3.8 A, with xtb charge and potential, Gaussian | 0.122 | 0.424 | 0.404 | 0.360 | 0.469 | width 2 x median; ridge 0.0001 |
| local field, rho 0.25, linear | 0.454 | 0.841 | 0.760 | 0.740 | 0.863 | 255 channels, 11.8 atoms per environment, features 7 s; ridge 0.0001 |
| local field, rho 0.25, Gaussian kernel | 0.312 | 0.746 | 0.883 | 0.512 | 1.126 | width 1 x median; ridge 0.01 |
| local field, rho 0.25, with xtb charge and potential, Gaussian | 0.156 | 0.395 | 0.576 | 0.326 | 0.649 | width 2 x median; ridge 0.001 |
| local field, rho 0.5, linear | 0.381 | 0.664 | 0.609 | 0.540 | 0.735 | 255 channels, 10.8 atoms per environment, features 6 s; ridge 1e-06 |
| local field, rho 0.5, Gaussian kernel | 0.306 | 0.523 | 0.693 | 0.468 | 0.752 | width 1 x median; ridge 0.01 |
| local field, rho 0.5, with xtb charge and potential, Gaussian | 0.162 | 0.325 | 0.419 | 0.328 | 0.417 | width 2 x median; ridge 0.001 |
| local field, rho 1, linear | 0.371 | 0.553 | 0.559 | 0.534 | 0.579 | 255 channels, 8.2 atoms per environment, features 6 s; ridge 1e-08 |
| local field, rho 1, Gaussian kernel | 0.319 | 0.422 | 0.465 | 0.423 | 0.464 | width 1 x median; ridge 0.01 |
| local field, rho 1, with xtb charge and potential, Gaussian | 0.158 | 0.280 | 0.303 | 0.310 | 0.273 | width 4 x median; ridge 0.0001 |
| local field, rho 2, linear | 0.397 | 0.628 | 0.614 | 0.563 | 0.681 | 255 channels, 4.6 atoms per environment, features 5 s; ridge 1e-09 |
| local field, rho 2, Gaussian kernel | 0.358 | 0.444 | 0.478 | 0.440 | 0.483 | width 1 x median; ridge 0.01 |
| local field, rho 2, with xtb charge and potential, Gaussian | 0.169 | 0.317 | 0.322 | 0.302 | 0.338 | width 4 x median; ridge 0.0001 |
| local field, rho 4, linear | 0.437 | 0.644 | 0.552 | 0.537 | 0.661 | 255 channels, 3.8 atoms per environment, features 5 s; ridge 1e-09 |
| local field, rho 4, Gaussian kernel | 0.338 | 0.469 | 0.488 | 0.480 | 0.476 | width 0.5 x median; ridge 0.01 |
| local field, rho 4, with xtb charge and potential, Gaussian | 0.157 | 0.333 | 0.335 | 0.365 | 0.302 | width 1 x median; ridge 0.001 |

Field model chosen on the validation molecules: local field, rho 1, with xtb charge and potential, Gaussian. Reference chosen on the validation molecules: counts to 1.8 A, with xtb charge and potential, Gaussian.

Field model minus reference, mean absolute error in eV with a 95 % interval over molecules: +0.001 [-0.047, +0.058] on the evaluation molecules, -0.019 [-0.058, +0.023] on all measured atoms.

Published network on the same split (arXiv 2604.27070, all 2,116 computed molecules): 0.27 eV on the validation and 0.33 eV on the evaluation molecules.

## The spectrum built from the predicted lines

The spectrum of a molecule is the sum of one line per carbon atom at its predicted binding energy. Every line has the same area and the same shape: a Voigt profile with a Lorentzian width of 0.1 eV (the lifetime of the C 1s hole) and a Gaussian width that stands for the instrument and the vibrations. All widths are full widths at half maximum. Vibrational structure and shake-up lines are not modelled.

The release holds measured line positions and no recorded curves. So the curve that a predicted spectrum is compared with is built from the measured line positions with the same line shape.

* **Line error, atom known**: mean absolute error in eV when each predicted line is compared with the measured line of the same atom.
* **Line error, by energy order**: the same when the lines of a molecule are matched in order of energy. This is what a spectrum can show, because it does not say which atom gives which line.
* **Offset of a molecule** and **error of the line spacings**: the error of a line is split into the mean error of the lines of its molecule (the offset; its mean absolute value over molecules is given) and the rest (the mean absolute error of the lines after the offset of their molecule is removed). Both are for the molecules with several different lines.
* **Similarity**: the integral of the product of the two curves divided by the square root of their two self-integrals (the cosine); 1 means identical curves. Mean over molecules.
* **Similarity after a shift**: the highest similarity when the predicted spectrum may move as a whole by up to 2 eV, as after a calibration of the energy scale. For a molecule with one measured line it is 1 whenever the predicted line is within that shift, so the value for the molecules with several different lines is given too.
* **Same number of peaks**: the molecules whose two curves have the same number of maxima (prominence at least 5 % of the highest point).
* **Own molecule found**: the molecules whose predicted spectrum is more similar to their own measured-line spectrum than to that of every other measured molecule.

### Evaluation molecules: 50 molecules, 285 lines, 34 molecules with several different lines; Gaussian width 0.6 eV

| Model | Line error, atom known, eV | Line error, by energy order, eV | Offset of a molecule, eV | Error of the line spacings, eV | Similarity | Similarity after a shift | Similarity after a shift, molecules with several lines | Same number of peaks, % | Own molecule found, % |
|---|---|---|---|---|---|---|---|---|---|
| mean of the training set | 2.241 | 2.241 | 1.491 | 0.785 | 0.122 | 0.592 | 0.713 | 40 | 0 |
| linear regression on xtb charge and potential | 0.451 | 0.451 | 0.410 | 0.230 | 0.618 | 0.935 | 0.907 | 90 | 14 |
| local field, rho 1, Gaussian kernel | 0.465 | 0.460 | 0.389 | 0.347 | 0.632 | 0.913 | 0.882 | 74 | 14 |
| counts to 1.8 A, with xtb charge and potential, Gaussian | 0.302 | 0.301 | 0.275 | 0.174 | 0.721 | 0.964 | 0.953 | 88 | 26 |
| local field, rho 1, with xtb charge and potential, Gaussian | 0.303 | 0.296 | 0.274 | 0.184 | 0.717 | 0.957 | 0.946 | 88 | 22 |

Field model minus reference (local field, rho 1, with xtb charge and potential, Gaussian minus counts to 1.8 A, with xtb charge and potential, Gaussian), mean over molecules with a 95 % interval: similarity -0.004 [-0.076, +0.066], similarity after a shift -0.007 [-0.028, +0.018].

Reference without structure: one line for all carbon atoms of a molecule, placed at the best energy, reaches a similarity of 0.862 on the molecules with several different lines.

### All measured molecules: 113 molecules, 570 lines, 78 molecules with several different lines; Gaussian width 0.6 eV

| Model | Line error, atom known, eV | Line error, by energy order, eV | Offset of a molecule, eV | Error of the line spacings, eV | Similarity | Similarity after a shift | Similarity after a shift, molecules with several lines | Same number of peaks, % | Own molecule found, % |
|---|---|---|---|---|---|---|---|---|---|
| mean of the training set | 2.266 | 2.266 | 1.627 | 0.955 | 0.120 | 0.625 | 0.721 | 36 | 1 |
| linear regression on xtb charge and potential | 0.462 | 0.462 | 0.409 | 0.224 | 0.598 | 0.925 | 0.894 | 91 | 13 |
| local field, rho 1, Gaussian kernel | 0.443 | 0.438 | 0.384 | 0.323 | 0.642 | 0.905 | 0.883 | 81 | 14 |
| counts to 1.8 A, with xtb charge and potential, Gaussian | 0.311 | 0.309 | 0.262 | 0.163 | 0.707 | 0.955 | 0.950 | 91 | 21 |
| local field, rho 1, with xtb charge and potential, Gaussian | 0.292 | 0.285 | 0.249 | 0.182 | 0.755 | 0.957 | 0.943 | 89 | 27 |

Field model minus reference (local field, rho 1, with xtb charge and potential, Gaussian minus counts to 1.8 A, with xtb charge and potential, Gaussian), mean over molecules with a 95 % interval: similarity +0.049 [-0.007, +0.102], similarity after a shift +0.002 [-0.018, +0.026].

Reference without structure: one line for all carbon atoms of a molecule, placed at the best energy, reaches a similarity of 0.859 on the molecules with several different lines.

### The effect of the line width, all measured molecules

| Gaussian width, eV | Model | Similarity | Similarity after a shift | Same number of peaks, % | Own molecule found, % |
|---|---|---|---|---|---|
| 0.3 | counts to 1.8 A, with xtb charge and potential, Gaussian | 0.517 | 0.916 | 84 | 13 |
| 0.3 | local field, rho 1, with xtb charge and potential, Gaussian | 0.564 | 0.918 | 85 | 18 |
| 0.6 | counts to 1.8 A, with xtb charge and potential, Gaussian | 0.707 | 0.955 | 91 | 21 |
| 0.6 | local field, rho 1, with xtb charge and potential, Gaussian | 0.755 | 0.957 | 89 | 27 |
| 1 | counts to 1.8 A, with xtb charge and potential, Gaussian | 0.831 | 0.977 | 89 | 23 |
| 1 | local field, rho 1, with xtb charge and potential, Gaussian | 0.873 | 0.979 | 88 | 33 |

At a Gaussian width of 0.3 eV the reference without structure (one line at the best energy) reaches 0.851 on the molecules with several different lines, and the two models reach 0.896 and 0.889 after a shift. The measured table gives one value to all atoms of a peak that was not resolved, so a narrow line counts against a model that separates such atoms, whether the separation is real or not.

![Spectra of six measured molecules built from the measured and from the predicted lines](spectra.png)

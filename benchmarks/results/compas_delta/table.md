# The gap of polybenzenoid hydrocarbons from the GFN2-xTB gap: cheap references of the correction (tutorial 35)

COMPAS-1D, 8,678 molecules. Every model is the straight line in the GFN2-xTB gap (fitted on the training part) plus a model of what the line leaves. Mean absolute error on the test part, in meV (1 meV = 0.001 eV). Random splits 80/10/10; a size split trains on molecules of fewer than N rings and tests on those of N rings.

| Model | random0 | random1 | random2 | size8 | size9 | size10 |
|---|---:|---:|---:|---:|---:|---:|
| xTB line alone | 36.2 | 35.1 | 35.1 | 37.7 | 36.1 | 34.8 |
| xTB line + ridge on the counts | 31.9 | 30.2 | 31.1 | 32.0 | 30.8 | 31.0 |
| xTB line + Gaussian kernel on the counts | 30.7 | 29.2 | 30.1 | 48.8 | 32.3 | 31.2 |
| xTB line + random forest on the counts | 34.9 | 33.9 | 34.4 | 107.1 | 96.1 | 87.6 |
| xTB line + random forest on the RDKit descriptors | 24.4 | 24.1 | 23.0 | 94.6 | 75.3 | 102.5 |
| xTB line + fields of the remainder (Gaussian layer) | 19.7 | 17.5 | 18.3 | 38.8 | 24.1 | 21.4 |
| the same fields, attenuation grid widened to 0.02-20 | 19.9 | 19.2 | 19.0 | 37.6 | 27.0 | 21.4 |

## The fields against each reference

Mean absolute error of the field model minus that of the reference, in meV, with a 95 % bootstrap interval over the test molecules. Below zero: the fields are better.

| Reference | random0 | random1 | random2 | size8 | size9 | size10 |
|---|---|---|---|---|---|---|
| xTB line alone | -16.5 [-18.3, -14.7] | -17.7 [-19.5, -15.9] | -16.8 [-18.7, -14.9] | +1.1 [-3.1, +5.2] | -12.0 [-13.3, -10.8] | -13.4 [-14.0, -12.7] |
| xTB line + ridge on the counts | -12.2 [-13.9, -10.5] | -12.8 [-14.3, -11.1] | -12.8 [-14.4, -11.2] | +6.9 [+3.0, +10.6] | -6.7 [-7.9, -5.5] | -9.5 [-10.2, -8.9] |
| xTB line + Gaussian kernel on the counts | -11.0 [-12.6, -9.4] | -11.8 [-13.2, -10.2] | -11.9 [-13.5, -10.2] | -10.0 [-14.6, -5.4] | -8.2 [-9.4, -7.0] | -9.7 [-10.4, -9.1] |
| xTB line + random forest on the counts | -15.2 [-17.0, -13.2] | -16.4 [-18.3, -14.5] | -16.1 [-18.1, -14.1] | -68.3 [-74.4, -62.3] | -72.0 [-74.4, -69.5] | -66.2 [-67.6, -64.8] |
| xTB line + random forest on the RDKit descriptors | -4.7 [-6.0, -3.3] | -6.6 [-7.9, -5.4] | -4.7 [-6.2, -3.3] | -55.7 [-61.5, -50.3] | -51.2 [-53.4, -48.9] | -81.1 [-82.2, -80.0] |

## The attenuation grid of the field model

| Split | Grid | Configuration | Attenuation per group (A^-2) | Layer width | Ridge | Wide grid minus stored grid, MAE in meV |
|---|---|---|---|---|---|---|
| random0 | 0.1-5 (the study) | gauss | A 0.5, B 0.1, C 0.2, D 0.1, E 0.2 | 1 | 0.01 |  |
| random0 | 0.02-20 | gauss | A 0.2, B 0.02, C 0.05, D 0.05, E 0.1 | 0.5 | 0.001 | +0.2 [-0.3, +0.8] |
| random1 | 0.1-5 (the study) | gauss | A 0.1, B 0.1, C 0.1, D 0.1, E 0.1 | 1 | 0.01 |  |
| random1 | 0.02-20 | gauss | A 0.1, B 0.02, C 0.05, D 0.05, E 0.02 | 0.5 | 0.003 | +1.7 [+1.1, +2.4] |
| random2 | 0.1-5 (the study) | gauss | A 0.2, B 0.1, C 0.2, D 0.1, E 0.1 | 1 | 0.01 |  |
| random2 | 0.02-20 | gauss | A 0.2, B 0.02, C 0.1, D 0.05, E 0.02 | 0.25 | 0.0003 | +0.8 [+0.2, +1.3] |
| size8 | 0.1-5 (the study) | per-group | A 1, B 1, C 0.5, D 0.1, E 0.2 | - | 0.1 |  |
| size8 | 0.02-20 | per-group | A 0.7, B 0.7, C 0.35, D 0.05, E 0.2 | - | 0.1 | -1.3 [-2.0, -0.5] |
| size9 | 0.1-5 (the study) | gauss | A 1, B 0.1, C 0.5, D 0.2, E 0.5 | 1 | 0.1 |  |
| size9 | 0.02-20 | gauss | A 0.02, B 0.02, C 0.02, D 0.02, E 0.02 | 0.5 | 0.03 | +2.9 [+2.1, +3.8] |
| size10 | 0.1-5 (the study) | gauss | A 0.5, B 0.1, C 0.1, D 0.2, E 0.5 | 2 | 0.03 |  |
| size10 | 0.02-20 | gauss | A 0.05, B 0.1, C 0.1, D 0.2, E 0.35 | 2 | 0.03 | -0.0 [-0.1, +0.0] |

Settings of the references (chosen on the training part):

* random0: ridge on the counts: ridge 1; Gaussian kernel on the counts: width 32, ridge 0.0001; random forest on the counts: trees 300; random forest on the RDKit descriptors: trees 300
* random1: ridge on the counts: ridge 0.1; Gaussian kernel on the counts: width 32, ridge 0.0001; random forest on the counts: trees 300; random forest on the RDKit descriptors: trees 300
* random2: ridge on the counts: ridge 0.0001; Gaussian kernel on the counts: width 32, ridge 0.0001; random forest on the counts: trees 300; random forest on the RDKit descriptors: trees 300
* size8: ridge on the counts: ridge 0.0001; Gaussian kernel on the counts: width 2, ridge 0.01; random forest on the counts: trees 300; random forest on the RDKit descriptors: trees 300
* size9: ridge on the counts: ridge 0.1; Gaussian kernel on the counts: width 32, ridge 0.0001; random forest on the counts: trees 300; random forest on the RDKit descriptors: trees 300
* size10: ridge on the counts: ridge 0.0001; Gaussian kernel on the counts: width 32, ridge 0.0001; random forest on the counts: trees 300; random forest on the RDKit descriptors: trees 300

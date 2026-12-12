# The kernel layer: linear, Gaussian, mixed or arc-cosine, against cheap models

`benchmarks/run_kernel_layer.py`. Every number is a mean absolute error (MAE) unless the heading says q2. The field kernel is the rotation-invariant autocorrelation. The layers are the ones of `--kernel-layer`; the ridge, the width and the weights are chosen inside the training part of every case.

## Small sets: seven cyclodextrin guest tables, ten-fold cross-validation, three repeats (q2)

| Guest table | linear | Gaussian, width searched | mixed | arc-cosine | nearest neighbour | k nearest neighbours | counts | counts, mixed | the layer of the highest evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dimethyl_beta, 43 guests | +0.343 | +0.389 | +0.387 | +0.380 | -0.033 | -0.011 | +0.328 | +0.239 | +0.390 |
| methyl_beta, 77 guests | +0.490 | +0.586 | +0.578 | +0.539 | +0.313 | +0.303 | +0.366 | +0.592 | +0.586 |
| sbe_beta, 135 guests | +0.376 | +0.366 | +0.407 | +0.412 | -0.162 | +0.296 | +0.289 | +0.300 | +0.369 |
| hp_beta, 135 guests | +0.543 | +0.542 | +0.554 | +0.563 | +0.194 | +0.370 | +0.378 | +0.438 | +0.545 |
| gamma, 292 guests | +0.477 | +0.515 | +0.526 | +0.510 | +0.302 | +0.428 | +0.356 | +0.419 | +0.516 |
| alpha, 827 guests | +0.303 | +0.493 | +0.460 | +0.448 | +0.202 | +0.377 | +0.196 | +0.399 | +0.493 |
| beta, 1162 guests | +0.441 | +0.555 | +0.551 | +0.545 | +0.307 | +0.453 | +0.311 | +0.457 | +0.554 |

Mixed layer minus linear kernel, mean absolute error, with a 95 % bootstrap interval over the guests:

| Guest table | Mixed minus linear | Mixed minus k nearest neighbours | Count kernel with the mixed layer minus count kernel |
|---|---|---|---|
| dimethyl_beta, 43 guests | -0.030 [-0.062, +0.001] | -0.096 [-0.188, -0.017] | +0.002 [-0.028, +0.036] |
| methyl_beta, 77 guests | -0.052 [-0.094, -0.010] | -0.096 [-0.160, -0.034] | -0.106 [-0.173, -0.040] |
| sbe_beta, 135 guests | -0.019 [-0.037, -0.002] | -0.052 [-0.095, -0.009] | -0.012 [-0.032, +0.008] |
| hp_beta, 135 guests | -0.012 [-0.040, +0.019] | -0.059 [-0.109, -0.010] | -0.072 [-0.117, -0.028] |
| gamma, 292 guests | -0.026 [-0.043, -0.009] | -0.052 [-0.080, -0.021] | -0.032 [-0.066, +0.001] |
| alpha, 827 guests | -0.084 [-0.100, -0.068] | -0.026 [-0.045, -0.008] | -0.094 [-0.114, -0.072] |
| beta, 1162 guests | -0.062 [-0.075, -0.048] | -0.049 [-0.063, -0.035] | -0.077 [-0.094, -0.060] |

## Large sets with few labels (MAE)

| Case | linear | Gaussian, width searched | mixed | arc-cosine | nearest neighbour | k nearest neighbours | counts | counts, mixed | the layer of the highest evidence |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| logp_huuskonen, 100 labels | 0.5451 | 0.5287 | 0.5297 | 0.5234 | 0.8963 | 0.7902 | 0.7386 | 0.6804 | 0.5340 |
| logp_huuskonen, 300 labels | 0.4805 | 0.4364 | 0.4364 | 0.4400 | 0.7714 | 0.6759 | 0.7342 | 0.6073 | 0.4360 |
| logp_sangster_p, 100 labels | 0.8271 | 0.8206 | 0.8216 | 0.8190 | 1.3428 | 1.1458 | 1.0159 | 0.9825 | 0.8260 |
| logp_sangster_p, 300 labels | 0.7401 | 0.7277 | 0.7254 | 0.7277 | 1.2159 | 1.0557 | 0.9610 | 0.8931 | 0.7271 |
| logp_sangster_p, 1000 labels | 0.6695 | 0.6136 | 0.6162 | 0.6357 | 1.0248 | 0.8953 | 0.9511 | 0.8169 | 0.6156 |
| solubility_delaney, 100 labels | 0.7362 | 0.7063 | 0.7125 | 0.7003 | 1.2081 | 1.1085 | 0.8518 | 0.7467 | 0.7245 |
| solubility_delaney, 300 labels | 0.6167 | 0.5756 | 0.5726 | 0.5701 | 1.0301 | 0.8979 | 0.8085 | 0.6747 | 0.5703 |
| solubility_aqsoldb_reliable, 100 labels | 0.7735 | 0.7494 | 0.7550 | 0.7403 | 1.2540 | 1.0279 | 0.8845 | 0.7831 | 0.7620 |
| solubility_aqsoldb_reliable, 300 labels | 0.7168 | 0.6423 | 0.6411 | 0.6537 | 1.0689 | 0.8837 | 0.8336 | 0.6960 | 0.6411 |
| boiling_physprop_train, 100 labels | 32.83 | 32.20 | 32.28 | 32.31 | 55.42 | 49.38 | 31.91 | 28.99 | 32.57 |
| boiling_physprop_train, 300 labels | 26.32 | 24.21 | 24.12 | 23.87 | 47.65 | 42.61 | 30.67 | 26.12 | 24.14 |
| boiling_physprop_train, 1000 labels | 21.26 | 17.45 | 17.31 | 17.25 | 39.63 | 35.97 | 30.39 | 23.74 | 17.29 |
| boiling_echemportal, 100 labels | 48.19 | 47.35 | 47.40 | 47.38 | 66.79 | 55.72 | 48.28 | 42.43 | 47.23 |
| boiling_echemportal, 300 labels | 44.46 | 42.05 | 42.34 | 43.04 | 62.57 | 51.94 | 46.66 | 38.84 | 42.12 |
| vapour_physprop_train, 100 labels | 1.2490 | 1.2245 | 1.2318 | 1.2269 | 1.8851 | 1.7718 | 1.0774 | 0.9696 | 1.2490 |
| vapour_physprop_train, 300 labels | 1.0572 | 0.9616 | 0.9688 | 0.9318 | 1.5842 | 1.4315 | 1.0339 | 0.8682 | 0.9665 |
| vapour_echemportal, 100 labels | 2.0285 | 2.0338 | 2.0319 | 2.0451 | 2.8878 | 2.4445 | 1.9946 | 1.7738 | 2.0285 |
| vapour_echemportal, 300 labels | 1.8643 | 1.8395 | 1.8408 | 1.8264 | 2.7950 | 2.2741 | 1.9326 | 1.6692 | 1.8447 |
| vapour_echemportal, 1000 labels | 1.7256 | 1.6769 | 1.6814 | 1.7092 | 2.6177 | 2.1713 | 1.8985 | 1.5829 | 1.6777 |

## Ways to decide: the mean excess of the error over the best layer of each case, in per cent

| Group of cases | Cases | always linear (the default) | always mixed | always Gaussian, width searched | the layer of the highest evidence | arc-cosine, one layer |
|---|---:|---:|---:|---:|---:|---:|
| all cases | 26 | 7.4 | 0.8 | 0.9 | 1.2 | 1.0 |
| small sets (43 to 1,162 guests, cross-validation) | 7 | 10.6 | 0.8 | 1.5 | 1.6 | 2.1 |
| large sets, 100 labels | 8 | 2.6 | 0.8 | 0.4 | 1.5 | 0.2 |
| large sets, 300 or 1,000 labels | 11 | 9.0 | 0.7 | 0.7 | 0.6 | 1.0 |

## The width of the Gaussian layer at the largest size (MAE)

| Set | Labels | 0.125 x median | 0.25 x median | 0.5 x median | 1 x median | 2 x median | 4 x median | 8 x median | Best | At the edge of the wide grid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| logp_huuskonen | 300 | 0.4616 | 0.4490 | 0.4352 | 0.4245 | 0.4388 | 0.5575 | 0.8906 | 1 | no |
| logp_sangster_p | 1000 | 0.6590 | 0.6465 | 0.6303 | 0.6136 | 0.6097 | 0.6944 | 1.0372 | 2 | no |
| solubility_delaney | 300 | 0.5988 | 0.5861 | 0.5694 | 0.5609 | 0.5910 | 0.7362 | 1.0733 | 1 | no |
| solubility_aqsoldb_reliable | 300 | 0.6860 | 0.6644 | 0.6419 | 0.6130 | 0.6042 | 0.7286 | 1.1497 | 2 | no |
| boiling_physprop_train | 1000 | 18.19 | 17.63 | 17.33 | 17.43 | 18.61 | 23.00 | 35.08 | 0.5 | no |
| boiling_echemportal | 300 | 44.25 | 43.75 | 42.88 | 42.05 | 42.08 | 45.03 | 53.55 | 1 | no |
| vapour_physprop_train | 300 | 1.0041 | 0.9669 | 0.9301 | 0.9116 | 0.9832 | 1.3465 | 2.1790 | 1 | no |
| vapour_echemportal | 1000 | 1.7211 | 1.7235 | 1.7042 | 1.6667 | 1.6583 | 1.8374 | 2.4959 | 2 | no |

# What a model of guests adds to size and a few descriptors

## Which group to make next: the stored ranking against size

Eleven R groups of R-COOH on beta-cyclodextrin; the model never saw the group (`run_guest_design.py`). The other rules need no model. The Spearman correlation is taken over the groups whose acid is a measured guest.

| rule | Spearman with the measured values | rank of adamantyl | rank of cyclohexylmethyl | model minus the rule (95 % interval) |
|---|---:|---:|---:|---:|
| model | +0.709 | 1 | 2 | -- |
| heavy atoms | +0.796 | 1 | 3 | -0.087 [-0.466, +0.240] |
| Crippen MR | +0.770 | 1 | 2 | -0.061 [-0.375, +0.238] |
| Crippen logP | +0.689 | 1 | 2 | +0.020 [-0.136, +0.239] |

The model orders 2 of 5 pairs of measured groups of the same size correctly; Crippen MR orders 2 and Crippen logP 2.

## Cross-validation with random folds: q2

| host | guests | mean | size | descriptors | knn | count | field |
|---|---:|---:|---:|---:|---:|---:|---:|
| beta | 1162 | -0.002 | +0.119 | +0.258 | +0.461 | +0.311 | +0.441 |
| alpha | 827 | -0.002 | +0.030 | +0.218 | +0.395 | +0.196 | +0.303 |
| gamma | 292 | -0.007 | +0.133 | +0.308 | +0.464 | +0.356 | +0.477 |

## Cross-validation with folds of whole clusters of guests: q2

| host | guests | mean | size | descriptors | knn | count | field |
|---|---:|---:|---:|---:|---:|---:|---:|
| beta | 1162 | -0.008 | +0.106 | +0.232 | +0.325 | +0.261 | +0.380 |
| alpha | 827 | -0.018 | +0.004 | +0.158 | +0.208 | +0.066 | +0.167 |
| gamma | 292 | -0.070 | -0.050 | -0.094 | +0.240 | +0.198 | +0.380 |

## Field kernel minus a cheap model, whole clusters held out

Mean squared error difference (negative: the field kernel is better) with a 95 % interval from 2000 resamples of the clusters.

| host | field minus descriptors | field minus size | field minus knn | field minus count kernel |
|---|---:|---:|---:|---:|
| beta | -0.098 [-0.140, -0.058] | -0.181 [-0.242, -0.120] | -0.036 [-0.081, +0.006] | -0.079 [-0.126, -0.034] |
| alpha | -0.006 [-0.061, +0.051] | -0.106 [-0.171, -0.038] | +0.026 [-0.025, +0.078] | -0.066 [-0.147, +0.012] |
| gamma | -0.379 [-0.606, -0.134] | -0.345 [-0.641, -0.040] | -0.112 [-0.195, -0.013] | -0.146 [-0.302, -0.018] |

## A new group: every guest that carries it is held out

| host | group | guests | RMSE mean | RMSE size | RMSE descriptors | RMSE knn | RMSE count | RMSE field |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| beta | hexyl | 257 | 1.04 | 0.91 | 0.89 | 0.97 | 0.95 | 0.79 |
| beta | cyclopentyl | 83 | 1.14 | 0.85 | 0.93 | 1.10 | 0.56 | 0.55 |
| beta | cyclohexyl | 122 | 1.11 | 0.93 | 1.05 | 1.00 | 0.68 | 0.75 |
| beta | cyclohexylmethyl | 110 | 1.15 | 0.96 | 1.08 | 1.02 | 0.69 | 0.74 |
| beta | adamantyl | 6 | 1.41 | 1.35 | 1.21 | 0.89 | 0.68 | 0.94 |
| beta | carboxyl | 347 | 0.79 | 0.77 | 0.69 | 0.79 | 0.72 | 0.75 |
| beta | hydroxyl | 221 | 0.97 | 0.83 | 0.79 | 0.85 | 0.74 | 0.58 |
| beta | amine | 217 | 0.73 | 0.73 | 0.64 | 0.75 | 0.66 | 0.67 |
| alpha | hexyl | 225 | 0.87 | 0.83 | 0.78 | 0.84 | 1.06 | 0.88 |
| alpha | cyclopentyl | 51 | 0.44 | 0.36 | 0.61 | 0.49 | 0.39 | 0.48 |
| alpha | cyclohexyl | 65 | 0.45 | 0.42 | 0.69 | 0.52 | 0.54 | 0.49 |
| alpha | cyclohexylmethyl | 57 | 0.41 | 0.39 | 0.72 | 0.48 | 0.45 | 0.51 |
| alpha | adamantyl | 6 | 0.28 | 0.30 | 0.81 | 0.33 | 0.38 | 0.52 |
| alpha | carboxyl | 261 | 0.92 | 0.91 | 0.85 | 0.88 | 0.93 | 0.96 |
| alpha | hydroxyl | 171 | 0.69 | 0.67 | 0.70 | 0.63 | 0.72 | 0.75 |
| alpha | amine | 96 | 0.86 | 0.86 | 0.78 | 0.83 | 0.68 | 0.81 |
| gamma | hexyl | 98 | 1.22 | 1.13 | 1.14 | 1.16 | 1.38 | 1.24 |
| gamma | cyclopentyl | 41 | 1.59 | 1.42 | 1.22 | 1.57 | 1.60 | 1.23 |
| gamma | cyclohexyl | 48 | 1.50 | 1.35 | 1.21 | 1.47 | 1.50 | 1.19 |
| gamma | cyclohexylmethyl | 47 | 1.51 | 1.35 | 1.22 | 1.49 | 1.52 | 1.20 |
| gamma | carboxyl | 74 | 0.88 | 1.26 | 1.27 | 1.21 | 0.81 | 1.00 |
| gamma | hydroxyl | 60 | 1.26 | 1.10 | 1.13 | 1.39 | 1.16 | 1.12 |
| gamma | amine | 19 | 0.78 | 0.75 | 0.78 | 0.92 | 0.80 | 0.84 |

## The split of a prediction over atoms against a plain group regression

Six groups on three hosts. The split is the mean share per heavy atom inside the group minus outside it (`run_guest_atoms.py`). The plain regression has the presence of the six groups and the heavy-atom count.

| reference | pairs with the same sign | Spearman with the split |
|---|---:|---:|
| difference of the mean activities, with and without the group | 14 of 18 | +0.383 |
| coefficient of the group in the regression | 14 of 18 | +0.391 |


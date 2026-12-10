# How large is the difference between two enantiomers?

Plan item MC3, the part left open: not which enantiomer is the better one but by how much. The **eudismic ratio** of a pair is the potency of the better enantiomer divided by that of the weaker one; its logarithm, the **eudismic index**, is the absolute value of the difference between the two pAffinity values. Measured on 3797 held-out pairs of 51 targets, each target fitted on its own, with whole scaffolds held out, ten folds and 10 fold seeds. The error is the mean absolute error in log units.

A pair is one sample here. The two members have identical two-point rows, so the kernel between two pairs is the two-point kernel multiplied by the scalar product of their handedness vectors, and the model is fitted without a constant term. Exchanging the two members of a pair then changes the sign of its predicted difference and nothing else.

## The signed difference, first member minus second

| Model | Pairs | Error, log units | Against the pair model |
|---|---|---|---|
| **the pair model** | 3797 | 0.754 | the model itself |
| the handedness product alone | 3797 | 0.764 | -0.010 (-0.021 to +0.000) |
| the molecule model (13 November) | 3797 | 0.760 | -0.006 (-0.018 to +0.006) |
| the rule, centre of lowest rank | 3797 | 0.771 | -0.017 (-0.038 to +0.004) |
| the rule, centre of highest rank | 3797 | 0.770 | -0.016 (-0.036 to +0.003) |
| zero for every pair | 3797 | 0.765 | -0.011 (-0.030 to +0.008) |

A negative margin means the pair model is more accurate. The interval is a bootstrap over the scaffolds, 4,000 draws.

## The index, the difference without its sign

| Model | Pairs | Error, log units | Against the two-point kernel |
|---|---|---|---|
| **the two-point kernel of the pair** | 3797 | 0.505 | the model itself |
| with the handedness lengths beside it | 3797 | 0.499 | +0.006 (-0.001 to +0.012) |
| the size of the predicted signed difference | 3797 | 0.658 | -0.153 (-0.175 to -0.131) |
| the median of the training pairs | 3797 | 0.509 | -0.004 (-0.017 to +0.009) |
| linear regression on three counts | 3797 | 0.520 | -0.015 (-0.029 to -0.003) |
| a Gaussian kernel on three counts | 3797 | 0.516 | -0.011 (-0.022 to -0.000) |

A negative margin means the field model is more accurate. The interval is a bootstrap over the scaffolds, 4,000 draws.

## The gate

| Part | Model | References it must beat | Met? |
|---|---|---|---|
| the signed difference | the pair model | zero for every pair (-0.011, -0.030 to +0.008); the rule, centre of lowest rank (-0.017, -0.038 to +0.004) | no |
| the index | the two-point kernel of the pair | the median of the training pairs (-0.004, -0.017 to +0.009); linear regression on three counts (-0.015, -0.029 to -0.003); a Gaussian kernel on three counts (-0.011, -0.022 to -0.000) | no |
## Naming the better member, on the same pairs

The measurement of 13 November 2026 asked only which of the two members is the better one. That share is counted here as well, on the same held-out pairs, so that the two questions can be read beside each other. A share whose interval holds 50 % is no better than naming one of the two at random, and a model can name the better member more often than chance while being no more accurate than predicting zero: the first is an ordering, the second is a quantity.

| Model | Pairs | Better member named | 95 % interval |
|---|---|---|---|
| the pair model | 3667 | 55.1 % | 53.5 to 56.7 |
| the handedness product alone | 3667 | 53.9 % | 52.3 to 55.5 |
| the molecule model (13 November) | 3667 | 53.7 % | 52.1 to 55.3 |
| the rule, centre of lowest rank | 3667 | 55.3 % | 53.7 to 56.9 |
| the rule, centre of highest rank | 3667 | 53.9 % | 52.3 to 55.5 |
| zero for every pair | 3667 | 50.0 % | 48.4 to 51.6 |

The regularisation of the pair model is chosen inside the training part of every fold, from six values between 0.001 and 100. Over 5100 folds of 51 targets it sat at an edge of that grid in 45 % of them (37 % at the largest value, 8 % at the smallest), and the median of the chosen values is 10. The handedness product without the two-point kernel was chosen in 22 % of the folds.


The predicted difference against the measured one, over the same pairs:

| Model | Correlation |
|---|---|
| the pair model | +0.277 |
| the handedness product alone | +0.187 |
| the molecule model (13 November) | +0.186 |
| the rule, centre of lowest rank | +0.118 |
| the rule, centre of highest rank | +0.103 |

## The checks that had to hold before a number was read

| Target | Pairs | Largest change when the two members are exchanged | The pair model | Zero | With the signs drawn at random | Zero on those signs |
|---|---|---|---|---|---|---|
| dopamine D2 receptor | 234 | 0.0e+00 | 0.656 | 0.616 | 0.615 | 0.616 |
| serotonin transporter | 201 | 0.0e+00 | 0.760 | 0.759 | 0.763 | 0.759 |

The first column is zero to the precision of the arithmetic, which is the antisymmetry the kernel was built for. The last two columns are the same run with the sign of every measured difference drawn at random: a model that is ahead of zero there would be reading the folds and not the handedness.


## Whole pairs held out instead of whole scaffolds

The main run holds out whole scaffolds, so a held-out pair has no close relative in the training part. Holding out whole pairs instead is the easier task: the training part may hold another pair of the same scaffold. It is reported here and is not part of the gate. Both runs use the same pairs and the same models, and each averages the error of a pair over 10 fold seeds.

| Model | Whole scaffolds held out | Whole pairs held out |
|---|---|---|
| *the signed difference* | | |
| the pair model | 0.754 | 0.720 |
| the handedness product alone | 0.764 | 0.739 |
| the molecule model (13 November) | 0.760 | 0.739 |
| the rule, centre of lowest rank | 0.771 | 0.760 |
| the rule, centre of highest rank | 0.770 | 0.761 |
| zero for every pair | 0.765 | 0.765 |
| *the index* | | |
| the two-point kernel of the pair | 0.505 | 0.479 |
| with the handedness lengths beside it | 0.499 | 0.472 |
| the size of the predicted signed difference | 0.658 | 0.632 |
| the median of the training pairs | 0.509 | 0.499 |
| linear regression on three counts | 0.520 | 0.498 |
| a Gaussian kernel on three counts | 0.516 | 0.485 |

With whole pairs held out the pair model is below predicting zero by 0.044 log units, with an interval from 0.030 to 0.058 that is clear of zero, and below the rule by 0.040 (0.026 to 0.053). The index is then below the median by 0.020 as well, although it stays level with the Gaussian kernel on the three counts (0.006, -0.002 to 0.015). So the difference inside a pair is predicted as a quantity when another pair of the same scaffold sits in the training part, and not when the whole scaffold is held out. The two runs use the same number of training pairs, so what the easier one adds is the near neighbour and nothing else. The gate reads the harder run, because a compound of a series the model has not seen is the case it is for.


## The targets, from the largest

| Target | Pairs | Scaffolds | Mean index |
|---|---|---|---|
| dopamine D2 receptor | 234 | 146 | 0.616 |
| serotonin transporter | 201 | 94 | 0.759 |
| noradrenaline transporter | 192 | 87 | 0.832 |
| PIM1 kinase | 177 | 85 | 0.634 |
| dopamine D3 receptor | 163 | 87 | 0.803 |
| dopamine transporter | 147 | 68 | 0.514 |
| hERG potassium channel | 143 | 106 | 0.300 |
| beta-secretase 1 | 142 | 77 | 1.650 |
| PI3-kinase alpha | 139 | 88 | 0.504 |
| histamine H3 receptor | 120 | 67 | 0.669 |


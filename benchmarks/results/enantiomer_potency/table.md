# Handedness channels and the potency itself (MC3)

7594 molecules of 3797 pairs of mirror images over 51 targets, each target fitted on its own. The target value is the potency (pAffinity) of each molecule. Kernel ridge regression on the two-point kernel, with a handedness block beside it. Ten folds, repeated with 5 fold seeds; the q2 of a target is the mean over the seeds. q2 is 1 minus the squared error divided by the variance; 0 is the level of predicting the mean.

## The potency, scaffolds held out

| Handedness block | Median q2 over the targets | Mean q2 over the targets | Mean change of q2 against the first row (98.75 % interval) | Median change of q2 | Targets where q2 is higher, of 51 | Error over all molecules, log units | Better enantiomer named, all pairs, % | Better enantiomer named, pairs that differ by at least one log unit, % |
|---|---|---|---|---|---|---|---|---|
| Two-point | +0.032 | +0.043 |  |  |  | 1.117 | 50.0 | 50.0 |
| Centres at every centre | -0.043 | -0.008 | -0.052 (-0.101 to -0.012) | -0.030 | 19 | 1.145 | 52.7 | 57.5 |
| Centres at the stereocentres | +0.003 | +0.005 | -0.039 (-0.093 to +0.009) | -0.018 | 20 | 1.138 | 53.4 | 59.1 |
| Shape | +0.017 | +0.013 | -0.030 (-0.063 to +0.004) | -0.017 | 20 | 1.126 | 50.8 | 55.3 |
| Centres at the stereocentres and shape | -0.003 | +0.017 | -0.027 (-0.072 to +0.014) | -0.008 | 23 | 1.125 | 53.7 | 60.1 |

## The potency, pairs held out

| Handedness block | Median q2 over the targets | Mean q2 over the targets | Mean change of q2 against the first row (98.75 % interval) | Median change of q2 | Targets where q2 is higher, of 51 | Error over all molecules, log units | Better enantiomer named, all pairs, % | Better enantiomer named, pairs that differ by at least one log unit, % |
|---|---|---|---|---|---|---|---|---|
| Two-point | +0.173 | +0.191 |  |  |  | 1.028 | 50.0 | 50.0 |
| Centres at every centre | +0.143 | +0.157 | -0.034 (-0.075 to +0.003) | -0.015 | 18 | 1.050 | 54.5 | 61.4 |
| Centres at the stereocentres | +0.170 | +0.182 | -0.009 (-0.048 to +0.031) | -0.003 | 25 | 1.030 | 54.8 | 60.7 |
| Shape | +0.148 | +0.165 | -0.026 (-0.061 to +0.010) | -0.015 | 19 | 1.038 | 51.6 | 56.5 |
| Centres at the stereocentres and shape | +0.164 | +0.184 | -0.007 (-0.042 to +0.026) | -0.007 | 24 | 1.029 | 55.4 | 63.4 |

The error over all molecules is the root of the mean squared error of every held-out molecule of every target, averaged over the fold seeds.

## The reading rule

With scaffolds held out: no handedness block gains.
With pairs held out: no handedness block gains.

The first part of the gate of MC3 is not met.

## The expectations written before the run

1. the control reproduces the stored q2 of every target (largest difference 0.0e+00): held
2. no block gains with whole scaffolds held out: held
3. the centres at the stereocentres lower q2 less than the centres at every centre: held
4. the shape block lowers q2: held
5. no block gains with whole pairs held out: held
6. the two-point kernel does not predict the potency of a new scaffold (median q2 below 0.1): held
7. the potency models with the centres at the stereocentres name the better enantiomer above chance: held

Run time 12 minutes.

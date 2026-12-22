# The size of the handedness block, chosen inside the training part (MC3)

7594 molecules of 3797 pairs of mirror images over 51 targets, each target fitted on its own. The target value is the potency (pAffinity) of each molecule. Kernel ridge regression on the two-point kernel with a handedness block beside it. The share of the squared norm carried by the block is one of 0, 0.1, 0.25, 0.5, chosen inside the training part of every fold together with the distance grid and the regularisation. Share 0 is the two-point kernel alone; share 0.5 is the fixed share of the earlier runs. Ten folds, repeated with 5 fold seeds.

## The potency, scaffolds held out

| Handedness block | Size of the block | Median q2 over the targets | Mean q2 over the targets | Mean change of q2 against the two-point kernel (98.33 % interval) | Targets where q2 is higher, of 51 | Error over all molecules, log units | Better enantiomer named, pairs that differ by at least one log unit, % |
|---|---|---|---|---|---|---|---|
| None (the reference) | none | +0.032 | +0.043 | | | 1.117 | 50.0 |
| Centres at the stereocentres | fixed at one half | +0.003 | +0.005 | -0.039 (-0.090 to +0.006) | 20 |  | 59.1 |
| Centres at the stereocentres | chosen in training | +0.025 | +0.040 | -0.003 (-0.026 to +0.022) | 16 | 1.118 | 57.3 |
| Shape | fixed at one half | +0.017 | +0.013 | -0.030 (-0.062 to +0.002) | 20 |  | 55.3 |
| Shape | chosen in training | +0.041 | +0.031 | -0.013 (-0.036 to +0.004) | 9 | 1.119 | 52.9 |
| Centres at the stereocentres and shape | fixed at one half | -0.003 | +0.017 | -0.027 (-0.071 to +0.012) | 23 |  | 60.1 |
| Centres at the stereocentres and shape | chosen in training | +0.037 | +0.029 | -0.014 (-0.053 to +0.010) | 15 | 1.117 | 57.3 |

## The potency, pairs held out

| Handedness block | Size of the block | Median q2 over the targets | Mean q2 over the targets | Mean change of q2 against the two-point kernel (98.33 % interval) | Targets where q2 is higher, of 51 | Error over all molecules, log units | Better enantiomer named, pairs that differ by at least one log unit, % |
|---|---|---|---|---|---|---|---|
| None (the reference) | none | +0.173 | +0.191 | | | 1.028 | 50.0 |
| Centres at the stereocentres | fixed at one half | +0.170 | +0.182 | -0.009 (-0.046 to +0.029) | 25 |  | 60.7 |
| Centres at the stereocentres | chosen in training | +0.195 | +0.194 | +0.003 (-0.015 to +0.022) | 22 | 1.022 | 59.3 |
| Shape | fixed at one half | +0.148 | +0.165 | -0.026 (-0.060 to +0.009) | 19 |  | 56.5 |
| Shape | chosen in training | +0.163 | +0.187 | -0.004 (-0.014 to +0.008) | 10 | 1.030 | 53.2 |
| Centres at the stereocentres and shape | fixed at one half | +0.164 | +0.184 | -0.007 (-0.041 to +0.025) | 24 |  | 63.4 |
| Centres at the stereocentres and shape | chosen in training | +0.170 | +0.192 | +0.001 (-0.011 to +0.014) | 17 | 1.023 | 59.8 |

The rows for the fixed share of one half are the earlier measurement (`run_enantiomer_potency.py`) on the same targets, folds and fold seeds, read from its result file and not fitted again; it reports no error over all molecules for them here.

## Which size the model chose

Share of all folds, over every target and fold seed. A fold that chose share 0 used no handedness block at all.

| Handedness block | Share 0 chosen, % of the folds | Share 0.1 chosen, % of the folds | Share 0.25 chosen, % of the folds | Share 0.5 chosen, % of the folds |
|---|---|---|---|---|
| Centres at the stereocentres | 48.0 | 20.1 | 10.8 | 21.1 |
| Shape | 57.5 | 11.7 | 7.5 | 23.3 |
| Centres at the stereocentres and shape | 52.2 | 16.4 | 9.5 | 22.0 |

The table above is for whole scaffolds held out.

## The reading rule

With scaffolds held out: no handedness block gains.
With pairs held out: no handedness block gains.

The first part of the gate of MC3 is not met.

The size of the block is no longer a limit of this result. The model was free to choose among 0, 0.1, 0.25, 0.5 inside the training part and gained nothing at any of them.

## The expectations written before the run

1. the control reproduces the stored q2 of the two-point kernel for every target (largest difference 0.0e+00): held
2. the share 0 is the most frequent choice for every block: held
3. no block gains with whole scaffolds held out: held
4. choosing the share is better than the fixed half for every block: held
5. every interval of the mean change holds zero: held
6. no block gains with whole pairs held out: held
7. the better enantiomer is named less often than with the fixed half: held

Run time 110 minutes.

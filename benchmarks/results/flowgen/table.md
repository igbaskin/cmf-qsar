# A flow-matching generator steered by a fitted CMF model (plan item ND13)

FlowMol3 (flow matching; GEOM-Drugs weights of its authors) makes molecules with bonds and their orders. A fitted CMF model steers it, in two ways: it moves the predicted end point in the last half of the steps (`steered`), or it moves the starting noise along the gradient, carried back through the steps (`latent`). `latent_random` is the control of `latent` with random directions. A model fitted on the other half of the series DHFR judges the molecules. A molecule is counted if its largest piece has at least 25 atoms, its synthetic-accessibility score is at most 6 and its fields can be built.

## Result (6 directions of 12 seeds)

Scores are predicted activities (the negative decimal logarithm of a concentration). Mean over the counted molecules.

| Arm | Molecules made | Molecules counted | Share counted | Judge score | Steering score | Synthetic accessibility | Atoms of the largest piece | Seconds per molecule | Seconds per counted molecule |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unsteered | 72 | 72 | 100 % | 6.30 | 6.31 | 2.42 | 42.5 | 21 | 21 |
| steered | 72 | 72 | 100 % | 6.57 | 6.79 | 2.41 | 42.5 | 34 | 34 |
| latent | 72 | 72 | 100 % | 7.21 | 8.13 | 2.29 | 43.0 | 307 | 307 |
| latent_random | 72 | 72 | 100 % | 7.08 | 8.05 | 2.29 | 42.4 | 89 | 89 |

For scale: the mean activity of the molecules of the judge's half is 6.15, and that of its best tenth is 8.33.

In the `latent` arm the molecule stayed the same after a move in 0 % of 288 moves; the molecule is not a smooth function of the starting noise.

## The gate

Each arm against `unsteered` on the same seeds.

### steered

| Part | Value | Rule | Result |
|---|---:|---|---|
| Gain over unsteered | +0.268 [-0.331, +0.881] | interval above zero | not met |
| Validity | 100 % counted, unsteered 100 % | at least 50 % and at most 10 points below unsteered | met |

The gate is not met for `steered`.

### latent

| Part | Value | Rule | Result |
|---|---:|---|---|
| Gain over unsteered | +0.907 [+0.347, +1.466] | interval above zero | met |
| Validity | 100 % counted, unsteered 100 % | at least 50 % and at most 10 points below unsteered | met |
| Gain over the random-direction control | +0.122 [-0.420, +0.646] | interval above zero | not met |

The gate is not met for `latent`.

The result of the last sample of `latent`, with no choice by the steering score:

+0.148 [-0.494, +0.805] against unsteered (72 counted molecules).

## The generator of ND9 for comparison

EDM, same series and seeds: gain +0.073 [-0.757, +0.835], 71 % of the steered and 58 % of the unsteered molecules counted, 113 and 175 seconds per molecule.


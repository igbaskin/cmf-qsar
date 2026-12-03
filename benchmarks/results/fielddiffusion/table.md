# A diffusion model steered by a fitted CMF model (plan item ND9)

A pretrained 3D diffusion model (EDM, GEOM-Drugs weights of its authors) makes molecules. In the last half of its steps the noise it predicts is changed by the gradient of the activity that a fitted CMF model predicts (`cmfqsar/fielddiffusion.py`). The steering model is fitted on one half of the series DHFR. A model fitted on the other half judges the molecules. Every molecule has 41 atoms with hydrogens. A steered molecule and an unsteered molecule of a pair start from the same noise. The generator makes single bonds only; a molecule is the largest piece of the generated structure, and it is counted if it has at least 25 atoms, RDKit sanitises it and its synthetic-accessibility score is at most 6.

## Result (6 directions of 12 pairs)

Scores are predicted activities (the negative decimal logarithm of a concentration). Mean over the counted molecules.

| Arm | Molecules made | Molecules counted | Share counted | Judge score | Steering score | Synthetic accessibility | Atoms of the largest piece | Pieces | Steps guided | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| unsteered | 72 | 42 | 58 % | 6.99 | 6.59 | 5.09 | 31.6 | 1.9 | 0 of 0 | 113 |
| steered | 72 | 51 | 71 % | 7.06 | 7.19 | 4.76 | 33.6 | 1.7 | 335 of 500 | 175 |

For scale: the mean activity of the molecules of the judge's half is 6.15, and that of its best tenth is 8.33.

| Comparison | Difference of the mean score | 95 % interval |
|---|---:|---:|
| steered against unsteered, judge | +0.073 | [-0.757, +0.835] |
| steered against unsteered, steering model | +0.605 | [-0.101, +1.302] |
| paired, judge (33 pairs with both counted) | +0.137 | [-0.310, +0.555] |

## The gate

| Part | Value | Rule | Result |
|---|---:|---|---|
| Gain | +0.073 [-0.757, +0.835] | interval above zero | not met |
| Validity | 71 % counted, unsteered 58 % | at least 50 % and at most 10 points below unsteered | met |

The gate is not met.


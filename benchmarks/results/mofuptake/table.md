# Methane uptake of metal-organic frameworks (plan item NT10)

2500 frameworks of `examples/mof_uptake` (a random subset; 2073 families). Label: simulated methane uptake, unit not given in the data record; mean 4.22, spread 2.70, range 0.06 to 14.95. Five folds repeated three times; every fold holds out whole families of frameworks. The width and the ridge are chosen by the evidence on the training block.

| Description | q², mean of 3 repeats | Root mean squared error | Settings chosen (folds) |
|---|---:|---:|---|
| element fractions | +0.334 | 2.199 | width 0.5, ridge 1 (15) |
| framework atom types | +0.346 | 2.179 | width 0.5, ridge 1 (15) |
| geometry | +0.937 | 0.678 | width 1, ridge 0.01 (14), width 2, ridge 0.001 (1) |
| geometry with element fractions | +0.942 | 0.647 | width 1, width 4, ridge 0.01 (15) |
| geometry with fields, methane and elements | +0.942 | 0.651 | widths 2/1 A, ridge 0.01 (15) |
| geometry with methane in the pores | +0.938 | 0.669 | width 1, width 4, ridge 0.01 (15) |
| geometry with periodic fields | +0.948 | 0.617 | width 1, width 1 A, ridge 0.01 (15) |
| methane in the pores | +0.433 | 2.029 | width 0.5, ridge 1 (15) |
| periodic fields | +0.752 | 1.342 | width 0.25 A, ridge 0.1 (15) |

## The gate

| Question | Difference in q² (95 % interval) | Answer |
|---|---|---|
| Periodic fields added to the geometry | +0.010 [+0.007, +0.012] | **helps** |
| Methane in the pores added to the geometry | +0.001 [-0.001, +0.002] | **does not help** |

Rule: helps where the interval lies wholly above zero; does not help where it lies wholly inside +/-0.02; not decided otherwise. Gate (at least one of the two helps): **met**.

## Other comparisons (not part of the gate)

| Comparison | Difference in q² (95 % interval) |
|---|---|
| periodic fields minus geometry | -0.185 [-0.206, -0.166] |
| periodic fields minus element fractions | +0.417 [+0.383, +0.451] |
| geometry with element fractions minus geometry | +0.005 [+0.002, +0.007] |
| geometry with fields, methane and elements minus geometry with element fractions | -0.001 [-0.005, +0.003] |

## Random folds instead of family folds

| Description | q² with families held out | q² with random folds |
|---|---:|---:|
| geometry | +0.937 | +0.938 |
| geometry with periodic fields | +0.948 | +0.949 |
| periodic fields | +0.752 | +0.758 |

geometry with periodic fields minus geometry with random folds: +0.010 [+0.008, +0.013].

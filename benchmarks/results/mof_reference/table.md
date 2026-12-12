# Methane uptake of metal-organic frameworks: cheap references and window widths (tutorial 34)

2500 frameworks of the subset of `run_mofuptake.py` (2073 families). Five folds repeated three times; every fold holds out whole families. A kernel model chooses its width and its ridge by the evidence on the training block. The field windows are 0.125, 0.25, 0.5, 1, 2, 4 A.

| Model | q², mean of 3 repeats | Root mean squared error | Settings chosen (folds) |
|---|---:|---:|---|
| mean of the training block | -0.002 | 2.697 | no setting (15) |
| mass density, linear regression | +0.611 | 1.681 | no setting (15) |
| periodic fields, three windows | +0.752 | 1.342 | window 0.25 A, ridge 0.1 (15) |
| periodic fields, six windows | +0.754 | 1.336 | window 0.125 A, ridge 0.1 (8), window 0.25 A, ridge 0.1 (7) |
| six geometry numbers, linear regression | +0.792 | 1.228 | no setting (15) |
| mass density alone | +0.838 | 1.085 | width 2, ridge 0.01 (15) |
| geometry | +0.937 | 0.678 | width 1, ridge 0.01 (14), width 2, ridge 0.001 (1) |
| geometry with element fractions | +0.942 | 0.647 | width 1, width 4, ridge 0.01 (15) |
| geometry with periodic fields, six windows | +0.948 | 0.617 | width 1, window 1 A, ridge 0.01 (15) |
| geometry with periodic fields, three windows | +0.948 | 0.617 | width 1, window 1 A, ridge 0.01 (15) |

## Differences

| Model | Against | Difference in q² (95 % interval) |
|---|---|---|
| geometry | six geometry numbers, linear regression | +0.147 [+0.131, +0.163] |
| six geometry numbers, linear regression | mass density, linear regression | +0.182 [+0.156, +0.209] |
| geometry with periodic fields, six windows | geometry | +0.010 [+0.007, +0.012] |
| geometry with periodic fields, six windows | geometry with periodic fields, three windows | +0.000 [+0.000, +0.000] |
| periodic fields, six windows | periodic fields, three windows | +0.006 [+0.003, +0.010] |
| geometry with periodic fields, six windows | geometry with element fractions | +0.005 [+0.002, +0.008] |

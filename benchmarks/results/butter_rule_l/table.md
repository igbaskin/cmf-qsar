# Rule L on new splits, with 16 standards and without the optimism (SP5, third follow-up)

New splits: 40 splits (seed 20261219) of 66 butters to fit and 33 to test; 50 of 60 cells have a fitted width of 8 nm or more. Ratio = mean error at the fraction that the standards choose over the mean error with no broadening; below 1 is better.

## Ratio to no broadening, new splits

| Standards | Ratio, cells with a large width | Cells with an interval below 0 | Reading | Ratio, all 60 cells |
|---|---|---|---|---|
| 8 standards, model has seen them | 0.857 | 52 % | helps | 0.857 |
| 8 standards, held out of the model | 1.069 | 26 % | hurts | 1.046 |
| 16 standards, model has seen them | 0.840 | 70 % | helps | 0.842 |
| 16 standards, held out of the model | 1.032 | 28 % | does nothing | 1.016 |

## The splits of the first run (control)

| Standards | Ratio, cells with a large width | Cells with an interval below 0 |
|---|---|---|
| 8 standards, model has seen them | 0.868 | 44 % |
| 8 standards, held out of the model | 1.096 | 28 % |
| 16 standards, model has seen them | 0.853 | 48 % |
| 16 standards, held out of the model | 1.037 | 24 % |

## Control

With the splits of the first run, the error with no broadening is within 1 % of the variant "ours" of the first test in 60 of 60 cells (55 are needed), and the ratio for 8 standards that the model has seen is 0.868 (first run 0.868): held.

Run time 284 s.

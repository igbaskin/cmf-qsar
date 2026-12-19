# Rule L with more transfer standards (SP5, fourth follow-up)

New splits: 40 splits (seed 20261220) of 66 butters to fit and 33 to test; 50 of 60 cells have a fitted width of 8 nm or more. Ratio = mean error at the fraction that the standards choose over the mean error with no broadening; below 1 is better. "Seen" means the model of the source instrument was fitted on all 66 fit butters, so it has seen the standards; "held out" means it was fitted without them.

## Ratio to no broadening, new splits

| Standards | Model | Ratio, cells with a large width | Cells with an interval below 0 | Reading | Ratio, all 60 cells |
|---|---|---|---|---|---|
| 8 | seen | 0.855 | 60 % | helps | 0.858 |
| 8 | held out | 1.080 | 30 % | hurts | 1.055 |
| 16 | seen | 0.842 | 72 % | helps | 0.846 |
| 16 | held out | 1.014 | 28 % | does nothing | 1.002 |
| 24 | seen | 0.836 | 78 % | helps | 0.841 |
| 24 | held out | 1.027 | 28 % | does nothing | 1.012 |
| 32 | seen | 0.833 | 76 % | helps | 0.838 |
| 32 | held out | 1.083 | 22 % | hurts | 1.059 |
| 48 | seen | 0.831 | 76 % | helps | 0.836 |
| 48 | held out | 1.490 | 20 % | hurts | 1.399 |

## The splits of the first run (control)

| Standards | Model | Ratio, cells with a large width | Cells with an interval below 0 |
|---|---|---|---|
| 8 | seen | 0.868 | 44 % |
| 8 | held out | 1.229 | 26 % |
| 16 | seen | 0.853 | 48 % |
| 16 | held out | 1.127 | 22 % |
| 24 | seen | 0.851 | 50 % |
| 24 | held out | 1.026 | 24 % |
| 32 | seen | 0.850 | 54 % |
| 32 | held out | 1.293 | 22 % |
| 48 | seen | 0.850 | 58 % |
| 48 | held out | 1.691 | 4 % |

## Control

With the splits of the first run, the error with no broadening is within 1 % of the variant "ours" of the first test in 60 of 60 cells (55 are needed), and the ratio for 8 standards that the model has seen is 0.868 (first run 0.868): held.

Run time 1825 s.

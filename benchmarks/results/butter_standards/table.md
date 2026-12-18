# Choosing the fraction of the fitted width with 8 transfer standards (SP5, second follow-up)

20 splits of 66 butters to fit and 33 to test, 12 crossings of four instruments, 5 properties, 60 cells. 50 cells have a fitted width of 8 nm or more. Ratio = mean error of the choice over the mean error with no broadening (fraction 0); below 1 is better.

## Ratio to no broadening

| Choice of the fraction | Ratio, cells with a large width | Cells with an interval below 0 | Reading | Ratio, all 60 cells |
|---|---|---|---|---|
| S: cosine of the slopes of the 8 standards (no property) | 2.275 | 22 % | hurts | 2.048 |
| L: error on the 8 standards (with their property values) | 0.868 | 44 % | does nothing | 0.867 |
| Limit: best fraction per split from the test errors (not a method) | 0.826 | 90 % | helps | 0.827 |
| Fixed fraction 0.25 | 0.987 | | | |
| Fixed fraction 0.5 | 1.235 | | | |
| Fixed fraction 0.75 | 2.154 | | | |
| Fixed fraction 1 | 3.942 | | | |

## Share of the choices that fall on each fraction (cells with a large width)

| Choice | 0 | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|---|
| S | 5 % | 12 % | 52 % | 18 % | 13 % |
| L | 40 % | 19 % | 20 % | 8 % | 12 % |
| Limit | 44 % | 20 % | 19 % | 8 % | 8 % |

## Against PLS with piecewise direct standardisation on the same 8 standards

Mean over the 60 cells of the mean error of the choice over that of PDS (below 1 is better), and the number of cells where the mean error is lower. These are plain means with no interval.

| Method | Mean ratio to PDS | Cells with a lower mean error |
|---|---|---|
| Ours, fraction 0 (first test) | 0.944 | 37 of 60 |
| Ours, fraction chosen by rule S | 1.435 | 32 of 60 |
| Ours, fraction chosen by rule L | 0.793 | 47 of 60 |

## Control

The error with no broadening is within 1 % of the variant "ours" of the first test in 60 of 60 cells (55 are needed): held.

Run time 75 s.

# A model of the measured conductivity on CALiSol-23 (BT9, the route without simulation)

10500 points, 178 solvent compositions, 13 salts. The error is the mean absolute error of ln(conductivity), first over the held-out points of a group and then over the groups; 0.2 is a factor 1.22. A model that always gives the median has 0.84 over the points. All models are gradient-boosted trees with the same settings; they differ in what they know of the solvents.

## Error of each model

| What the model knows of the solvents | Error, a new composition of known solvents | Error, a new solvent |
|---|---|---|
| nothing (temperature, concentration and salt only) | 0.590 | 0.740 |
| the shares of the 38 solvents | 0.372 | 0.552 |
| 16 counts of the molecules, averaged with the shares | 0.312 | 0.473 |
| 8 numbers from the molecular fields, averaged with the shares | 0.326 | 0.479 |
| the fields and the counts | 0.326 | 0.512 |

Usable for the route is 0.2 or less. With the single points split at random, the model with the shares has 0.219.

## Differences between two models

| Held out | First model | Second model | Error of the first minus the second | 95 % interval | First is better by the rule |
|---|---|---|---|---|---|
| a new composition of known solvents | counts | composition | -0.060 | -0.107 to -0.015 | yes |
| a new composition of known solvents | fields | composition | -0.047 | -0.088 to -0.007 | yes |
| a new composition of known solvents | fields + counts | composition | -0.046 | -0.090 to -0.006 | yes |
| a new solvent | counts | conditions | -0.267 | -0.373 to -0.157 | yes |
| a new solvent | fields | conditions | -0.261 | -0.388 to -0.125 | yes |
| a new solvent | fields | counts | +0.006 | -0.088 to +0.094 | no |
| a new solvent | fields + counts | counts | +0.039 | -0.034 to +0.116 | no |
| a new solvent | composition | conditions | -0.188 | -0.291 to -0.086 | yes |

## Each held-out solvent

| Solvent | Points | Compositions | Papers | conditions | composition | counts | fields | fields + counts |
|---|---|---|---|---|---|---|---|---|
| EC | 3259 | 83 | 18 | 0.466 | 0.430 | 0.317 | 0.367 | 0.384 |
| DMC | 397 | 16 | 7 | 0.793 | 0.633 | 0.367 | 0.453 | 0.358 |
| EMC | 1260 | 17 | 8 | 0.344 | 0.475 | 0.400 | 0.653 | 0.782 |
| DEC | 4709 | 9 | 8 | 0.370 | 0.350 | 0.273 | 0.258 | 0.269 |
| DME | 402 | 18 | 5 | 1.043 | 0.779 | 0.821 | 0.678 | 0.582 |
| TFP | 540 | 5 | 1 | 0.341 | 0.390 | 0.236 | 0.344 | 0.334 |
| EA | 567 | 7 | 1 | 0.735 | 0.724 | 0.476 | 0.442 | 0.668 |
| MA | 120 | 6 | 1 | 0.694 | 0.466 | 0.747 | 0.426 | 0.649 |
| 2-MeTHF | 189 | 24 | 1 | 0.928 | 0.618 | 0.518 | 0.396 | 0.454 |
| Methylene chloride | 110 | 22 | 1 | 0.834 | 0.687 | 0.383 | 0.631 | 0.391 |
| THF | 60 | 11 | 1 | 1.233 | 0.636 | 0.852 | 0.528 | 0.758 |
| Sulfolane | 315 | 40 | 1 | 1.016 | 0.796 | 0.337 | 0.468 | 0.465 |
| 2-Glyme | 143 | 14 | 2 | 0.635 | 0.270 | 0.439 | 0.540 | 0.564 |
| 3-Glyme | 203 | 25 | 1 | 0.918 | 0.469 | 0.452 | 0.522 | 0.512 |

Run time 146 s.

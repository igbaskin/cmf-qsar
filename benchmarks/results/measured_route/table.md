# The salt diffusion coefficient from measured data only (BT9, a route without simulation)

Two electrolytes with a measured diffusion coefficient: A = LiPF6 in EC:EMC 3:7 (Landesfeind and Gasteiger 2019); B = LiPF6 in PC:EC:DMC 10:27:63 (Valoen and Reimers 2005). Each is predicted from its own measured conductivity and the ratio q = D F^2 c / (R T conductivity) of the other one. The numbers are the predicted coefficient divided by the measured one; 1 is exact.

## Predicted over measured at 298.15 K (tolerated between 0.67 and 1.6)

| Direction | How the ratio q is set | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L | Tolerated |
|---|---|---|---|---|---|---|
| A from B | no calibration (ideal solution, t = 0.3) | 0.43 | 0.35 | 0.29 | 0.21 | no |
| A from B | one number from the other electrolyte | 1.03 | 0.85 | 0.69 | 0.52 | no |
| A from B | ratio of the other electrolyte at the same concentration, 298 K | 0.90 | 0.85 | 0.83 | 0.79 | yes |
| A from B | ratio of the other electrolyte at the same concentration and temperature | 0.90 | 0.85 | 0.83 | 0.79 | yes |
| B from A | no calibration (ideal solution, t = 0.3) | 0.48 | 0.41 | 0.34 | 0.27 | no |
| B from A | one number from the other electrolyte | 1.35 | 1.17 | 0.98 | 0.77 | yes |
| B from A | ratio of the other electrolyte at the same concentration, 298 K | 1.11 | 1.17 | 1.21 | 1.26 | yes |
| B from A | ratio of the other electrolyte at the same concentration and temperature | 1.11 | 1.17 | 1.21 | 1.26 | yes |

## Predicted over measured at 263.15 K (tolerated between 0.93 and 1.1)

| Direction | How the ratio q is set | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L | Tolerated |
|---|---|---|---|---|---|---|
| A from B | no calibration (ideal solution, t = 0.3) | 0.42 | 0.36 | 0.27 | 0.17 | no |
| A from B | one number from the other electrolyte | 1.01 | 0.86 | 0.64 | 0.41 | no |
| A from B | ratio of the other electrolyte at the same concentration, 298 K | 0.88 | 0.86 | 0.78 | 0.63 | no |
| A from B | ratio of the other electrolyte at the same concentration and temperature | 0.24 | 0.21 | 0.17 | 0.12 | no |
| B from A | no calibration (ideal solution, t = 0.3) | 1.76 | 1.71 | 1.59 | 1.37 | no |
| B from A | one number from the other electrolyte | 4.98 | 4.86 | 4.51 | 3.88 | no |
| B from A | ratio of the other electrolyte at the same concentration, 298 K | 4.11 | 4.86 | 5.59 | 6.39 | no |
| B from A | ratio of the other electrolyte at the same concentration and temperature | 4.21 | 4.83 | 5.96 | 8.11 | no |

## All temperatures, the ratio of the other electrolyte at the same concentration and temperature

| Direction | Temperature, K | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L |
|---|---|---|---|---|---|
| A from B | 263.15 | 0.24 | 0.21 | 0.17 | 0.12 |
| A from B | 283.15 | 0.71 | 0.69 | 0.67 | 0.63 |
| A from B | 298.15 | 0.90 | 0.85 | 0.83 | 0.79 |
| A from B | 313.15 | 0.94 | 0.86 | 0.82 | 0.78 |
| B from A | 263.15 | 4.21 | 4.83 | 5.96 | 8.11 |
| B from A | 283.15 | 1.40 | 1.45 | 1.50 | 1.59 |
| B from A | 298.15 | 1.11 | 1.17 | 1.21 | 1.26 |
| B from A | 313.15 | 1.06 | 1.16 | 1.22 | 1.28 |

For comparison, the second measurement of A (Nyman and others 2008) divided by the first, at 298.15 K: 0.78, 0.61, 0.42, 0.28 at 0.5, 1, 1.5, 2 mol/L.

## Conductivity of A from other papers (CALiSol-23)

11 points from 2 papers other than the diffusion study, between 0.5 and 2 mol/L and 263.15 and 313.15 K. Divided by the conductivity function of the diffusion study at the same points: median 0.987, median absolute difference 4.1 %.

## The reference cell with the predicted coefficient of A

Change of the discharge capacity against the measured coefficient (Chen 2020 cell, DFN model; within 5 % passes).

| Temperature, K | Rate, C | no calibration (ideal solution, t = 0.3) | one number from the other electrolyte | ratio of the other electrolyte at the same concentration, 298 K | ratio of the other electrolyte at the same concentration and temperature |
|---|---|---|---|---|---|
| 298.15 | 1 | -1.7 % | -0.1 % | -0.1 % | -0.1 % |
| 298.15 | 1.5 | -28.7 % | -0.3 % | -0.2 % | -0.2 % |
| 298.15 | 2 | -51.0 % | -1.6 % | -0.7 % | -0.7 % |
| 298.15 | 2.5 | -65.8 % | -3.8 % | -1.9 % | -1.9 % |
| 263.15 | 1 | -81.2 % | no capacity (event: Maximum voltage [V]) | -19.1 % | -96.0 % |

Run time 12 s.

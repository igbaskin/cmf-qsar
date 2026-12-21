# The electrolyte properties from the mean spherical approximation (BT14)

A = LiPF6 in EC:EMC 3:7 (Landesfeind and Gasteiger 2019); B = LiPF6 in PC:EC:DMC 10:27:63 (Valoen and Reimers 2005). The theory (`cmfqsar/msa.py`) computes the conductivity, the salt diffusion coefficient, the cation transference number and the thermodynamic factor from seven quantities of the ions and the solvent. Unless a heading says otherwise, a number is the computed value divided by the measured one; 1 is exact.

## Predicted diffusion coefficient over the measured one at 298.15 K (tolerated between 0.67 and 1.6)

| Electrolyte | How the seven quantities are set | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L | Tolerated |
|---|---|---|---|---|---|---|
| A | fitted to the electrolyte itself (a fit, not a prediction) | 0.90 | 0.99 | 1.09 | 1.20 | yes |
| A | ions of the other electrolyte, two quantities fitted to the conductivity | 0.90 | 0.87 | 0.83 | 0.78 | yes |
| A | ions of the other electrolyte, three quantities fitted to the conductivity | 0.37 | 0.41 | 0.44 | 0.45 | no |
| A | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 0.90 | 0.85 | 0.83 | 0.79 | yes |
| B | fitted to the electrolyte itself (a fit, not a prediction) | 0.99 | 0.99 | 1.01 | 1.00 | yes |
| B | ions of the other electrolyte, two quantities fitted to the conductivity | 0.88 | 1.13 | 1.44 | 1.85 | no |
| B | ions of the other electrolyte, three quantities fitted to the conductivity | 0.88 | 1.13 | 1.44 | 1.85 | no |
| B | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 1.11 | 1.17 | 1.21 | 1.26 | yes |

## Predicted diffusion coefficient over the measured one at 263.15 K (tolerated between 0.93 and 1.1)

| Electrolyte | How the seven quantities are set | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L | Tolerated |
|---|---|---|---|---|---|---|
| A | fitted to the electrolyte itself (a fit, not a prediction) | 0.98 | 1.04 | 1.03 | 0.95 | yes |
| A | ions of the other electrolyte, two quantities fitted to the conductivity | 0.22 | 0.19 | 0.17 | 0.15 | no |
| A | ions of the other electrolyte, three quantities fitted to the conductivity | 1.00 | 0.59 | 0.40 | 0.28 | no |
| A | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 0.88 | 0.86 | 0.78 | 0.63 | no |
| B | fitted to the electrolyte itself (a fit, not a prediction) | 0.95 | 0.92 | 1.00 | 1.18 | no |
| B | ions of the other electrolyte, two quantities fitted to the conductivity | 4.03 | 4.98 | 6.17 | 7.72 | no |
| B | ions of the other electrolyte, three quantities fitted to the conductivity | -0.49 | -3.53 | -9.64 | -22.82 | no |
| B | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 4.11 | 4.86 | 5.59 | 6.39 | no |

## Predicted diffusion coefficient over the measured one at all temperatures (two quantities fitted to the conductivity)

| Electrolyte | Temperature, K | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L |
|---|---|---|---|---|---|
| A | 263.15 | 0.22 | 0.19 | 0.17 | 0.15 |
| A | 283.15 | 0.71 | 0.69 | 0.67 | 0.63 |
| A | 298.15 | 0.90 | 0.87 | 0.83 | 0.78 |
| A | 313.15 | 0.95 | 0.88 | 0.83 | 0.76 |
| B | 263.15 | 4.03 | 4.98 | 6.17 | 7.72 |
| B | 283.15 | 1.14 | 1.37 | 1.67 | 2.05 |
| B | 298.15 | 0.88 | 1.13 | 1.44 | 1.85 |
| B | 313.15 | 0.81 | 1.08 | 1.43 | 1.88 |

## The other two properties of A, predicted from the ions of B (two quantities fitted to the conductivity)

| Property | Temperature, K | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L |
|---|---|---|---|---|---|
| Transference number, predicted minus measured | 263.15 | +0.59 | +0.76 | +0.86 | +0.88 |
| Transference number, predicted minus measured | 283.15 | +0.25 | +0.37 | +0.45 | +0.47 |
| Transference number, predicted minus measured | 298.15 | +0.08 | +0.16 | +0.23 | +0.27 |
| Transference number, predicted minus measured | 313.15 | -0.04 | +0.02 | +0.10 | +0.17 |
| Thermodynamic factor, predicted over measured | 263.15 | 0.33 | 0.27 | 0.24 | 0.20 |
| Thermodynamic factor, predicted over measured | 283.15 | 0.50 | 0.43 | 0.43 | 0.41 |
| Thermodynamic factor, predicted over measured | 298.15 | 0.45 | 0.38 | 0.38 | 0.38 |
| Thermodynamic factor, predicted over measured | 313.15 | 0.38 | 0.33 | 0.33 | 0.34 |

## How well the theory describes an electrolyte when all seven quantities are fitted to it

Largest deviation over the eight fitted concentrations (0.25 to 2 mol/L): as a factor for the conductivity, the diffusion coefficient and the thermodynamic factor, as a difference for the transference number. B has no measured thermodynamic factor here.

| Electrolyte | Temperature, K | Conductivity | Diffusion coefficient | Transference number | Thermodynamic factor |
|---|---|---|---|---|---|
| A | 263.15 | 1.19 | 1.06 | 0.05 | 1.07 |
| A | 283.15 | 1.23 | 1.13 | 0.05 | 1.36 |
| A | 298.15 | 1.21 | 1.20 | 0.10 | 1.19 |
| A | 313.15 | 1.19 | 1.20 | 0.11 | 1.27 |
| B | 263.15 | 1.16 | 1.18 | 0.00 | not measured |
| B | 283.15 | 1.03 | 1.04 | 0.00 | not measured |
| B | 298.15 | 1.02 | 1.02 | 0.00 | not measured |
| B | 313.15 | 1.01 | 1.02 | 0.00 | not measured |

## The fitted quantities

| Electrolyte | Temperature, K | Cation diffusion coefficient at infinite dilution, 1e-10 m2/s | Anion diffusion coefficient at infinite dilution, 1e-10 m2/s | Ion diameter, nm | Pairing constant, L/mol | Viscosity coefficient, L/mol | Bjerrum length, nm | Solvent viscosity, mPa s | Quantities at a limit of their allowed range |
|---|---|---|---|---|---|---|---|---|---|
| A | 263.15 | 2.77 | 24.95 | 0.48 | 762 | 1.11 | 2.90 | 0.37 | share of the cation in them (lowest allowed) |
| A | 283.15 | 3.21 | 8.11 | 0.50 | 0.001 | 1.04 | 1.06 | 1.01 | pairing constant (lowest allowed) |
| A | 298.15 | 3.87 | 8.54 | 0.52 | 0.001 | 1.14 | 1.00 | 1.42 | pairing constant (lowest allowed); Bjerrum length (lowest allowed) |
| A | 313.15 | 5.00 | 8.66 | 0.54 | 0.001 | 1.15 | 1.00 | 2.27 | pairing constant (lowest allowed); Bjerrum length (lowest allowed) |
| B | 263.15 | 3.12 | 4.95 | 0.30 | 32.9 | 1.52 | 2.84 | 20.00 | ion diameter (lowest allowed); solvent viscosity (highest allowed) |
| B | 283.15 | 6.02 | 9.70 | 0.42 | 576 | 1.34 | 3.42 | 20.00 | solvent viscosity (highest allowed) |
| B | 298.15 | 8.60 | 13.89 | 0.42 | 569 | 1.20 | 3.25 | 20.00 | solvent viscosity (highest allowed) |
| B | 313.15 | 11.30 | 18.30 | 0.41 | 530 | 1.10 | 3.10 | 20.00 | solvent viscosity (highest allowed) |

Allowed ranges: sum of the two ion diffusion coefficients 0.1 to 100 (1e-10 m2/s), share of the cation 0.1 to 0.6, ion diameter 0.3 to 1.2 nm, pairing constant 0.001 to 1000 L/mol, viscosity coefficient 0 to 3 L/mol, Bjerrum length 1 to 6 nm, solvent viscosity 0.2 to 20 mPa s.

## Are the seven quantities fixed by the data?

Of 8 starts of each fit, those whose misfit is within 10 % of the best. For three quantities, the largest value among them divided by the smallest; 1 means that every such start found the same value.

| Electrolyte | Temperature, K | Starts that fit equally well | Ion diameter | Pairing constant | Bjerrum length |
|---|---|---|---|---|---|
| A | 263.15 | 8 | 1.00 | 1 | 1.00 |
| A | 283.15 | 8 | 1.00 | 1 | 1.00 |
| A | 298.15 | 8 | 1.00 | 1 | 1.00 |
| A | 313.15 | 8 | 1.00 | 1 | 1.00 |
| B | 263.15 | 8 | 1.00 | 1 | 1.00 |
| B | 283.15 | 6 | 1.00 | 1 | 1.00 |
| B | 298.15 | 8 | 1.00 | 1 | 1.00 |
| B | 313.15 | 8 | 1.00 | 1 | 1.00 |

## The reference cell with the diffusion coefficient of A from the theory

Change of the discharge capacity against the measured coefficient (Chen 2020 cell, DFN model; within 5 % passes).

| Temperature, K | Rate, C | fitted to the electrolyte itself (a fit, not a prediction) | ions of the other electrolyte, two quantities fitted to the conductivity |
|---|---|---|---|
| 298.15 | 1 | +0.0 % | -0.1 % |
| 298.15 | 1.5 | +0.0 % | -0.2 % |
| 298.15 | 2 | +0.1 % | -0.8 % |
| 298.15 | 2.5 | +0.2 % | -3.2 % |
| 263.15 | 1 | -6.8 % | -95.0 % |

## The expectations written before the run

1. the fit describes the conductivity and the diffusion coefficient at 298.15 K within 10 %: did not hold
2. the fit does not describe all four properties of A at 263.15 K: did not hold
3. two fitted quantities: tolerated at room temperature in both directions: did not hold
4. not closer than the route with a measured ratio (largest deviation 1.85 as a factor, against 1.26): held
5. no transfer is tolerated cold in both directions: held
6. three fitted quantities give the same verdicts as two: did not hold
7. the quantities are not fixed by the data (0 of 8 fits): did not hold
8. the cell is within 5 % at 298.15 K and not at 263.15 K: held

Run time 10 s.

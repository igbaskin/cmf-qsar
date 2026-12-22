# The mean spherical approximation with the solvent quantities set from measurements (BT14)

A = LiPF6 in EC:EMC 3:7 (Landesfeind and Gasteiger 2019); B = LiPF6 in PC:EC:DMC 10:27:63 (Valoen and Reimers 2005). The Bjerrum length and the viscosity of the solvent are not fitted. For A they come from a measured permittivity (18.7, at 21 C, used at every temperature) and measured viscosities of the solvent without salt. For B no measured value was found: the viscosity is that of the nearest measured blend (EC:DMC 30:70) and the permittivity is an estimate (25; repeated with 20 and 33). Unless a heading says otherwise, a number is the computed value divided by the measured one; 1 is exact.

## The solvent values used

| Electrolyte | Temperature, K | Solvent viscosity, mPa s | Bjerrum length, nm |
|---|---|---|---|
| A | 263.15 | 1.78 | 3.40 |
| A | 283.15 | 1.29 | 3.16 |
| A | 298.15 | 1.04 | 3.00 |
| A | 313.15 | 0.86 | 2.85 |
| B | 263.15 | 1.54 | 2.54 |
| B | 283.15 | 1.11 | 2.36 |
| B | 298.15 | 0.89 | 2.24 |
| B | 313.15 | 0.73 | 2.13 |

The viscosity at 263.15 K is an extrapolation: the coldest measured point is 283.15 K.

## Predicted diffusion coefficient over the measured one at 298.15 K (tolerated between 0.67 and 1.6)

| Electrolyte | How the quantities are set | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L | Tolerated |
|---|---|---|---|---|---|---|
| A | five ion quantities fitted to the electrolyte itself (a fit, not a prediction) | 0.93 | 1.08 | 1.19 | 1.26 | yes |
| A | ions of the other electrolyte, one quantity fitted to the conductivity | 0.43 | 0.42 | 0.44 | 0.45 | no |
| A | ions of the other electrolyte, two quantities fitted to the conductivity | 0.51 | 0.48 | 0.50 | 0.51 | no |
| A | for comparison: all seven quantities fitted, ions of the other electrolyte, two fitted to the conductivity (run_msa_transport.py) | 0.90 | 0.87 | 0.83 | 0.78 | yes |
| A | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 0.90 | 0.85 | 0.83 | 0.79 | yes |
| B | five ion quantities fitted to the electrolyte itself (a fit, not a prediction) | 1.00 | 0.98 | 1.00 | 1.03 | yes |
| B | ions of the other electrolyte, one quantity fitted to the conductivity | 1.17 | 1.40 | 1.64 | 1.89 | no |
| B | ions of the other electrolyte, two quantities fitted to the conductivity | 1.66 | 2.56 | 3.79 | 5.49 | no |
| B | for comparison: all seven quantities fitted, ions of the other electrolyte, two fitted to the conductivity (run_msa_transport.py) | 0.88 | 1.13 | 1.44 | 1.85 | no |
| B | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 1.11 | 1.17 | 1.21 | 1.26 | yes |

## Predicted diffusion coefficient over the measured one at 263.15 K (tolerated between 0.93 and 1.1)

| Electrolyte | How the quantities are set | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L | Tolerated |
|---|---|---|---|---|---|---|
| A | five ion quantities fitted to the electrolyte itself (a fit, not a prediction) | 0.59 | 0.85 | 1.06 | 1.01 | no |
| A | ions of the other electrolyte, one quantity fitted to the conductivity | 0.20 | 0.19 | 0.20 | 0.19 | no |
| A | ions of the other electrolyte, two quantities fitted to the conductivity | 0.30 | 0.23 | 0.23 | 0.23 | no |
| A | for comparison: all seven quantities fitted, ions of the other electrolyte, two fitted to the conductivity (run_msa_transport.py) | 0.22 | 0.19 | 0.17 | 0.15 | no |
| A | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 0.88 | 0.86 | 0.78 | 0.63 | no |
| B | five ion quantities fitted to the electrolyte itself (a fit, not a prediction) | 1.84 | 1.50 | 1.37 | 1.35 | no |
| B | ions of the other electrolyte, one quantity fitted to the conductivity | 3.94 | 9.71 | 24.52 | 65.47 | no |
| B | ions of the other electrolyte, two quantities fitted to the conductivity | 1.64 | 1.96 | 1.60 | -1.61 | no |
| B | for comparison: all seven quantities fitted, ions of the other electrolyte, two fitted to the conductivity (run_msa_transport.py) | 4.03 | 4.98 | 6.17 | 7.72 | no |
| B | for comparison: measured conductivity and the ratio of the other electrolyte at the same concentration and 298.15 K (run_measured_route.py) | 4.11 | 4.86 | 5.59 | 6.39 | no |

## The prediction with one fitted quantity, for the three permittivities of B

| Electrolyte | Temperature, K | Permittivity of B | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L | Tolerated |
|---|---|---|---|---|---|---|---|
| A | 298.15 | 25 | 0.43 | 0.42 | 0.44 | 0.45 | no |
| A | 298.15 | 20 | 0.74 | 0.69 | 0.67 | 0.64 | no |
| A | 298.15 | 33 | 0.36 | 0.41 | 0.50 | 0.59 | no |
| A | 263.15 | 25 | 0.20 | 0.19 | 0.20 | 0.19 | no |
| A | 263.15 | 20 | 0.20 | 0.19 | 0.19 | 0.18 | no |
| A | 263.15 | 33 | 0.19 | 0.19 | 0.21 | 0.20 | no |
| B | 298.15 | 25 | 1.17 | 1.40 | 1.64 | 1.89 | no |
| B | 298.15 | 20 | 1.09 | 1.37 | 1.66 | 1.97 | no |
| B | 298.15 | 33 | 1.24 | 1.42 | 1.61 | 1.80 | no |
| B | 263.15 | 25 | 3.94 | 9.71 | 24.52 | 65.47 | no |
| B | 263.15 | 20 | 2.57 | 4.99 | 9.66 | 18.94 | no |
| B | 263.15 | 33 | 4.88 | 13.63 | 38.80 | 116.59 | no |

## The prediction with one fitted quantity at all temperatures

| Electrolyte | Temperature, K | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L |
|---|---|---|---|---|---|
| A | 263.15 | 0.20 | 0.19 | 0.20 | 0.19 |
| A | 283.15 | 0.32 | 0.34 | 0.39 | 0.43 |
| A | 298.15 | 0.43 | 0.42 | 0.44 | 0.45 |
| A | 313.15 | 0.45 | 0.42 | 0.42 | 0.42 |
| B | 263.15 | 3.94 | 9.71 | 24.52 | 65.47 |
| B | 283.15 | 1.54 | 2.50 | 3.93 | 6.10 |
| B | 298.15 | 1.17 | 1.40 | 1.64 | 1.89 |
| B | 313.15 | 1.29 | 1.58 | 1.87 | 2.18 |

## The other properties of A, predicted from the ions of B (one fitted quantity)

| Property | Temperature, K | 0.5 mol/L | 1 mol/L | 1.5 mol/L | 2 mol/L |
|---|---|---|---|---|---|
| Conductivity after the fit, computed over measured | 263.15 | 1.33 | 1.02 | 0.91 | 0.98 |
| Conductivity after the fit, computed over measured | 283.15 | 1.06 | 0.95 | 0.95 | 1.07 |
| Conductivity after the fit, computed over measured | 298.15 | 1.11 | 1.00 | 0.96 | 1.01 |
| Conductivity after the fit, computed over measured | 313.15 | 1.13 | 1.03 | 0.97 | 0.97 |
| Transference number, predicted minus measured | 263.15 | +0.58 | +0.73 | +0.82 | +0.83 |
| Transference number, predicted minus measured | 283.15 | +0.27 | +0.36 | +0.42 | +0.43 |
| Transference number, predicted minus measured | 298.15 | +0.08 | +0.15 | +0.20 | +0.23 |
| Transference number, predicted minus measured | 313.15 | -0.03 | +0.01 | +0.07 | +0.12 |
| Thermodynamic factor, predicted over measured | 263.15 | 0.14 | 0.14 | 0.15 | 0.14 |
| Thermodynamic factor, predicted over measured | 283.15 | 0.18 | 0.14 | 0.13 | 0.12 |
| Thermodynamic factor, predicted over measured | 298.15 | 0.21 | 0.15 | 0.14 | 0.13 |
| Thermodynamic factor, predicted over measured | 313.15 | 0.18 | 0.14 | 0.13 | 0.13 |

## How well the theory describes an electrolyte when five quantities are fitted to it

Largest deviation over the eight fitted concentrations (0.25 to 2 mol/L): as a factor, for the transference number as a difference. The misfit is the sum of the squared differences of the fit; the column after it is the same sum when all seven quantities are fitted.

| Electrolyte | Temperature, K | Conductivity | Diffusion coefficient | Transference number | Thermodynamic factor | Misfit | Misfit with seven fitted quantities | Starts of 8 that reach the best fit |
|---|---|---|---|---|---|---|---|---|
| A | 263.15 | 1.77 | 2.09 | 0.11 | 1.17 | 2.818 | 0.193 | 6 |
| A | 283.15 | 1.14 | 1.52 | 0.10 | 1.21 | 0.926 | 0.304 | 7 |
| A | 298.15 | 1.36 | 1.26 | 0.11 | 1.36 | 1.196 | 0.629 | 7 |
| A | 313.15 | 1.55 | 1.31 | 0.10 | 1.57 | 1.951 | 0.846 | 7 |
| B | 263.15 | 1.71 | 2.28 | 0.04 | not measured | 3.133 | 0.123 | 8 |
| B | 283.15 | 1.16 | 1.11 | 0.03 | not measured | 0.085 | 0.005 | 6 |
| B | 298.15 | 1.13 | 1.07 | 0.03 | not measured | 0.057 | 0.002 | 7 |
| B | 313.15 | 1.14 | 1.05 | 0.03 | not measured | 0.054 | 0.001 | 7 |

## The fitted ion quantities

| Electrolyte | Temperature, K | Cation diffusion coefficient at infinite dilution, 1e-10 m2/s | Anion diffusion coefficient at infinite dilution, 1e-10 m2/s | Ion diameter, nm | Pairing constant, L/mol | Viscosity coefficient, L/mol | Quantities at a limit of their allowed range |
|---|---|---|---|---|---|---|---|
| A | 263.15 | 1.48 | 4.30 | 0.50 | 189 | 0.45 | none |
| A | 283.15 | 3.01 | 11.12 | 0.53 | 101 | 1.20 | none |
| A | 298.15 | 5.76 | 12.17 | 0.54 | 0.001 | 1.34 | pairing constant (lowest allowed) |
| A | 313.15 | 8.90 | 13.88 | 0.54 | 0.001 | 1.35 | pairing constant (lowest allowed) |
| B | 263.15 | 5.96 | 8.30 | 0.30 | 0.001 | 1.81 | ion diameter (lowest allowed); pairing constant (lowest allowed) |
| B | 283.15 | 7.55 | 9.47 | 0.30 | 45.1 | 0.97 | ion diameter (lowest allowed) |
| B | 298.15 | 10.06 | 12.92 | 0.31 | 66.8 | 0.86 | none |
| B | 313.15 | 12.92 | 16.66 | 0.30 | 65.6 | 0.77 | ion diameter (lowest allowed) |

Allowed ranges: sum of the two ion diffusion coefficients 0.1 to 100 (1e-10 m2/s), share of the cation 0.1 to 0.6, ion diameter 0.3 to 1.2 nm, pairing constant 0.001 to 1000 L/mol, viscosity coefficient 0 to 3 L/mol.

## The reference cell with the diffusion coefficient of A from the theory

Change of the discharge capacity against the measured coefficient (Chen 2020 cell, DFN model; within 5 % passes).

| Temperature, K | Rate, C | five ion quantities fitted to the electrolyte itself (a fit, not a prediction) | ions of the other electrolyte, one quantity fitted to the conductivity |
|---|---|---|---|
| 298.15 | 1 | +0.0 % | -0.7 % |
| 298.15 | 1.5 | +0.1 % | -3.9 % |
| 298.15 | 2 | +0.2 % | -30.1 % |
| 298.15 | 2.5 | +0.7 % | -50.0 % |
| 263.15 | 1 | no capacity (the theory has no value) | -93.3 % |

## The reading rule

With measured solvent values the theory does not pass at 298.15 K and does not pass at 263.15 K.

## The expectations written before the run

1. the fit of five quantities describes A worse than the fit of seven (misfit more than twice as large, one property off by more than 20 %): did not hold
2. a fitted quantity of A ends at a limit in at least three of four fits (2 of 4): did not hold
3. one fitted quantity: not tolerated at room temperature in both directions: held
4. one fitted quantity: not tolerated cold in either direction: held
5. not closer than the route with a measured ratio (largest deviation 2.37 as a factor, against 1.26): held
6. the verdicts are the same for the three permittivities of B: held
7. the thermodynamic factor of A is not predicted within 20 %: held
8. two fitted quantities give the same verdicts as one: held
9. the cell is within 5 % at 298.15 K and not at 263.15 K: did not hold

Run time 13 s.

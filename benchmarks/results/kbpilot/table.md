# Item BT11, a pilot: the thermodynamic factor from the stored boxes

The factor is read from the fluctuations of the numbers of molecules in cubes, in the boxes of item BT9 (1,000 solvent molecules, 4 ns, charges of the ions multiplied by 0.7). The definition and what the pilot leaves out are in the docstring of `benchmarks/run_kbpilot.py`. The cubes are 1/4, 1/3 and 1/2 of the side of the box; they are not corrected for the closed box. The error after +/- is the standard error over 8 blocks of frames.

## The six concentrations of the series

| Run | Molarity, mol/L | Measured factor | Cube 1/4 | Cube 1/3 | Cube 1/2 |
|---|---:|---:|---:|---:|---:|
| conc_c0p1_seed2 | 0.10 | 0.54 | 0.92 +/- 0.04 | 0.86 +/- 0.05 | 0.82 +/- 0.08 |
| conc_c0p1 | 0.10 | 0.54 | 0.97 +/- 0.03 | 0.98 +/- 0.04 | 1.11 +/- 0.08 |
| conc_c0p5_seed2 | 0.49 | 1.35 | 1.08 +/- 0.02 | 1.15 +/- 0.03 | 1.31 +/- 0.08 |
| conc_c0p5 | 0.49 | 1.35 | 0.99 +/- 0.02 | 0.93 +/- 0.03 | 0.88 +/- 0.05 |
| conc_c1p1_seed2 | 1.13 | 2.37 | 1.38 +/- 0.03 | 1.49 +/- 0.06 | 1.62 +/- 0.11 |
| conc_c1p1 | 1.13 | 2.37 | 1.41 +/- 0.05 | 1.53 +/- 0.07 | 1.80 +/- 0.11 |
| conc_c1p5_seed2 | 1.48 | 2.92 | 1.59 +/- 0.06 | 1.84 +/- 0.08 | 2.29 +/- 0.13 |
| conc_c1p5 | 1.49 | 2.92 | 1.44 +/- 0.08 | 1.48 +/- 0.11 | 1.42 +/- 0.13 |
| conc_c2p0 | 1.98 | 3.81 | 1.55 +/- 0.04 | 1.52 +/- 0.04 | 1.45 +/- 0.06 |
| conc_c2p0_seed2 | 1.98 | 3.81 | 1.51 +/- 0.10 | 1.48 +/- 0.14 | 1.42 +/- 0.17 |
| conc_c3p0_seed2 | 2.97 | 6.73 | 1.44 +/- 0.05 | 1.52 +/- 0.06 | 1.67 +/- 0.07 |
| conc_c3p0 | 2.97 | 6.74 | 1.38 +/- 0.07 | 1.38 +/- 0.08 | 1.45 +/- 0.09 |

* Cube 0.25 of the side: the rank correlation with the measured factor is +0.75, and the rank correlation with the molarity +0.75.
* Cube 0.33 of the side: the rank correlation with the measured factor is +0.54, and the rank correlation with the molarity +0.54.
* Cube 0.50 of the side: the rank correlation with the measured factor is +0.59, and the rank correlation with the molarity +0.59.

## The factor on the charges of the ions

The older boxes of item BT9 at the reference electrolyte (1.11 mol/kg). The measured factor at this concentration is 2.37. The boxes of the series at 0.7 are in the first table.

| Run | Factor on the charges | Solvent molecules | Cube 1/4 | Cube 1/3 | Cube 1/2 |
|---|---:|---:|---:|---:|---:|
| full | 1 | 250 | 0.92 +/- 0.01 | 1.02 +/- 0.02 | 1.26 +/- 0.07 |
| scaled_small | 0.8 | 125 | 0.91 +/- 0.01 | 0.99 +/- 0.03 | 1.11 +/- 0.03 |
| scaled | 0.8 | 250 | 1.00 +/- 0.02 | 1.11 +/- 0.03 | 1.33 +/- 0.04 |
| scaled_seed2 | 0.8 | 250 | 0.98 +/- 0.01 | 1.07 +/- 0.03 | 1.30 +/- 0.06 |
| scaled_seed3 | 0.8 | 250 | 0.92 +/- 0.02 | 1.02 +/- 0.04 | 1.19 +/- 0.05 |
| scaled_large | 0.8 | 500 | 1.04 +/- 0.02 | 1.10 +/- 0.03 | 1.23 +/- 0.04 |
| scaled_huge | 0.8 | 1000 | 1.07 +/- 0.03 | 1.12 +/- 0.04 | 1.25 +/- 0.06 |
| scaled_07 | 0.7 | 250 | 1.21 +/- 0.05 | 1.33 +/- 0.08 | 1.71 +/- 0.12 |
| charge_0p6 | 0.6 | 1000 | 1.51 +/- 0.02 | 1.57 +/- 0.05 | 1.74 +/- 0.11 |
| charge_0p5 | 0.5 | 1000 | 1.48 +/- 0.02 | 1.64 +/- 0.03 | 2.03 +/- 0.12 |

## The 62 formulations

The cube of 1/2 of the side. There is no measured factor for these electrolytes.

| Formulation | Run | Factor, cube 1/2 | Standard error |
|---|---|---:|---:|
| LiPF6_DEC20_PC80_m0p282 | form_DEC20_PC80_m0p282 | 1.55 | 0.14 |
| LiPF6_DEC20_PC80_m0p892 | form_DEC20_PC80 | 2.09 | 0.09 |
| LiPF6_DEC20_PC80_m2p373 | form_DEC20_PC80_m2p373 | 1.49 | 0.04 |
| LiPF6_DEC40_PC60_m0p320 | form_DEC40_PC60_m0p320 | 1.65 | 0.09 |
| LiPF6_DEC40_PC60_m0p802 | form_DEC40_PC60 | 2.18 | 0.07 |
| LiPF6_DEC40_PC60_m1p741 | form_DEC40_PC60_m1p741 | 1.49 | 0.04 |
| LiPF6_DEC50_PC50_m0p271 | form_DEC50_PC50_m0p271 | 1.41 | 0.04 |
| LiPF6_DEC50_PC50_m0p386 | form_DEC50_PC50_m0p386 | 1.40 | 0.04 |
| LiPF6_DEC50_PC50_m0p465 | form_DEC50_PC50 | 1.55 | 0.06 |
| LiPF6_DEC60_PC40_m0p245 | form_DEC60_PC40_m0p245 | 1.14 | 0.06 |
| LiPF6_DEC60_PC40_m0p539 | form_DEC60_PC40_m0p539 | 1.47 | 0.04 |
| LiPF6_DEC60_PC40_m0p750 | form_DEC60_PC40 | 1.79 | 0.05 |
| LiPF6_DEC70_PC30_m0p259 | form_DEC70_PC30_m0p259 | 1.20 | 0.06 |
| LiPF6_DEC70_PC30_m0p550 | form_DEC70_PC30_m0p550 | 1.61 | 0.11 |
| LiPF6_DEC70_PC30_m0p898 | form_DEC70_PC30 | 1.54 | 0.07 |
| LiPF6_DMC100_m0p500 | form_DMC100_m0p500 | 0.66 | 0.04 |
| LiPF6_DMC100_m1p500 | form_DMC100 | 1.22 | 0.14 |
| LiPF6_DMC100_m2p000 | form_DMC100_m2p000 | 1.62 | 0.11 |
| LiPF6_DMC50_EC30_MA20_m0p491 | form_DMC50_EC30_MA20_m0p491 | 1.07 | 0.08 |
| LiPF6_DMC50_EC30_MA20_m1p500 | form_DMC50_EC30_MA20 | 1.79 | 0.14 |
| LiPF6_DMC50_EC30_MA20_m2p000 | form_DMC50_EC30_MA20_m2p000 | 2.26 | 0.17 |
| LiPF6_DMC60_EC30_MA10_m0p500 | form_DMC60_EC30_MA10_m0p500 | 1.44 | 0.11 |
| LiPF6_DMC60_EC30_MA10_m1p491 | form_DMC60_EC30_MA10 | 2.02 | 0.10 |
| LiPF6_DMC60_EC30_MA10_m1p982 | form_DMC60_EC30_MA10_m1p982 | 2.52 | 0.27 |
| LiPF6_DMC70_EC25_EMC05_m1p200 | form_DMC70_EC25_EMC05 | 1.87 | 0.13 |
| LiPF6_DMC70_EC30_m0p491 | form_DMC70_EC30_m0p491 | 1.43 | 0.08 |
| LiPF6_DMC70_EC30_m1p000 | form_DMC70_EC30 | 1.76 | 0.04 |
| LiPF6_DMC70_EC30_m2p000 | form_DMC70_EC30_m2p000 | 2.11 | 0.18 |
| LiPF6_DMC80_EC20_m0p500 | form_DMC80_EC20_m0p500 | 1.17 | 0.08 |
| LiPF6_DMC80_EC20_m1p500 | form_DMC80_EC20 | 1.64 | 0.12 |
| LiPF6_DMC80_EC20_m2p000 | form_DMC80_EC20_m2p000 | 1.95 | 0.10 |
| LiPF6_DMC90_EC10_m0p500 | form_DMC90_EC10_m0p500 | 0.98 | 0.06 |
| LiPF6_DMC90_EC10_m1p500 | form_DMC90_EC10 | 1.32 | 0.06 |
| LiPF6_DMC90_EC10_m2p000 | form_DMC90_EC10_m2p000 | 1.55 | 0.03 |
| LiPF6_EC10_EMC90_m0p500 | form_EC10_EMC90_m0p500 | 0.93 | 0.07 |
| LiPF6_EC10_EMC90_m1p500 | form_EC10_EMC90 | 1.25 | 0.10 |
| LiPF6_EC10_EMC90_m2p000 | form_EC10_EMC90_m2p000 | 1.58 | 0.09 |
| LiPF6_EC15_PC85_m0p446 | form_EC15_PC85 | 1.21 | 0.08 |
| LiPF6_EC20_EMC80_m0p454 | form_EC20_EMC80_m0p454 | 0.93 | 0.06 |
| LiPF6_EC20_EMC80_m1p110 | form_EC20_EMC80 | 1.56 | 0.08 |
| LiPF6_EC20_EMC80_m2p000 | form_EC20_EMC80_m2p000 | 1.81 | 0.17 |
| LiPF6_EC30_EMC50_MA20_m0p508 | form_EC30_EMC50_MA20_m0p508 | 1.36 | 0.07 |
| LiPF6_EC30_EMC50_MA20_m1p492 | form_EC30_EMC50_MA20 | 1.64 | 0.23 |
| LiPF6_EC30_EMC50_MA20_m1p992 | form_EC30_EMC50_MA20_m1p992 | 1.82 | 0.10 |
| LiPF6_EC30_EMC60_MA10_m0p570 | form_EC30_EMC60_MA10_m0p570 | 1.21 | 0.05 |
| LiPF6_EC30_EMC60_MA10_m1p596 | form_EC30_EMC60_MA10 | 1.38 | 0.23 |
| LiPF6_EC30_EMC60_MA10_m2p105 | form_EC30_EMC60_MA10_m2p105 | 2.76 | 0.14 |
| LiPF6_EC30_EMC70_m0p443 | form_EC30_EMC70_m0p443 | 1.19 | 0.06 |
| LiPF6_EC30_EMC70_m1p110 | conc_c1p1 | 1.80 | 0.11 |
| LiPF6_EC30_EMC70_m1p110 | conc_c1p1_seed2 | 1.62 | 0.11 |
| LiPF6_EC30_EMC70_m2p009 | form_EC30_EMC70_m2p009 | 1.33 | 0.07 |
| LiPF6_EC40_EMC60_m0p428 | form_EC40_EMC60_m0p428 | 1.24 | 0.13 |
| LiPF6_EC40_EMC60_m1p077 | form_EC40_EMC60 | 1.62 | 0.08 |
| LiPF6_EC40_EMC60_m1p574 | form_EC40_EMC60_m1p574 | 1.08 | 0.08 |
| LiPF6_EC50_EMC50_m0p540 | form_EC50_EMC50_m0p540 | 1.41 | 0.04 |
| LiPF6_EC50_EMC50_m1p212 | form_EC50_EMC50 | 1.50 | 0.07 |
| LiPF6_EC50_EMC50_m1p806 | form_EC50_EMC50_m1p806 | 1.35 | 0.04 |
| LiPF6_EC60_PC40_m0p450 | form_EC60_PC40_m0p450 | 1.31 | 0.09 |
| LiPF6_EC60_PC40_m0p813 | form_EC60_PC40 | 1.85 | 0.11 |
| LiPF6_EC60_PC40_m2p102 | form_EC60_PC40_m2p102 | 1.85 | 0.19 |
| LiPF6_EMC100_m0p500 | form_EMC100_m0p500 | 0.69 | 0.02 |
| LiPF6_EMC100_m1p500 | form_EMC100 | 1.03 | 0.08 |
| LiPF6_EMC100_m2p000 | form_EMC100_m2p000 | 1.45 | 0.12 |

## The closed box, corrected

The cubes of a window of sizes are counted in every box, and the matrix of the open system is found by the regression of the docstring of `benchmarks/run_kbpilot.py` (the form of Sevilla and Cortes-Huerto, arXiv:2110.14536, Eq. 14). Window A has the cubes 0.200 to 0.300 of the side of the box and window B has 0.20 to 0.50. The rule of the reading was written before any corrected number was computed. The error after +/- is the standard error over 8 blocks of frames.

| Run | Molarity, mol/L | Measured factor | Cube 1/4, not corrected | Window A, corrected | Window B, corrected |
|---|---:|---:|---:|---:|---:|
| conc_c0p1_seed2 | 0.10 | 0.54 | 0.92 | 0.74 +/- 0.08 | 0.63 +/- 0.09 |
| conc_c0p1 | 0.10 | 0.54 | 0.97 | 0.92 +/- 0.07 | 0.96 +/- 0.11 |
| conc_c0p5_seed2 | 0.49 | 1.35 | 1.08 | 1.18 +/- 0.05 | 1.27 +/- 0.17 |
| conc_c0p5 | 0.49 | 1.35 | 0.99 | 0.83 +/- 0.05 | 0.69 +/- 0.05 |
| conc_c1p1_seed2 | 1.13 | 2.37 | 1.38 | 1.71 +/- 0.16 | 1.59 +/- 0.19 |
| conc_c1p1 | 1.13 | 2.37 | 1.41 | 1.90 +/- 0.23 | 1.91 +/- 0.22 |
| conc_c1p1_long | 1.13 | 2.37 | - | 1.67 +/- 0.14 | 1.75 +/- 0.24 |
| conc_c1p5_seed2 | 1.48 | 2.92 | 1.59 | 2.75 +/- 0.45 | 2.97 +/- 0.43 |
| conc_c1p5 | 1.49 | 2.92 | 1.44 | 1.82 +/- 0.30 | 1.32 +/- 0.18 |
| conc_c2p0 | 1.98 | 3.81 | 1.55 | 1.62 +/- 0.08 | 1.21 +/- 0.07 |
| conc_c2p0_seed2 | 1.98 | 3.81 | 1.51 | 1.61 +/- 0.37 | 1.22 +/- 0.25 |
| conc_c3p0_long | 2.97 | 6.72 | - | 2.72 +/- 0.49 | 2.26 +/- 0.35 |
| conc_c3p0_seed2 | 2.97 | 6.73 | 1.44 | 1.84 +/- 0.10 | 1.64 +/- 0.07 |
| conc_c3p0 | 2.97 | 6.74 | 1.38 | 1.46 +/- 0.20 | 1.29 +/- 0.14 |

The runs with `_long` in their name are boxes of 20 ns; the others are of 4 ns.

**The reading of the rule.**

* *Is the method readable?* The geometric mean over the 12 boxes of the factor from window B over the factor from window A is 0.89 (the rule asks for 0.8 to 1.25), with single boxes from 0.73 to 1.08. The scatter of one start is 0.19 in the logarithm of the factor (the rule asks for at most 0.25). So the method is readable.
* *Is the measured level reached?* The ratio of the factor of window A to the measured factor, as the geometric mean of the two starts, is 0.76 at 1.13 mol/L, 0.77 at 1.49 mol/L, 0.42 at 1.98 mol/L, 0.24 at 2.97 mol/L. Its geometric mean over the four concentrations is 0.49, and the rule asks for 0.71 to 1.4. The level is not reached.
* *Outcome (b).* The closed box is not the cause: the force field with the charges of the ions multiplied by 0.7 does not give the measured factor.
* *Described, not judged.* The rank correlation of the corrected factor with the measured one over the 12 boxes is +0.52 (window A) and +0.45 (window B); the cube of 1/4 without correction gave +0.75.

**The boxes with other charge factors, corrected** (described, not judged). The measured factor at 1.11 mol/kg is 2.37.

| Run | Factor on the charges | Solvent molecules | Window A | Window B |
|---|---:|---:|---:|---:|
| full | 1 | 250 | 1.36 +/- 0.11 | 1.47 +/- 0.20 |
| scaled_small | 0.8 | 125 | 1.30 +/- 0.21 | 1.18 +/- 0.11 |
| scaled | 0.8 | 250 | 1.45 +/- 0.11 | 1.49 +/- 0.10 |
| scaled_seed2 | 0.8 | 250 | 1.33 +/- 0.13 | 1.40 +/- 0.18 |
| scaled_seed3 | 0.8 | 250 | 1.30 +/- 0.13 | 1.38 +/- 0.13 |
| scaled_large | 0.8 | 500 | 1.14 +/- 0.06 | 1.17 +/- 0.06 |
| scaled_huge | 0.8 | 1000 | 1.17 +/- 0.09 | 1.14 +/- 0.10 |
| scaled_07 | 0.7 | 250 | 1.71 +/- 0.44 | 2.02 +/- 0.34 |
| charge_0p6 | 0.6 | 1000 | 1.86 +/- 0.14 | 1.69 +/- 0.19 |
| charge_0p5 | 0.5 | 1000 | 2.12 +/- 0.11 | 2.34 +/- 0.32 |

**The 62 formulations, corrected** (described, not judged; window A; there is no measured factor for these electrolytes).

| Formulation | Run | Window A | Window B |
|---|---|---:|---:|
| LiPF6_DEC20_PC80_m0p282 | form_DEC20_PC80_m0p282 | 1.55 +/- 0.21 | 1.59 +/- 0.34 |
| LiPF6_DEC20_PC80_m0p892 | form_DEC20_PC80 | 2.39 +/- 0.17 | 2.66 +/- 0.27 |
| LiPF6_DEC20_PC80_m2p373 | form_DEC20_PC80_m2p373 | 1.70 +/- 0.11 | 1.35 +/- 0.06 |
| LiPF6_DEC40_PC60_m0p320 | form_DEC40_PC60_m0p320 | 1.51 +/- 0.08 | 1.84 +/- 0.15 |
| LiPF6_DEC40_PC60_m0p802 | form_DEC40_PC60 | 1.96 +/- 0.22 | 2.93 +/- 0.53 |
| LiPF6_DEC40_PC60_m1p741 | form_DEC40_PC60_m1p741 | 1.55 +/- 0.11 | 1.32 +/- 0.04 |
| LiPF6_DEC50_PC50_m0p271 | form_DEC50_PC50_m0p271 | 1.21 +/- 0.05 | 1.39 +/- 0.14 |
| LiPF6_DEC50_PC50_m0p386 | form_DEC50_PC50_m0p386 | 1.20 +/- 0.10 | 1.27 +/- 0.08 |
| LiPF6_DEC50_PC50_m0p465 | form_DEC50_PC50 | 1.39 +/- 0.14 | 1.70 +/- 0.15 |
| LiPF6_DEC60_PC40_m0p245 | form_DEC60_PC40_m0p245 | 0.89 +/- 0.09 | 0.95 +/- 0.09 |
| LiPF6_DEC60_PC40_m0p539 | form_DEC60_PC40_m0p539 | 1.48 +/- 0.11 | 1.49 +/- 0.08 |
| LiPF6_DEC60_PC40_m0p750 | form_DEC60_PC40 | 1.53 +/- 0.06 | 1.97 +/- 0.09 |
| LiPF6_DEC70_PC30_m0p259 | form_DEC70_PC30_m0p259 | 0.97 +/- 0.07 | 1.05 +/- 0.11 |
| LiPF6_DEC70_PC30_m0p550 | form_DEC70_PC30_m0p550 | 1.72 +/- 0.31 | 1.81 +/- 0.30 |
| LiPF6_DEC70_PC30_m0p898 | form_DEC70_PC30 | 1.56 +/- 0.08 | 1.52 +/- 0.09 |
| LiPF6_DMC100_m0p500 | form_DMC100_m0p500 | 0.52 +/- 0.04 | 0.48 +/- 0.05 |
| LiPF6_DMC100_m1p500 | form_DMC100 | 1.21 +/- 0.16 | 1.01 +/- 0.21 |
| LiPF6_DMC100_m2p000 | form_DMC100_m2p000 | 1.80 +/- 0.18 | 1.48 +/- 0.15 |
| LiPF6_DMC50_EC30_MA20_m0p491 | form_DMC50_EC30_MA20_m0p491 | 0.96 +/- 0.06 | 0.88 +/- 0.12 |
| LiPF6_DMC50_EC30_MA20_m1p500 | form_DMC50_EC30_MA20 | 1.94 +/- 0.16 | 1.73 +/- 0.24 |
| LiPF6_DMC50_EC30_MA20_m2p000 | form_DMC50_EC30_MA20_m2p000 | 3.02 +/- 0.84 | 3.00 +/- 0.88 |
| LiPF6_DMC60_EC30_MA10_m0p500 | form_DMC60_EC30_MA10_m0p500 | 1.26 +/- 0.13 | 1.40 +/- 0.22 |
| LiPF6_DMC60_EC30_MA10_m1p491 | form_DMC60_EC30_MA10 | 2.49 +/- 0.22 | 2.30 +/- 0.29 |
| LiPF6_DMC60_EC30_MA10_m1p982 | form_DMC60_EC30_MA10_m1p982 | 3.03 +/- 0.75 | 3.22 +/- 1.21 |
| LiPF6_DMC70_EC25_EMC05_m1p200 | form_DMC70_EC25_EMC05 | 1.94 +/- 0.40 | 2.16 +/- 0.45 |
| LiPF6_DMC70_EC30_m0p491 | form_DMC70_EC30_m0p491 | 1.26 +/- 0.06 | 1.42 +/- 0.16 |
| LiPF6_DMC70_EC30_m1p000 | form_DMC70_EC30 | 1.96 +/- 0.13 | 1.88 +/- 0.12 |
| LiPF6_DMC70_EC30_m2p000 | form_DMC70_EC30_m2p000 | 2.63 +/- 0.38 | 2.29 +/- 0.37 |
| LiPF6_DMC80_EC20_m0p500 | form_DMC80_EC20_m0p500 | 1.01 +/- 0.06 | 1.03 +/- 0.13 |
| LiPF6_DMC80_EC20_m1p500 | form_DMC80_EC20 | 1.74 +/- 0.20 | 1.63 +/- 0.18 |
| LiPF6_DMC80_EC20_m2p000 | form_DMC80_EC20_m2p000 | 2.13 +/- 0.22 | 1.99 +/- 0.18 |
| LiPF6_DMC90_EC10_m0p500 | form_DMC90_EC10_m0p500 | 0.82 +/- 0.07 | 0.83 +/- 0.09 |
| LiPF6_DMC90_EC10_m1p500 | form_DMC90_EC10 | 1.41 +/- 0.14 | 1.13 +/- 0.08 |
| LiPF6_DMC90_EC10_m2p000 | form_DMC90_EC10_m2p000 | 1.60 +/- 0.10 | 1.33 +/- 0.04 |
| LiPF6_EC10_EMC90_m0p500 | form_EC10_EMC90_m0p500 | 0.80 +/- 0.07 | 0.78 +/- 0.08 |
| LiPF6_EC10_EMC90_m1p500 | form_EC10_EMC90 | 1.42 +/- 0.16 | 1.10 +/- 0.13 |
| LiPF6_EC10_EMC90_m2p000 | form_EC10_EMC90_m2p000 | 2.01 +/- 0.23 | 1.50 +/- 0.13 |
| LiPF6_EC15_PC85_m0p446 | form_EC15_PC85 | 1.14 +/- 0.14 | 1.06 +/- 0.13 |
| LiPF6_EC20_EMC80_m0p454 | form_EC20_EMC80_m0p454 | 0.82 +/- 0.07 | 0.75 +/- 0.12 |
| LiPF6_EC20_EMC80_m1p110 | form_EC20_EMC80 | 1.51 +/- 0.12 | 1.60 +/- 0.12 |
| LiPF6_EC20_EMC80_m2p000 | form_EC20_EMC80_m2p000 | 2.32 +/- 0.60 | 1.88 +/- 0.35 |
| LiPF6_EC30_EMC50_MA20_m0p508 | form_EC30_EMC50_MA20_m0p508 | 1.21 +/- 0.13 | 1.31 +/- 0.20 |
| LiPF6_EC30_EMC50_MA20_m1p492 | form_EC30_EMC50_MA20 | 1.90 +/- 0.46 | 1.60 +/- 0.55 |
| LiPF6_EC30_EMC50_MA20_m1p992 | form_EC30_EMC50_MA20_m1p992 | 2.04 +/- 0.23 | 1.88 +/- 0.26 |
| LiPF6_EC30_EMC60_MA10_m0p570 | form_EC30_EMC60_MA10_m0p570 | 1.17 +/- 0.07 | 1.05 +/- 0.08 |
| LiPF6_EC30_EMC60_MA10_m1p596 | form_EC30_EMC60_MA10 | 1.49 +/- 0.31 | 1.23 +/- 0.39 |
| LiPF6_EC30_EMC60_MA10_m2p105 | form_EC30_EMC60_MA10_m2p105 | 3.64 +/- 0.80 | 3.89 +/- 0.60 |
| LiPF6_EC30_EMC70_m0p443 | form_EC30_EMC70_m0p443 | 0.96 +/- 0.07 | 1.03 +/- 0.10 |
| LiPF6_EC30_EMC70_m1p110 | conc_c1p1 | 1.90 +/- 0.23 | 1.91 +/- 0.22 |
| LiPF6_EC30_EMC70_m1p110 | conc_c1p1_seed2 | 1.71 +/- 0.16 | 1.59 +/- 0.19 |
| LiPF6_EC30_EMC70_m2p009 | form_EC30_EMC70_m2p009 | 1.44 +/- 0.18 | 1.18 +/- 0.10 |
| LiPF6_EC40_EMC60_m0p428 | form_EC40_EMC60_m0p428 | 1.06 +/- 0.21 | 1.07 +/- 0.22 |
| LiPF6_EC40_EMC60_m1p077 | form_EC40_EMC60 | 1.76 +/- 0.22 | 1.56 +/- 0.12 |
| LiPF6_EC40_EMC60_m1p574 | form_EC40_EMC60_m1p574 | 1.15 +/- 0.13 | 0.87 +/- 0.09 |
| LiPF6_EC50_EMC50_m0p540 | form_EC50_EMC50_m0p540 | 1.34 +/- 0.11 | 1.38 +/- 0.09 |
| LiPF6_EC50_EMC50_m1p212 | form_EC50_EMC50 | 1.62 +/- 0.14 | 1.40 +/- 0.14 |
| LiPF6_EC50_EMC50_m1p806 | form_EC50_EMC50_m1p806 | 1.56 +/- 0.07 | 1.13 +/- 0.05 |
| LiPF6_EC60_PC40_m0p450 | form_EC60_PC40_m0p450 | 1.23 +/- 0.09 | 1.20 +/- 0.17 |
| LiPF6_EC60_PC40_m0p813 | form_EC60_PC40 | 1.95 +/- 0.25 | 2.03 +/- 0.32 |
| LiPF6_EC60_PC40_m2p102 | form_EC60_PC40_m2p102 | 2.15 +/- 0.43 | 1.81 +/- 0.36 |
| LiPF6_EMC100_m0p500 | form_EMC100_m0p500 | 0.56 +/- 0.03 | 0.53 +/- 0.02 |
| LiPF6_EMC100_m1p500 | form_EMC100 | 1.03 +/- 0.08 | 0.83 +/- 0.09 |
| LiPF6_EMC100_m2p000 | form_EMC100_m2p000 | 1.35 +/- 0.16 | 1.24 +/- 0.15 |


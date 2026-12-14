# Item MS9: a parameter set for a cell model, with its deviations

The cell model is PyBaMM's SPMe with the growth of the passivating layer, on the published parameter set of a graphite / nickel-manganese-cobalt oxide cell (`Chen2020`). One cycle is a discharge at the one-hour rate to 2.5 V, a charge back to 4.2 V and a hold. At the published values the cell gives 4.992 A.h at the first of 10 cycles and 4.991 A.h at the last, losing 0.023 % of its capacity.

## What this program predicts, and how sure it is

| parameter | what the program gives | 95 % interval | deviation calibrated? | from |
|---|---|---|---|---|
| Positive particle diffusivity [m2.s-1] | 4.81e-22 m2.s-1 | 3.78e-30 to 8.19e-14 | yes, z rms 1.07 | diffusion coefficient |
| Positive electrode OCP [V] | 0.2768 V | -1.6354 to 2.2003 | yes, z rms 0.98 | open-circuit voltage |
| Electrolyte conductivity [S.m-1] | 0.9866 factor | 0.7627 to 1.2781 | yes, z rms 1.01 | electrolyte conductivity |
| Positive electrode Bruggeman coefficient (electrolyte) | 1.9063 exponent | 1.5933 to 2.2212 | yes, z rms 1.04 | electrode tortuosity |
| Positive electrode exchange-current density [A.m-2] | 1.0000 factor | 0.1024 to 9.8984 | not predicted | exchange current |

The kind of each number matters: a diffusion coefficient and a Bruggeman exponent replace the published value, a conductivity and an exchange current multiply it, and a voltage is added to it. A conductivity and an exchange-current density are functions of concentration and of state of charge in a cell model, so a prediction of one condition can only be a factor on the whole function.

## The capacity-against-cycle curve under each deviation

Each parameter is drawn from its own deviation while the others keep their published values, and the cell model runs once per draw (200 draws). The interval is that of the capacity of the last cycle.

| parameter | interval of the last cycle, A.h | holds the published curve? | runs the cell model refused | share of the variance | elasticity |
|---|---|---|---:|---:|---:|
| Positive electrode OCP [V] | 0.038 to 5.421 | yes | 6 % | 72.8 % | -2.426 |
| Positive particle diffusivity [m2.s-1] | 0.611 to 5.009 | yes | 0 % | 27.2 % | +0.004 |
| Positive electrode exchange-current density [A.m-2] | 4.958 to 4.998 | yes | 0 % | 0.0 % | +0.002 |
| Positive electrode Bruggeman coefficient (electrolyte) | 4.983 to 4.990 | no, 0 of 10 cycles | 0 % | 5.83e-05 % | -0.002 |
| Electrolyte conductivity [S.m-1] | 4.989 to 4.992 | yes | 0 % | 1.17e-05 % | +0.001 |

The two last columns answer two different questions. The share of the variance is what this program's own deviations do: it ranks the parameters by how much better they would have to be known. The elasticity is the relative change of the capacity for a relative change of one tenth in the parameter, around the published value, which does not depend on this program at all and is the reading the cell-model literature states.

The two orders are not the same, and neither is the one the item expected, which is the solid diffusion coefficient and the exchange current ahead of the voltage curve. The open-circuit voltage comes first in both. The reason is the same in both columns and it is a matter of scale: a tenth of a voltage is 0.38 V, which empties a cell, while a tenth of a diffusion coefficient changes almost nothing, and the deviation this program has on a voltage is about one volt, where a measured open-circuit curve is known to millivolts. The literature's ranking is for a cell whose voltage curve has been measured. Between the two transport parameters the expected order does come out: the diffusion coefficient is ahead of the exchange current in both columns.

## How accurate the barrier would have to be

The deviation of the predicted barrier is made smaller by each factor below and the cell model is run again, 60 draws over 3 cycles. An interval is worth using only if it is both narrow -- inside 0.250 A.h, which is 5 % of the published capacity -- and still holds the capacity the published value gives.

| the barrier known to, eV | interval of the capacity, A.h | narrow? | holds the published capacity? |
|---|---|---|---|
| 0.254 | 0.611 to 5.010 | no | yes |
| 0.127 | 0.611 to 1.186 | no | no |
| 0.064 | 0.611 to 0.614 | yes | no |
| 0.025 | 0.611 to 0.611 | yes | no |
| 0.013 | 0.611 to 0.611 | yes | no |
| 0.005 | 0.611 to 0.611 | yes | no |

No row is both. A narrower deviation gives a narrower interval, but the interval closes on the capacity the median prediction gives, and that prediction is wrong: the barrier is over-predicted, so the diffusion coefficient comes out several orders of magnitude too small. The error of this channel is a bias and not a spread, and a tolerance rule cannot repair a bias. What this parameter needs is not a smaller deviation but a better prediction, which for a cathode of this kind means the barrier from the fine level itself.

## The electrolyte at faster discharge and in the cold

At the one-hour rate the cell hardly responds to its electrolyte, so the two electrolyte-side parameters are drawn again where it can matter: faster discharges at room temperature, and colder cells. Each run is one discharge of the full DFN model, 100 draws per parameter, because the single-particle model approximates the electrolyte and is not meant for high rates.

The published electrolyte functions have **no temperature dependence**; of the whole parameter set only the two exchange-current densities depend on temperature. A cold run of the published set is therefore a cold cell with a warm electrolyte. The program supplies what is missing: the composition model of item BT5 predicts the activation energy of the conductivity as well, with the solvent mixture held out.

| quantity, for the cell's electrolyte | measured | predicted | over the 62 electrolytes: error, and for the mean | z rms |
|---|---:|---:|---|---:|
| conductivity at 298 K, log10 mS/cm | 0.946 | 0.971 +/- 0.058 | 0.069 against 0.146 | 1.01 |
| activation energy, kJ/mol | 13.684 | 13.562 +/- 0.914 | 1.466 against 3.535 | 1.13 |

Three capacities are compared under every condition. *Published* is the cell model's own. *Measured electrolyte* replaces its conductivity by the one CALiSol-23 measured for this electrolyte, carried to the cell's temperature by the measured activation energy: that is the curve a prediction is judged against. The intervals come from drawing the predicted parameters.

| temperature, K | rate | published, A.h | measured electrolyte, A.h | interval from the conductivity, A.h | holds the measured electrolyte? | interval from the Bruggeman exponent, A.h | holds the published curve? | share of the Bruggeman exponent |
|---:|---:|---:|---:|---|---|---|---|---:|
| 298 | 1C | 4.991 | 4.991 | 4.990 to 4.993 | yes | 4.983 to 4.990 | no | 85.3 % |
| 298 | 1.5C | 4.905 | 4.904 | 4.901 to 4.908 | yes | 4.837 to 4.900 | no | 98.6 % |
| 298 | 2C | 4.783 | 4.779 | 4.771 to 4.793 | yes | 3.053 to 4.706 | no | 100.0 % |
| 298 | 2.5C | 3.675 | 3.662 | 3.640 to 3.715 | yes | 1.692 to 3.144 | no | 99.7 % |
| 263 | 1C | 4.960 | 4.949 | 4.943 to 4.956 | yes | -- | -- | -- |
| 263 | 1.5C | 4.863 | 4.833 | 4.814 to 4.852 | yes | -- | -- | -- |
| 253 | 1C | 4.949 | 4.930 | 4.921 to 4.940 | yes | -- | -- | -- |
| 253 | 1.5C | 4.848 | 4.793 | 4.756 to 4.824 | yes | -- | -- | -- |

**The conductivity is right, now that it can be seen.** The predicted interval holds the capacity of the measured electrolyte under 8 of 8 conditions. In the cold it also excludes the published curve under 4 of 4: the published set, whose electrolyte does not get colder, gives too much capacity, and the predicted activation energy corrects it by about as much as the measured one does. The effect is modest -- a few hundredths of an ampere-hour, at most about 1 % -- because the conductivity is the only electrolyte property that is carried to the cold; the electrolyte diffusivity and the two solid diffusivities stay at their room values in this parameter set.

**The tortuosity takes over at faster discharge, and its error grows with it.** At 2.5C the Bruggeman exponent explains 99.7 % of the variance, its interval runs from 1.692 to 3.144 A.h, and it misses the published 3.675 A.h by 0.531 A.h. At 1C the same miss was 0.0015 A.h. The generated structures are more tortuous than the 1.5 the cell's authors fitted. How much that costs at a fast discharge depends on the electrolyte the cell is given, as the second reference below shows.

### The second reference: all four transport parameters measured

The published cell takes its conductivity and electrolyte diffusivity from one study at room temperature and holds the transference number (the share of the current the lithium ion carries) and the thermodynamic factor constant. Landesfeind and Gasteiger (2019) measured all four for the same electrolyte, LiPF6 in EC:EMC 3:7 by weight, between 263 and 323 K and between 0.1 and 3.0 mol/L; PyBaMM ships their fitted functions in its ORegan2022 parameter set. *Conductivity only* puts their conductivity alone into the cell, which is the fair reference for the predicted conductivity. *All four* puts in every transport parameter; in colder cells the transference number and the thermodynamic factor are read at 293 K, because the study says these two are less precise below +20 degrees Celsius and its fit gives a negative transference number from 0 degrees down. At room temperature the Bruggeman exponent is drawn again with all four in place.

| temperature, K | rate | published, A.h | measured conductivity only, A.h | interval from the predicted conductivity, A.h | holds it? | all four measured, A.h | interval from the Bruggeman exponent with all four measured, A.h | holds it? |
|---:|---:|---:|---:|---|---|---:|---|---|
| 298 | 1C | 4.991 | 4.991 | 4.990 to 4.993 | yes | 4.987 | 4.978 to 4.985 | no |
| 298 | 1.5C | 4.905 | 4.904 | 4.901 to 4.908 | yes | 4.899 | 4.878 to 4.896 | no |
| 298 | 2C | 4.783 | 4.778 | 4.771 to 4.793 | yes | 4.789 | 4.704 to 4.779 | no |
| 298 | 2.5C | 3.675 | 3.699 | 3.640 to 3.715 | yes | 4.609 | 3.873 to 4.574 | no |
| 263 | 1C | 4.960 | 4.948 | 4.943 to 4.956 | yes | 4.755 | -- | -- |
| 263 | 1.5C | 4.863 | 4.804 | 4.814 to 4.852 | no | 3.512 | -- | -- |
| 253 (outside the measured range) | 1C | 4.949 | 4.921 | 4.921 to 4.940 | yes | 3.788 | -- | -- |
| 253 (outside the measured range) | 1.5C | 4.848 | 4.427 | 4.756 to 4.824 | no | 2.409 | -- | -- |

**The predicted conductivity against the measured temperature dependence.** The predicted interval holds the capacity of the measured conductivity under 6 of 8 conditions. It misses at 263 K and 1.5C by 0.010 A.h; 253 K and 1.5C by 0.329 A.h, below the coldest measured temperature. A single activation energy, which is what the prediction carries to the cold, describes the conductivity near room temperature; the measured conductivity falls faster the colder it gets.

**At fast discharge the published electrolyte decides the verdict on the tortuosity.** At 2.5C the cell with all four measured parameters gives 4.609 A.h against the published 3.675, mostly because the measured diffusivity is larger. With the measured electrolyte in place the Bruggeman interval runs from 3.873 to 4.574 A.h and misses by 0.035 A.h, where it missed the published curve by 0.531. The exponent is still too large, but most of the earlier miss came from the published electrolyte, not from the tortuosity.

**In the cold the parameters that are not predicted decide the capacity.** At 253 K and 1.5C the measured conductivity alone gives 4.427 A.h and all four measured parameters give 2.409, against the published 4.848. The difference between the two measured capacities comes from the diffusivity, the transference number and the thermodynamic factor, for which this program has no prediction.

### How accurate the three parameters without a prediction have to be

This program does not predict the salt diffusion coefficient, the cation transference number or the thermodynamic factor of the electrolyte (plan items BT9, BT10 and BT11). Before any of them is simulated, this stage asks how accurate each one has to be. The cell holds the electrolyte with all four transport parameters as Landesfeind and Gasteiger (2019) measured them. One parameter at a time is then multiplied by a factor (the diffusion coefficient and the thermodynamic factor) or shifted by a constant (the transference number) over a fixed set of points, and the full model is run once per point. Nothing is drawn: the capacity for any spread of the parameter can be read from such a curve.

The *tolerated range* is the connected range around the measured function inside which the discharge capacity stays within the stated share of the capacity with the measured function. The *tolerated deviation* is the largest standard deviation of an error whose 95 % interval stays inside that range: of the natural logarithm for a factor, of the number itself for a shift. The nearer end of the range sets it. An end written with < or > is the outermost point that was run, so the range is at least that wide, and a deviation written with >= is a lower bound for the same reason. An end written with * is the last point before one at which the model gave no usable discharge.

**The capacity may move by 1 %.**

| Temperature, K | Rate | Capacity with the measured electrolyte, A.h | Diffusion coefficient: tolerated factor | Tolerated deviation of its logarithm | Transference number: tolerated shift | Tolerated deviation | Thermodynamic factor: tolerated factor | Tolerated deviation of its logarithm |
|---:|---:|---:|---|---:|---|---:|---|---:|
| 298 | 1C | 4.987 | 0.40 to > 20.00 | 0.470 | < -0.40 to > +0.40 | >= 0.204 | < 0.20 to 3.17 | 0.588 |
| 298 | 1.5C | 4.899 | 0.61 to > 20.00 | 0.250 | -0.28 to > +0.40 | 0.143 | < 0.20 to 2.01 | 0.356 |
| 298 | 2C | 4.789 | 0.81 to 2.53 | 0.105 | -0.11 to +0.30 | 0.057 | 0.30 to 1.40 | 0.171 |
| 298 | 2.5C | 4.609 | 0.93 to 1.14 | 0.034 | -0.04 to +0.06 | 0.021 | 0.78 to 1.16 | 0.078 |
| 263 | 1C | 4.755 | 0.96 to 1.07 | 0.023 | -0.03 to +0.03 | 0.013 | 0.89 to 1.09 | 0.046 |
| 263 | 1.5C | 3.512 | 0.99 to 1.01 | 0.005 | -0.01 to +0.01 | 0.003 | 0.92 to 1.08 | 0.037 |
| 253 | 1C | 3.788 | 0.98 to 1.02 | 0.008 | -0.01 to +0.01 | 0.005 | 0.93 to 1.06 | 0.032 |
| 253 | 1.5C | 2.409 | 0.99 to 1.01 | 0.004 | -0.01 to +0.01 | 0.003 | 0.81 to 1.14 | 0.066 |

**The capacity may move by 5 %.**

| Temperature, K | Rate | Capacity with the measured electrolyte, A.h | Diffusion coefficient: tolerated factor | Tolerated deviation of its logarithm | Transference number: tolerated shift | Tolerated deviation | Thermodynamic factor: tolerated factor | Tolerated deviation of its logarithm |
|---:|---:|---:|---|---:|---|---:|---|---:|
| 298 | 1C | 4.987 | 0.32 to > 20.00 | 0.585 | < -0.40 to > +0.40 | >= 0.204 | < 0.20 to > 5.00 | >= 0.821 |
| 298 | 1.5C | 4.899 | 0.49 to > 20.00 | 0.367 | < -0.40 to > +0.40 | >= 0.204 | < 0.20 to 3.34 | 0.616 |
| 298 | 2C | 4.789 | 0.67 to > 20.00 | 0.206 | -0.28 to > +0.40 | 0.143 | < 0.20 to 2.20 | 0.403 |
| 298 | 2.5C | 4.609 | 0.83 to > 20.00 | 0.098 | -0.13 to > +0.40 | 0.064 | < 0.20 to 1.58 | 0.233 |
| 263 | 1C | 4.755 | 0.85 to > 20.00 | 0.086 | -0.10 to > +0.40 | 0.053 | < 0.20 to 1.41 | 0.174 |
| 263 | 1.5C | 3.512 | 0.96 to 1.05 | 0.023 | -0.03 to +0.03 | 0.017 | 0.48 to 1.37 | 0.160 |
| 253 | 1C | 3.788 | 0.93 to 1.10 | 0.040 | -0.05 to +0.06 | 0.027 | 0.67 to 1.35 | 0.154 |
| 253 | 1.5C | 2.409 | 0.96 to 1.04 | 0.020 | -0.03 to +0.03 | 0.014 | < 0.20 to 1.55 | 0.224 |

For scale: at 1 mol/L and 298 K the measured diffusion coefficient is 2.89e-10 m2/s, the measured transference number 0.221 and the measured thermodynamic factor 2.18.

**Where each parameter has to be most accurate, at 5 % of the capacity:** the salt diffusion coefficient at 253 K and 1.5C, where the tolerated deviation is 0.020 (a factor between 0.96 and 1.04); the cation transference number at 253 K and 1.5C, where the tolerated deviation is 0.014 (an error within 0.026 either way); the thermodynamic factor at 253 K and 1C, where the tolerated deviation is 0.154 (a factor between 0.74 and 1.35).

**At room temperature only a diffusion coefficient that is too small is punished.** A larger one costs less than 5 % of the capacity at every factor that was tried, up to 20. The lower end of the tolerated factor rises with the rate: 0.32 at 1C, 0.49 at 1.5C, 0.67 at 2C, 0.83 at 2.5C. A prediction of this parameter should therefore err on the high side.

### What the cheapest reference of each item costs

Each of the three items names a value that needs no new data. For the diffusion coefficient it is the Nernst-Einstein value, D = 2 t (1 - t) k R T / (F^2 c), from the measured conductivity k and the transference number t of the published set: the coefficient of an ideal solution of fully dissociated ions. For the other two it is the constant of the published set. Each is put in place of the measured function, with the other three as measured, and the difference of the capacity is given in A.h and as a share of the capacity with the measured electrolyte. Two more values of the diffusion coefficient are run to say where the error of the first comes from.

| Temperature, K | Rate | Diffusion coefficient: Nernst-Einstein, ideal solution | Diffusion coefficient: Nernst-Einstein times the measured thermodynamic factor | Diffusion coefficient: function of the published set | Transference number: constant of the published set | Thermodynamic factor: 1 |
|---:|---:|---:|---:|---:|---:|---:|
| 298 | 1C | no usable discharge | -0.008 (-0.2 %) | -0.018 (-0.4 %) | +0.002 (+0.0 %) | +0.009 (+0.2 %) |
| 298 | 1.5C | -1.765 (-36.0 %) | -0.031 (-0.6 %) | -0.055 (-1.1 %) | +0.005 (+0.1 %) | +0.018 (+0.4 %) |
| 298 | 2C | -2.723 (-56.9 %) | -0.757 (-15.8 %) | -0.149 (-3.1 %) | +0.013 (+0.3 %) | +0.040 (+0.8 %) |
| 298 | 2.5C | -3.285 (-71.3 %) | -1.863 (-40.4 %) | -0.905 (-19.6 %) | +0.038 (+0.8 %) | +0.103 (+2.2 %) |
| 263 | 1C | -3.276 (-68.9 %) | -2.322 (-48.8 %) | +0.149 (+3.1 %) | +0.114 (+2.4 %) | +0.159 (+3.3 %) |
| 263 | 1.5C | -2.944 (-83.8 %) | -2.457 (-70.0 %) | +0.965 (+27.5 %) | +0.333 (+9.5 %) | +0.158 (+4.5 %) |
| 253 | 1C | -3.096 (-81.7 %) | -2.662 (-70.3 %) | +1.021 (+26.9 %) | +0.301 (+8.0 %) | +0.390 (+10.3 %) |
| 253 | 1.5C | -2.193 (-91.0 %) | -1.991 (-82.6 %) | +1.488 (+61.8 %) | +0.219 (+9.1 %) | +0.007 (+0.3 %) |

At 1 mol/L and 298 K the Nernst-Einstein value is 9.34e-11 m2/s, 3.1 times below the measured 2.89e-10. Multiplied by the measured thermodynamic factor it is 2.04e-10, 1.4 times below. The function of the published set gives 1.77e-10 at every temperature.

**BT9, the salt diffusion coefficient.** The reference is inside 1 % of the capacity under 0 of 8 conditions and inside 5 % of the capacity under 0 of 8 conditions. Its largest difference is -2.193 A.h (-91.0 %) at 253 K and 1.5C. At 298 K and 1C the cell model gave no usable discharge with this reference: the discharge did not end at the voltage limit, so there is no capacity to compare, and the condition is counted as outside. The reference is outside the tolerance under every condition, so the item does not end here.

**BT10, the cation transference number.** The reference is inside 1 % of the capacity under 4 of 8 conditions and inside 5 % of the capacity under 5 of 8 conditions. Its largest difference is +0.333 A.h (+9.5 %) at 263 K and 1.5C. The reference is not inside the tolerance under every condition, so the item does not end here; the conditions where it is inside are the ones where this parameter does not need a prediction.

**BT11, the thermodynamic factor.** The reference is inside 1 % of the capacity under 4 of 8 conditions and inside 5 % of the capacity under 7 of 8 conditions. Its largest difference is +0.390 A.h (+10.3 %) at 253 K and 1C. The reference is not inside the tolerance under every condition, so the item does not end here; the conditions where it is inside are the ones where this parameter does not need a prediction.

**The reference itself leaves the measured range under 5 of 8 conditions.** The study measured between 100 and 3000 mol/m3. With the measured electrolyte in place, the concentration somewhere in the cell goes outside that range at 298 K and 2.5C, 263 K and 1C, 263 K and 1.5C, 253 K and 1C, 253 K and 1.5C; the highest is 4673 mol/m3 at 263 K and 1C. Under 3 of these the electrolyte is exhausted somewhere in the cell (below 1 mol/m3), which is what ends the discharge early. There the fitted functions are read outside the measurements they were fitted to, so the capacity called measured is the capacity of an extrapolation.

In the colder cells the transference number and the thermodynamic factor called measured are the values at 293 K, as in the second reference, because the study calls its colder values of these two less precise. A tolerance of these two in the cold is therefore a tolerance around an assumed value.

**The reading of the curve, checked by drawing.** A tolerance is read from a curve of a few points with straight lines between them. At 298 K and 2.5C each parameter was drawn 100 times with the deviation tolerated at 5 %, and the cell was run once per draw. Each run is compared with the capacity the curve gives at the same drawn value.

| Parameter | Deviation drawn with | Largest difference between curve and run, A.h | 95 % interval of the runs, A.h | 95 % interval of the curve at the same draws, A.h | Draws whose run left the limit |
|---|---:|---:|---|---|---:|
| Salt diffusion coefficient | 0.098 | 0.019 | 4.502 to 4.668 | 4.484 to 4.666 | 2 % |
| Cation transference number | 0.064 | 0.004 | 4.478 to 4.685 | 4.475 to 4.684 | 2 % |
| Thermodynamic factor | 0.233 | 0.011 | 4.414 to 4.666 | 4.410 to 4.666 | 0 % |

The capacity with the measured electrolyte is 4.609 A.h, so the limit of 5 % is 0.230 A.h. The largest error of reading between points is 0.019 A.h, which is 8 % of that limit. About 2.5 % of the draws are expected to leave the limit, because the deviation is set by the nearer end of the range.

### How accurate the exchange-current densities and their activation energies have to be

This program does not predict the exchange-current density of either electrode (plan item BT12). The exchange-current density is the rate of the charge-transfer reaction at the surface of an electrode particle at equilibrium, per unit of area. This stage asks how accurate it has to be, in the same way as the stage above. The cell holds the measured electrolyte. The exchange-current density of one electrode at a time is multiplied by a factor over 17 points from 0.001 to 100, and the full model is run once per point. The tolerated range and the tolerated deviation are defined as above.

**The capacity may move by 1 %.**

| Temperature, K | Rate | Capacity with the published exchange-current densities, A.h | Negative electrode: tolerated factor | Tolerated deviation of its logarithm | Positive electrode: tolerated factor | Tolerated deviation of its logarithm |
|---:|---:|---:|---|---:|---|---:|
| 298 | 1C | 4.987 | 0.072 to > 100 | 1.343 | 0.044 to > 100 | 1.593 |
| 298 | 1.5C | 4.899 | 0.13 to > 100 | 1.029 | 0.11 to > 100 | 1.134 |
| 298 | 2C | 4.789 | 0.26 to 7.6 | 0.695 | 0.24 to > 100 | 0.725 |
| 298 | 2.5C | 4.609 | 0.39 to 3.3 | 0.476 | 0.39 to 3.2 | 0.476 |
| 263 | 1C | 4.755 | 0.46 to 2.4 | 0.397 | 0.45 to 2.9 | 0.409 |
| 263 | 1.5C | 3.512 | 0.48 to 2.9 | 0.375 | 0.49 to 2.3 | 0.364 |
| 253 | 1C | 3.788 | 0.51 to 2.1 | 0.346 | 0.51 to 2 | 0.341 |
| 253 | 1.5C | 2.409 | 0.37 to 6 | 0.503 | 0.38 to 5.6 | 0.500 |

**The capacity may move by 5 %.**

| Temperature, K | Rate | Capacity with the published exchange-current densities, A.h | Negative electrode: tolerated factor | Tolerated deviation of its logarithm | Positive electrode: tolerated factor | Tolerated deviation of its logarithm |
|---:|---:|---:|---|---:|---|---:|
| 298 | 1C | 4.987 | 0.01* to > 100 | 2.350 | < 0.001 to > 100 | >= 2.350 |
| 298 | 1.5C | 4.899 | 0.01* to > 100 | 2.350 | 0.0013 to > 100 | >= 2.350 |
| 298 | 2C | 4.789 | 0.02* to > 100 | 1.996 | 0.0067 to > 100 | >= 2.350 |
| 298 | 2.5C | 4.609 | 0.035 to > 100 | 1.712 | 0.035 to > 100 | 1.713 |
| 263 | 1C | 4.755 | 0.05* to > 100 | 1.528 | 0.031 to > 100 | 1.769 |
| 263 | 1.5C | 3.512 | 0.05* to > 100 | 1.528 | 0.048 to > 100 | 1.552 |
| 253 | 1C | 3.788 | 0.1* to > 100 | 1.175 | 0.036 to > 100 | 1.695 |
| 253 | 1.5C | 2.409 | 0.1* to > 100 | 1.175 | 0.032 to > 100 | 1.764 |

For scale: the parameter set of this benchmark states a spread of a factor of 10 either way for an exchange-current density. With a factor of 0.1 on one electrode the capacity changes by -3.6 to -0.7 % over the conditions and the two electrodes, and with a factor of 10 by +0.1 to +2.8 %.

An end written with * is not a point where the capacity left the limit. At the next factor the cell model did not start the discharge: its solver failed at the first step. The range is therefore at least that wide, and the deviation beside it is at least that large.

In the published set each exchange-current density follows an Arrhenius law. The activation energy is 35.0 kJ/mol for the negative electrode and 17.8 kJ/mol for the positive one, and the law equals 1 at 298.15 K. The cell model is run at one temperature. A shift of the activation energy is then the same as a factor on the exchange-current density at that temperature, so a tolerated factor is also a tolerated shift of the activation energy. A positive shift is a higher activation energy, which is a slower reaction in a cold cell. At 298 K the activation energy changes nothing, so the tables below hold the cold conditions only. The column *published law* is the factor that the published activation energy puts on the exchange-current density at that temperature.

**The capacity may move by 1 %: the tolerated shift of the activation energy.**

| Temperature, K | Rate | Negative electrode: published law | Tolerated shift, kJ/mol | Tolerated deviation, kJ/mol | Positive electrode: published law | Tolerated shift, kJ/mol | Tolerated deviation, kJ/mol |
|---:|---:|---:|---|---:|---:|---|---:|
| 263 | 1C | 0.153 | -16.7 to +14.5 | 7.4 | 0.385 | -19.6 to +14.9 | 7.6 |
| 263 | 1.5C | 0.153 | -20.1 to +13.7 | 7.0 | 0.385 | -15.6 to +13.3 | 6.8 |
| 253 | 1C | 0.081 | -10.5 to +9.4 | 4.8 | 0.279 | -9.7 to +9.3 | 4.8 |
| 253 | 1.5C | 0.081 | -25.0 to +13.7 | 7.0 | 0.279 | -24.0 to +13.7 | 7.0 |

**The capacity may move by 5 %: the tolerated shift of the activation energy.**

| Temperature, K | Rate | Negative electrode: published law | Tolerated shift, kJ/mol | Tolerated deviation, kJ/mol | Positive electrode: published law | Tolerated shift, kJ/mol | Tolerated deviation, kJ/mol |
|---:|---:|---:|---|---:|---:|---|---:|
| 263 | 1C | 0.153 | < -85.8 to +55.8* | 28.5 | 0.385 | < -85.8 to +64.6 | 33.0 |
| 263 | 1.5C | 0.153 | < -85.8 to +55.8* | 28.5 | 0.385 | < -85.8 to +56.7 | 28.9 |
| 253 | 1C | 0.081 | < -64.2 to +32.1* | 16.4 | 0.279 | < -64.2 to +46.3 | 23.6 |
| 253 | 1.5C | 0.081 | < -64.2 to +32.1* | 16.4 | 0.279 | < -64.2 to +48.2 | 24.6 |

**A stated activation energy in place of the published one.** The numbers are the difference of the capacity, in per cent of the capacity with the published activation energies. *Both* puts the same activation energy on both electrodes.

| Temperature, K | Rate | Electrode | 20 kJ/mol | 30 kJ/mol | 40 kJ/mol | 50 kJ/mol | 60 kJ/mol | 70 kJ/mol |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 263 | 1C | negative | +0.9 % | +0.3 % | -0.3 % | -1.0 % | -1.8 % | -2.5 % |
| 263 | 1C | positive | -0.1 % | -0.8 % | -1.5 % | -2.2 % | -3.0 % | -3.9 % |
| 263 | 1C | both | +0.8 % | -0.5 % | -1.9 % | -3.4 % | -5.2 % | -7.1 % |
| 263 | 1.5C | negative | +0.8 % | +0.3 % | -0.3 % | -1.1 % | -1.9 % | -2.8 % |
| 263 | 1.5C | positive | -0.2 % | -0.9 % | -1.7 % | -2.6 % | -3.5 % | -4.5 % |
| 263 | 1.5C | both | +0.7 % | -0.5 % | -2.1 % | -4.0 % | -6.1 % | -8.4 % |
| 253 | 1C | negative | +1.4 % | +0.5 % | -0.5 % | -1.6 % | -2.6 % | -3.7 % |
| 253 | 1C | positive | -0.2 % | -1.3 % | -2.4 % | -3.4 % | -4.5 % | -5.7 % |
| 253 | 1C | both | +1.1 % | -0.8 % | -2.9 % | -5.1 % | -7.7 % | -10.4 % |
| 253 | 1.5C | negative | +0.7 % | +0.3 % | -0.3 % | -1.1 % | -2.1 % | no usable discharge |
| 253 | 1.5C | positive | -0.1 % | -0.9 % | -1.8 % | -2.9 % | -4.2 % | -5.5 % |
| 253 | 1.5C | both | +0.6 % | -0.5 % | -2.3 % | -4.8 % | -7.8 % | no usable discharge |

### Which inputs of the cell the capacity depends on most

This stage asks which input limits the capacity of the cell under each of the eight conditions. The cell holds the measured electrolyte, as in the tolerance stage, and the full model is run once per change. One input at a time is changed. **Reading A** changes every input by the same amount: it is multiplied and divided by 2, and the two inputs that are shifted (the cation transference number and the open-circuit voltage of the positive electrode) are shifted by 0.05 up and down. **Reading B** changes the inputs that have a stated deviation by that deviation. The Bruggeman exponent describes how winding the pores of an electrode or the separator are; the published set assumes 1.5 for all three. A factor of 2 on it is large, so reading B is the fairer one for it. An input limits the capacity when it moves by more than 5 % of the base capacity. The cell model has no temperature dependence in the diffusion coefficients of the particles, so the cold slowdown inside the particles is not modelled, and the rows of the particle diffusion coefficient must not be read as evidence that the particles do not matter in a real cold cell.

**Reading A. The largest change of the capacity, in per cent of the base capacity.**

| Input | 298 K and 1C | 298 K and 1.5C | 298 K and 2C | 298 K and 2.5C | 263 K and 1C | 263 K and 1.5C | 253 K and 1C | 253 K and 1.5C | Conditions above 5 % (of 8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bruggeman exponent of the electrolyte, negative electrode | 56.9 | 73.7 | 82.3 | 87.0 | 85.8 | 88.6 | 96.1 | 97.7 | 8 |
| Bruggeman exponent of the electrolyte, positive electrode | 0.8 | 18.7 | 48.6 | 66.3 | 53.7 | 71.3 | 61.4 | 73.8 | 7 |
| salt diffusion coefficient of the electrolyte | 0.5 | 2.9 | 29.2 | 50.0 | 46.9 | 65.8 | 56.4 | 71.7 | 6 |
| Bruggeman exponent of the electrolyte, separator | 0.1 | 0.2 | 0.6 | 2.1 | 3.1 | 20.3 | 11.2 | 32.0 | 3 |
| diffusion coefficient in the particles, positive electrode | 0.5 | 6.6 | 15.3 | 21.3 | 2.2 | 8.0 | 2.7 | 9.3 | 5 |
| thermodynamic factor | 0.4 | 1.0 | 3.1 | 9.7 | 12.3 | 13.5 | 13.0 | 10.0 | 5 |
| conductivity of the electrolyte | 0.1 | 0.3 | 1.0 | 3.4 | 6.5 | 7.6 | 10.2 | 6.9 | 4 |
| cation transference number | 0.0 | 0.1 | 0.4 | 1.2 | 2.0 | 7.4 | 4.7 | 9.6 | 2 |
| open-circuit voltage, positive electrode | 2.7 | 2.7 | 2.6 | 2.3 | 1.8 | 1.7 | 1.3 | 2.2 | 0 |
| diffusion coefficient in the particles, negative electrode | 1.9 | 2.8 | 3.7 | 4.1 | 1.3 | 0.6 | 0.6 | 1.3 | 0 |
| exchange-current density, negative electrode | 0.2 | 0.3 | 0.5 | 0.7 | 0.9 | 0.9 | 1.0 | 0.7 | 0 |
| exchange-current density, positive electrode | 0.1 | 0.2 | 0.4 | 0.7 | 0.9 | 1.0 | 1.0 | 0.7 | 0 |

**Reading B. The largest change of the capacity at the stated deviation, in per cent of the base capacity.** The deviations are: salt diffusion coefficient of the electrolyte, BT9, 0.54 in the natural logarithm; thermodynamic factor, BT11, the simulated factor is 0.49 of the measured one; cation transference number, BT10, the median block error of 0.106; exchange-current density, negative electrode, BT12, 18 kJ/mol in the activation energy; exchange-current density, positive electrode, BT12, 18 kJ/mol in the activation energy; Bruggeman exponent of the electrolyte, negative electrode, MS9, 1.91 against 1.5 (the ratio of the positive electrode, assumed here); Bruggeman exponent of the electrolyte, positive electrode, MS9, 1.91 against 1.5; Bruggeman exponent of the electrolyte, separator, MS9, 1.91 against 1.5 (the ratio of the positive electrode, assumed here). The activation energy is a factor on the rate at one temperature, so it changes nothing at 298 K.

| Input | 298 K and 1C | 298 K and 1.5C | 298 K and 2C | 298 K and 2.5C | 263 K and 1C | 263 K and 1.5C | 253 K and 1C | 253 K and 1.5C | Conditions above 5 % (of 8) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| salt diffusion coefficient of the electrolyte | 0.3 | 1.2 | 13.4 | 36.2 | 34.3 | 53.9 | 44.8 | 60.3 | 6 |
| Bruggeman exponent of the electrolyte, negative electrode | 0.3 | 1.3 | 6.9 | 23.0 | 26.4 | 41.4 | 34.8 | 42.2 | 6 |
| thermodynamic factor | 0.4 | 1.0 | 3.3 | 10.2 | 12.7 | 14.0 | 13.5 | 10.5 | 5 |
| cation transference number | 0.1 | 0.3 | 0.9 | 3.7 | 5.1 | 15.6 | 10.1 | 20.8 | 4 |
| Bruggeman exponent of the electrolyte, positive electrode | 0.1 | 0.2 | 0.6 | 3.4 | 2.9 | 16.3 | 7.9 | 19.4 | 3 |
| Bruggeman exponent of the electrolyte, separator | 0.0 | 0.0 | 0.1 | 0.3 | 0.4 | 3.1 | 1.7 | 5.4 | 1 |
| exchange-current density, positive electrode | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 1.4 | 1.9 | 1.4 | 0 |
| exchange-current density, negative electrode | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 1.3 | 1.9 | 1.4 | 0 |

**263 K and 1.5C, capacity 3.512 A.h.** The change in A.h at the lower and the upper value of reading A:

| Input | Lower value | Upper value |
|---|---:|---:|
| salt diffusion coefficient of the electrolyte | -2.312 | +1.241 |
| thermodynamic factor | +0.171 | -0.473 |
| cation transference number | -0.255 | +0.260 |
| conductivity of the electrolyte | -0.268 | +0.102 |
| exchange-current density, negative electrode | -0.033 | +0.026 |
| exchange-current density, positive electrode | -0.034 | +0.030 |
| diffusion coefficient in the particles, negative electrode | -0.021 | +0.006 |
| diffusion coefficient in the particles, positive electrode | -0.280 | +0.129 |
| Bruggeman exponent of the electrolyte, negative electrode | +1.297 | -3.112 |
| Bruggeman exponent of the electrolyte, positive electrode | +0.459 | -2.502 |
| Bruggeman exponent of the electrolyte, separator | +0.121 | -0.715 |
| open-circuit voltage, positive electrode | +0.033 | -0.058 |

### The cell against measured discharges

Three LG M50 cells, the cell of the published set, were discharged at four rates. The data are the record https://zenodo.org/records/4032561. The surrounding air was at about 27 degrees Celsius, while the model is run at 298 K without heat, so the warmer the cell became, the less the comparison can show. The rule was fixed before the first run. A parameter set works at a rate when its capacity is within 5 % of the measured one and the root mean square of the difference of the voltages, at equal discharged capacity, is at most 80 mV. The voltage difference is the model minus the measurement, so a positive mean means that the model is above the cell.

| Rate | Measured capacity, A.h | The three cells, A.h | Highest cell temperature, degrees Celsius |
|---|---:|---|---:|
| C/10 | 4.998 | 4.998, 5.002, 4.993 | 29 |
| C/2 | 4.925 | 4.924, 4.924, 4.928 | 35 |
| 1C | 4.932 | 4.930, 4.935, 4.931 | 46 |
| 1.5C | 4.926 | 4.923, 4.932, 4.923 | 58 |

#### At C/10

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Works by the rule |
|---|---:|---:|---:|---:|---|
| the published set | 5.134 | +2.7 | 70 | +61 | yes |
| the measured electrolyte | 5.133 | +2.7 | 69 | +60 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.134 | +2.7 | 70 | +61 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.134 | +2.7 | 71 | +62 | yes |
| the published set with thermodynamic factor, BT11 | 5.133 | +2.7 | 69 | +59 | yes |
| the published set with cation transference number, BT10 | 5.134 | +2.7 | 71 | +62 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.134 | +2.7 | 70 | +60 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.520 | -29.6 | 123 | -9 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.8 | 427 | -386 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.134 | +2.7 | 71 | +61 | yes |
| and the Bruggeman exponent (MS9) | 5.134 | +2.7 | 70 | +61 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.520 | -29.6 | 123 | -10 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.9 | none | none | no |

#### At C/2

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Works by the rule |
|---|---:|---:|---:|---:|---|
| the published set | 5.069 | +2.9 | 68 | +59 | yes |
| the measured electrolyte | 5.066 | +2.9 | 59 | +49 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.069 | +2.9 | 67 | +58 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.069 | +2.9 | 70 | +61 | yes |
| the published set with thermodynamic factor, BT11 | 5.066 | +2.9 | 58 | +48 | yes |
| the published set with cation transference number, BT10 | 5.070 | +2.9 | 72 | +63 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.068 | +2.9 | 64 | +54 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.463 | -29.7 | 113 | -7 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 410 | -368 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.069 | +2.9 | 68 | +59 | yes |
| and the Bruggeman exponent (MS9) | 5.068 | +2.9 | 64 | +54 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.462 | -29.7 | 113 | -11 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | no |

#### At 1C

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Works by the rule |
|---|---:|---:|---:|---:|---|
| the published set | 4.991 | +1.2 | 51 | +47 | yes |
| the measured electrolyte | 4.987 | +1.1 | 35 | +31 | yes |
| the published set with conductivity of the electrolyte, BT5 | 4.991 | +1.2 | 50 | +46 | yes |
| the published set with salt diffusion coefficient, BT9 | 4.994 | +1.3 | 58 | +54 | yes |
| the published set with thermodynamic factor, BT11 | 4.985 | +1.1 | 31 | +26 | yes |
| the published set with cation transference number, BT10 | 4.994 | +1.2 | 57 | +54 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 4.988 | +1.1 | 41 | +36 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.395 | -31.2 | 107 | -6 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 381 | -334 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 4.991 | +1.2 | 49 | +46 | yes |
| and the Bruggeman exponent (MS9) | 4.987 | +1.1 | 38 | +34 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.392 | -31.2 | 107 | -18 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | no |

#### At 1.5C

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Works by the rule |
|---|---:|---:|---:|---:|---|
| the published set | 4.905 | -0.4 | 32 | +25 | yes |
| the measured electrolyte | 4.899 | -0.5 | 22 | +8 | yes |
| the published set with conductivity of the electrolyte, BT5 | 4.904 | -0.4 | 31 | +23 | yes |
| the published set with salt diffusion coefficient, BT9 | 4.908 | -0.4 | 40 | +34 | yes |
| the published set with thermodynamic factor, BT11 | 4.895 | -0.6 | 22 | +1 | yes |
| the published set with cation transference number, BT10 | 4.909 | -0.4 | 40 | +34 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 4.891 | -0.7 | 23 | -0 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.323 | -32.5 | 106 | -12 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 354 | -299 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 4.902 | -0.5 | 30 | +21 | yes |
| and the Bruggeman exponent (MS9) | 4.883 | -0.9 | 28 | -7 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.312 | -32.8 | 114 | -40 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | no |

### The same comparison with heat

The comparison above was run again with a lumped thermal model: the whole cell has one temperature, which rises with the heat that the cell makes and falls through a heat transfer coefficient of 10 W per square metre and kelvin, the value of the published set, which was not fitted. The air has the temperature of the chamber and the cell starts at its own measured temperature. The sets, the rates and the rule are those of the comparison without heat. In the published set the entropic change of the open-circuit voltage is zero and only the two exchange-current densities depend on the temperature, so the heat acts through the reaction rates. The electrolyte functions of the published set and the curves of this program do not depend on the temperature. The measured electrolyte does.

| Rate | Air, degrees Celsius | Cell at the start, degrees Celsius | Highest temperature of the measured cell, degrees Celsius | Highest temperature of the modelled cell, published set, degrees Celsius |
|---|---:|---:|---:|---:|
| C/10 | 26.7 | 26.6 | 29 | 27 |
| C/2 | 26.9 | 26.6 | 35 | 31 |
| 1C | 27.4 | 26.5 | 46 | 41 |
| 1.5C | 27.9 | 26.5 | 58 | 54 |

#### With heat at C/10

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without heat, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 5.134 | +2.7 | 71 | +62 | 70 | yes |
| the measured electrolyte | 5.134 | +2.7 | 70 | +61 | 69 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.134 | +2.7 | 71 | +62 | 70 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.134 | +2.7 | 72 | +63 | 71 | yes |
| the published set with thermodynamic factor, BT11 | 5.134 | +2.7 | 69 | +60 | 69 | yes |
| the published set with cation transference number, BT10 | 5.134 | +2.7 | 72 | +63 | 71 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.134 | +2.7 | 71 | +61 | 70 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.521 | -29.6 | 123 | -8 | 123 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.8 | 426 | -385 | 427 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.134 | +2.7 | 72 | +63 | 71 | yes |
| and the Bruggeman exponent (MS9) | 5.134 | +2.7 | 71 | +62 | 70 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.521 | -29.6 | 123 | -9 | 123 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.9 | none | none | none | no |

#### With heat at C/2

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without heat, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 5.072 | +3.0 | 76 | +67 | 68 | yes |
| the measured electrolyte | 5.072 | +3.0 | 72 | +63 | 59 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.072 | +3.0 | 76 | +67 | 67 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.073 | +3.0 | 78 | +70 | 70 | yes |
| the published set with thermodynamic factor, BT11 | 5.070 | +2.9 | 66 | +56 | 58 | yes |
| the published set with cation transference number, BT10 | 5.073 | +3.0 | 80 | +72 | 72 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.071 | +3.0 | 72 | +63 | 64 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.465 | -29.6 | 113 | +1 | 113 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 404 | -362 | 410 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.072 | +3.0 | 77 | +68 | 68 | yes |
| and the Bruggeman exponent (MS9) | 5.071 | +3.0 | 73 | +64 | 64 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.465 | -29.7 | 113 | -2 | 113 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | none | no |

#### With heat at 1C

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without heat, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 5.002 | +1.4 | 74 | +70 | 51 | yes |
| the measured electrolyte | 5.005 | +1.5 | 80 | +75 | 35 | no |
| the published set with conductivity of the electrolyte, BT5 | 5.003 | +1.4 | 77 | +73 | 50 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.004 | +1.5 | 81 | +77 | 58 | no |
| the published set with thermodynamic factor, BT11 | 4.997 | +1.3 | 54 | +50 | 31 | yes |
| the published set with cation transference number, BT10 | 5.004 | +1.5 | 80 | +76 | 57 | no |
| the published set with Bruggeman exponent, positive electrode, MS9 | 4.999 | +1.4 | 64 | +60 | 41 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.402 | -31.0 | 108 | +15 | 107 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 369 | -322 | 381 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.003 | +1.4 | 76 | +72 | 49 | yes |
| and the Bruggeman exponent (MS9) | 5.000 | +1.4 | 66 | +62 | 38 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.401 | -31.0 | 106 | +7 | 107 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | none | no |

#### With heat at 1.5C

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without heat, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 4.929 | +0.1 | 68 | +66 | 32 | yes |
| the measured electrolyte | 4.941 | +0.3 | 96 | +93 | 22 | no |
| the published set with conductivity of the electrolyte, BT5 | 4.932 | +0.1 | 75 | +72 | 31 | yes |
| the published set with salt diffusion coefficient, BT9 | 4.931 | +0.1 | 76 | +73 | 40 | yes |
| the published set with thermodynamic factor, BT11 | 4.922 | -0.1 | 44 | +42 | 22 | yes |
| the published set with cation transference number, BT10 | 4.932 | +0.1 | 76 | +73 | 40 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 4.919 | -0.1 | 47 | +43 | 23 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.337 | -32.3 | 106 | +23 | 106 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 337 | -283 | 354 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 4.931 | +0.1 | 71 | +69 | 30 | yes |
| and the Bruggeman exponent (MS9) | 4.920 | -0.1 | 50 | +46 | 28 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.332 | -32.4 | 103 | +5 | 114 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | none | no |

### The same comparison with heat and the temperature dependence of the measured electrolyte in the program's curves

The comparison with heat was run again. The three curves of the program that do not depend on the temperature (salt diffusion coefficient, thermodynamic factor and transference number) are multiplied by the ratio of the measured electrolyte at the temperature of the cell to the measured electrolyte at 298.15 K. The curves are unchanged at 298.15 K. The conductivity of the program has this dependence already. The temperature dependence is borrowed from the measurement: the simulated boxes are at one temperature. Everything else is as in the comparison with heat.

#### With heat and the temperature dependence at C/10

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without the dependence, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 5.134 | +2.7 | 71 | +62 | 71 | yes |
| the measured electrolyte | 5.134 | +2.7 | 70 | +61 | 70 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.134 | +2.7 | 71 | +62 | 71 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.134 | +2.7 | 72 | +63 | 72 | yes |
| the published set with thermodynamic factor, BT11 | 5.134 | +2.7 | 69 | +60 | 69 | yes |
| the published set with cation transference number, BT10 | 5.135 | +2.7 | 72 | +64 | 72 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.134 | +2.7 | 71 | +61 | 71 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.521 | -29.6 | 123 | -8 | 123 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.8 | 426 | -385 | 426 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.134 | +2.7 | 72 | +63 | 72 | yes |
| and the Bruggeman exponent (MS9) | 5.134 | +2.7 | 71 | +62 | 71 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.521 | -29.6 | 123 | -8 | 123 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.9 | none | none | none | no |

#### With heat and the temperature dependence at C/2

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without the dependence, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 5.072 | +3.0 | 76 | +67 | 76 | yes |
| the measured electrolyte | 5.072 | +3.0 | 72 | +63 | 72 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.072 | +3.0 | 76 | +67 | 76 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.073 | +3.0 | 79 | +71 | 78 | yes |
| the published set with thermodynamic factor, BT11 | 5.069 | +2.9 | 65 | +55 | 66 | yes |
| the published set with cation transference number, BT10 | 5.074 | +3.0 | 83 | +75 | 80 | no |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.071 | +3.0 | 72 | +63 | 72 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.465 | -29.6 | 113 | +1 | 113 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 404 | -362 | 404 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.074 | +3.0 | 81 | +73 | 77 | no |
| and the Bruggeman exponent (MS9) | 5.073 | +3.0 | 78 | +70 | 73 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.466 | -29.6 | 113 | +4 | 113 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | none | no |

#### With heat and the temperature dependence at 1C

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without the dependence, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 5.002 | +1.4 | 74 | +70 | 74 | yes |
| the measured electrolyte | 5.005 | +1.5 | 80 | +75 | 80 | no |
| the published set with conductivity of the electrolyte, BT5 | 5.003 | +1.4 | 77 | +73 | 77 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.006 | +1.5 | 87 | +83 | 81 | no |
| the published set with thermodynamic factor, BT11 | 4.995 | +1.3 | 48 | +44 | 54 | yes |
| the published set with cation transference number, BT10 | 5.008 | +1.5 | 94 | +90 | 80 | no |
| the published set with Bruggeman exponent, positive electrode, MS9 | 4.999 | +1.4 | 64 | +60 | 64 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.402 | -31.0 | 108 | +15 | 108 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 369 | -322 | 369 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.009 | +1.6 | 96 | +92 | 76 | no |
| and the Bruggeman exponent (MS9) | 5.007 | +1.5 | 92 | +87 | 66 | no |
| and the shift of the open-circuit voltage (BT3) | 3.406 | -30.9 | 112 | +29 | 106 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | none | no |

#### With heat and the temperature dependence at 1.5C

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Voltage difference, mean, mV | Voltage difference without the dependence, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---:|---:|---|
| the published set | 4.929 | +0.1 | 68 | +66 | 68 | yes |
| the measured electrolyte | 4.941 | +0.3 | 96 | +93 | 96 | no |
| the published set with conductivity of the electrolyte, BT5 | 4.932 | +0.1 | 75 | +72 | 75 | yes |
| the published set with salt diffusion coefficient, BT9 | 4.941 | +0.3 | 99 | +96 | 76 | no |
| the published set with thermodynamic factor, BT11 | 4.914 | -0.2 | 31 | +27 | 44 | yes |
| the published set with cation transference number, BT10 | 4.944 | +0.4 | 108 | +105 | 76 | no |
| the published set with Bruggeman exponent, positive electrode, MS9 | 4.919 | -0.1 | 47 | +43 | 47 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.337 | -32.3 | 106 | +23 | 106 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 337 | -283 | 337 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 4.946 | +0.4 | 117 | +114 | 71 | no |
| and the Bruggeman exponent (MS9) | 4.945 | +0.4 | 111 | +107 | 50 | no |
| and the shift of the open-circuit voltage (BT3) | 3.348 | -32.0 | 121 | +59 | 103 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | none | none | no |

### The measured curve of the open-circuit voltage in place of the shift

The program's shift of the open-circuit voltage of the positive electrode (item BT3) is replaced by the measured curve: the curve of the published set, which its authors measured in half cells. The record of the discharges holds no half-cell data. The same rule applies as before. Each rate is run at 298 K without heat and with the heat of the heat stage. The last row of each table keeps the shift, for comparison.

#### At C/10, at 298 K

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 5.134 | +2.7 | 70 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 5.134 | +2.7 | 70 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.8 | 428 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.9 | none | no |

#### At C/10, with heat

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 5.134 | +2.7 | 71 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 5.134 | +2.7 | 71 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.8 | 427 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.9 | none | no |

#### At C/2, at 298 K

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 5.069 | +2.9 | 68 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 5.068 | +2.9 | 64 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.6 | 414 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.8 | none | no |

#### At C/2, with heat

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 5.072 | +3.0 | 76 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 5.071 | +3.0 | 73 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.6 | 407 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.8 | none | no |

#### At 1C, at 298 K

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 4.991 | +1.2 | 51 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 4.987 | +1.1 | 38 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.6 | 390 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.8 | none | no |

#### At 1C, with heat

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 5.002 | +1.4 | 74 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 5.000 | +1.4 | 66 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.6 | 376 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.8 | none | no |

#### At 1.5C, at 298 K

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 4.905 | -0.4 | 32 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 4.883 | -0.9 | 28 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.6 | 372 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.8 | none | no |

#### At 1.5C, with heat

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set, with the measured curve of the open-circuit voltage | 4.929 | +0.1 | 68 | yes |
| the program's electrolyte and Bruggeman exponent, with the measured curve | 4.920 | -0.1 | 50 | yes |
| and the diffusion coefficient in the particles (BT7): every input but the voltage, with the measured curve | 0.611 | -87.6 | 352 | no |
| for comparison: every input, with the shift of the open-circuit voltage (BT3) | 0.453 | -90.8 | none | no |

### The heat transfer coefficient fitted to the temperature of the cell

The heat stage used the coefficient of the published set, 10 W/m2/K, which was not fitted. Here it is fitted, on the grid below, to the highest temperature of the three measured cells at the four rates, with the published parameter set. The voltage is not part of the fit. The coefficient with the smallest sum of squared differences is 9 W/m2/K.

| Heat transfer coefficient, W/m2/K | Sum of squared differences, kelvin squared | Highest temperature at C/10, model, degrees Celsius | Highest temperature at C/2, model, degrees Celsius | Highest temperature at 1C, model, degrees Celsius | Highest temperature at 1.5C, model, degrees Celsius |
|---|---:|---:|---:|---:|---:|
| measured | 0 | 28.3 | 34.3 | 43.7 | 55.0 |
| 2 | 1011.3 | 27.9 | 41.3 | 60.6 | 81.0 |
| 3 | 576.7 | 27.5 | 38.2 | 55.8 | 75.4 |
| 4 | 319.6 | 27.4 | 36.1 | 52.1 | 70.7 |
| 5 | 167.7 | 27.3 | 34.7 | 49.2 | 66.7 |
| 6 | 80.8 | 27.2 | 33.7 | 46.8 | 63.4 |
| 7 | 34.6 | 27.1 | 32.9 | 44.9 | 60.5 |
| 8 | 14.6 | 27.1 | 32.3 | 43.3 | 58.0 |
| 9 | 11.5 | 27.0 | 31.8 | 42.0 | 55.9 |
| 10 | 19.2 | 27.0 | 31.4 | 40.9 | 54.0 |

The comparison with heat, run again with the fitted coefficient:

#### At C/10, with the fitted coefficient

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set | 5.134 | +2.7 | 71 | yes |
| the measured electrolyte | 5.134 | +2.7 | 70 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.134 | +2.7 | 71 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.134 | +2.7 | 72 | yes |
| the published set with thermodynamic factor, BT11 | 5.134 | +2.7 | 69 | yes |
| the published set with cation transference number, BT10 | 5.134 | +2.7 | 72 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.134 | +2.7 | 71 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.521 | -29.6 | 123 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.8 | 426 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.134 | +2.7 | 72 | yes |
| and the Bruggeman exponent (MS9) | 5.134 | +2.7 | 71 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.521 | -29.6 | 123 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.9 | none | no |

#### At C/2, with the fitted coefficient

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set | 5.072 | +3.0 | 76 | yes |
| the measured electrolyte | 5.072 | +3.0 | 73 | yes |
| the published set with conductivity of the electrolyte, BT5 | 5.073 | +3.0 | 76 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.073 | +3.0 | 78 | yes |
| the published set with thermodynamic factor, BT11 | 5.070 | +2.9 | 66 | yes |
| the published set with cation transference number, BT10 | 5.073 | +3.0 | 80 | no |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.071 | +3.0 | 72 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.465 | -29.6 | 113 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 404 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.073 | +3.0 | 77 | yes |
| and the Bruggeman exponent (MS9) | 5.072 | +3.0 | 74 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.465 | -29.7 | 113 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | no |

#### At 1C, with the fitted coefficient

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set | 5.003 | +1.4 | 75 | yes |
| the measured electrolyte | 5.005 | +1.5 | 82 | no |
| the published set with conductivity of the electrolyte, BT5 | 5.004 | +1.5 | 78 | yes |
| the published set with salt diffusion coefficient, BT9 | 5.004 | +1.5 | 82 | no |
| the published set with thermodynamic factor, BT11 | 4.998 | +1.3 | 56 | yes |
| the published set with cation transference number, BT10 | 5.004 | +1.5 | 81 | no |
| the published set with Bruggeman exponent, positive electrode, MS9 | 5.000 | +1.4 | 66 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.402 | -31.0 | 108 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 369 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 5.004 | +1.5 | 78 | yes |
| and the Bruggeman exponent (MS9) | 5.001 | +1.4 | 68 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.401 | -31.0 | 106 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | no |

#### At 1.5C, with the fitted coefficient

| Parameter set | Capacity, A.h | Difference to the measured capacity, % | Voltage difference, root mean square, mV | Works by the rule |
|---|---:|---:|---:|---|
| the published set | 4.930 | +0.1 | 70 | yes |
| the measured electrolyte | 4.942 | +0.3 | 99 | no |
| the published set with conductivity of the electrolyte, BT5 | 4.933 | +0.2 | 77 | yes |
| the published set with salt diffusion coefficient, BT9 | 4.932 | +0.1 | 78 | yes |
| the published set with thermodynamic factor, BT11 | 4.924 | -0.0 | 46 | yes |
| the published set with cation transference number, BT10 | 4.933 | +0.1 | 77 | yes |
| the published set with Bruggeman exponent, positive electrode, MS9 | 4.920 | -0.1 | 48 | yes |
| the published set with shift of the open-circuit voltage, positive electrode, BT3 | 3.338 | -32.2 | 106 | no |
| the published set with diffusion coefficient in the particles, positive electrode, BT7 | 0.611 | -87.6 | 337 | no |
| the program's electrolyte (BT5, BT9, BT10, BT11) | 4.932 | +0.1 | 73 | yes |
| and the Bruggeman exponent (MS9) | 4.921 | -0.1 | 51 | yes |
| and the shift of the open-circuit voltage (BT3) | 3.333 | -32.3 | 103 | no |
| and the diffusion coefficient in the particles (BT7): all inputs | 0.453 | -90.8 | none | no |

## What the gate asked, and what came out

**The first part is not met.** The interval holds the published curve for 4 of 5 parameters, and the gate asks for every parameter whose deviation means what it says. It fails for Positive electrode Bruggeman coefficient (electrolyte), whose deviation is calibrated (z rms 1.04). The interval misses by 6.43e-04 A.h, because the structures this channel was fitted on are more tortuous than the exponent of 1.5 the authors of the cell fitted; the channel says so itself, since its structures are generated and it is marked as outside what the model was fitted on.

**The second part is not met either.** The ranking does not put the solid diffusion coefficient and the exchange current ahead of the voltage curve, under either reading, for the reason given above: this program's deviation on a voltage is about a volt.

**What carries over is the interface.** The writer, the sampler and the report the item describes are built: the deviation is carried through the conversions into the units a cell model reads, and the report says which parameter's deviation moves the capacity most. The tolerance rule says the useful thing: for the diffusion coefficient no deviation is small enough, because the error is a bias; and the electrolyte conductivity, the one channel predicted for the cell's own material under its own conditions, agrees with the published parameter set to 1.3 %.

## What every channel measured

**Positive particle diffusivity [m2.s-1]** (diffusion coefficient, 385.2 s). The forest on the invariant field, fitted on the 1652 density-functional barriers of nebDFT2k (plan item BT7), read as the percolation barrier of the hop network of LiNiO2 (mp-2348641) in 2 directions.
The forest predicts the 1652 training barriers to 0.228 eV with whole structures held out, its deviation has z rms 1.07 and holds 96 % of them inside two standard deviations. LiNiO2 (mp-2348641) has 24 lithium hops, 24 of them distinct, and its network percolates in 2 of three directions, which is the two-dimensional diffusion a layered oxide is known for.
*The attempt frequency is 1e+13 per second and the hop length 2.89 angstrom, neither of them predicted; the cathode of the cell is a nickel-manganese-cobalt oxide and the structure used is the ordered layered nickel oxide, which is the closest the public set holds.*

**Positive electrode OCP [V]** (open-circuit voltage, 2.8 s). The kernel model on the composition of 303 insertion pairs reconstructed from public formation energies (plan item BT3), with the frameworks held out.
Mean absolute error 0.555 V against 1.203 for predicting the mean; the deviation has z rms 0.98 and holds 95 % of the activities inside two standard deviations, where 95 % is expected.
*The shift is the model's own error on the layered nickel oxide, which is the closest material to the cell's cathode that the set holds; the ladder reconstructs 3.47 V and the model on the composition 4.08 V, against 3.80 V published.*

**Electrolyte conductivity [S.m-1]** (electrolyte conductivity, 0.9 s). The kernel model on the composition of 62 measured conductivities of CALiSol-23 (plan item BT5), with the solvent mixture of this electrolyte held out.
Mean absolute error 0.069 on the base-ten logarithmic scale against 0.146 for predicting the mean; the deviation has z rms 1.01 and holds 95 % of the activities inside two standard deviations, where 95 % is expected.
*The cell model holds the conductivity as a function of concentration and temperature, so a prediction of one condition can only be a factor on it; the condition is EC0.30+EMC0.70 at 1.11 mol/kg against the one mole per litre the cell model starts from.*

**Positive electrode Bruggeman coefficient (electrolyte)** (electrode tortuosity, 45.4 s). The kernel on the radial autocorrelation of a two-phase field, fitted on 200 generated structures with their effective conductivity solved on the grid (the microstructure pilot).
Mean absolute error 0.135 on the natural logarithm of the conductivity ratio against 0.296 for predicting the mean; the deviation has z rms 1.04 and holds 96 % of the activities inside two standard deviations, where 95 % is expected.
*The structures are generated and not measured, so what this channel gives is the deviation such a model has, not the exponent of this cell's electrode; the training structures cover the porosity of the cell, as a model fitted for one cell would, and the structures read off are held out; the solid phase carries 0.001 of the conductivity of the electrolyte in the pores.*

**Positive electrode exchange-current density [A.m-2]** (exchange current, 0.0 s). Not predicted by this program: a stated spread.
*A 95 % interval of a factor of 10, which is the order the published values for one electrode material differ by; it is here because the ranking of the parameters needs every parameter in it.*


# An all-solid-state cell as the target of the cell-model scheme (plan item MS9)

Written by `benchmarks/run_cellmodel_solid.py`. The cell is lithium metal | solid electrolyte | positive electrode with solid electrolyte in its pores, run with the Doyle-Fuller-Newman model of PyBaMM. A solid electrolyte is a single-ion conductor, so the cation transference number is 1 and the conductivity is the only transport parameter of the electrolyte that the cell reads.

**The cell is constructed, not measured.** The positive electrode is the one of the published set Chen2020 (75.6 micrometres thick, 66.5 % active material and 33.5 % solid electrolyte by volume, Bruggeman exponent 1.5). The layer of solid electrolyte between the electrodes is dense and 30 micrometres thick, an assumed design value. The one-hour rate (1C) is 4.87 mA/cm2. Until the last section the cell has no resistance at the interfaces of the solid electrolyte beyond the exchange-current densities. It has no loss of contact and no lithium filaments anywhere. No published discharge belongs to it.

## The expectations, written before the first run

| No. | Expectation | Held | Found |
|---:|---|---|---|
| 1 | The lithium concentration in the electrolyte is one value, and the salt diffusion coefficient and the thermodynamic factor change nothing. | yes | largest relative range 7.9e-10; largest change of the capacity 2.7e-10 A.h |
| 2 | At 0.1C the three cells give the same capacity to 1 %. | yes | they differ by 0.00 % |
| 3 | At 1C the sulfide cell is within 1 % of the cell that conducts 100 times better; at 2C each oxide cell loses more than 5 % against it. | no | the sulfide cell is 0.00 % away; the oxide cells lose 0.0 % and 0.0 % |
| 4 | In reading A at 2C the conductivity or the Bruggeman exponent is the largest input for the two oxide cells, and the diffusion coefficient in the particles is the largest for the sulfide cell. | no | LLZO:Ta cubic: Bruggeman exponent of the solid electrolyte in the positive electrode; LLTO tetragonal: diffusion coefficient in the particles of the positive electrode; LGPS: diffusion coefficient in the particles of the positive electrode |
| 5 | The interval of MS8 holds the capacity of the measured conductivity for 3 of 3 cells and its lower end gives no discharge for 3 of 3; the point of MS8 gives no discharge for the two oxides and a capacity within 5 % for the sulfide. | yes | holds 3 of 3; no discharge at the lower end for 3 of 3; the point gives 0.000 of 5.442 A.h, 0.000 of 5.442 A.h, 5.442 of 5.442 A.h |
| 6 | At 1C the conductivity of each oxide may be too low by less than one decade before the capacity changes by 5 %. | yes | 0.76 decades and 0.80 decades |

## The cells at their measured conductivities

Discharge capacity in A.h at 298 K. The three solid-state cells differ only in the conductivity of the electrolyte.

| Electrolyte | Conductivity, S/m | 0.1C | 0.5C | 1C | 2C |
|---|---:|---:|---:|---:|---:|
| LLZO:Ta cubic | 0.084 | 6.009 | 5.757 | 5.442 | 4.816 |
| LLTO tetragonal | 0.1 | 6.009 | 5.757 | 5.442 | 4.816 |
| LGPS | 1.2 | 6.009 | 5.757 | 5.442 | 4.817 |
| a conductor 100 times better than the best | 1.2e+02 | 6.009 | 5.757 | 5.442 | 4.817 |
| the liquid electrolyte of Chen2020, with its own separator | function of the concentration | 6.009 | 5.757 | 5.442 | 4.817 |

The measured conductivities are those of plan item MS8: LLZO:Ta cubic, total (bulk and grain boundary not separated); LLTO tetragonal, not stated in the abstract; LGPS, total.

## Which inputs the capacity depends on most

One input at a time is changed. **Reading A** multiplies and divides every input by 2; the open-circuit voltage is shifted by 0.05 V up and down. The numbers are the largest change of the capacity, in per cent of the capacity of the unchanged cell. An input limits the cell above 5 %.

**LLZO:Ta cubic, 0.084 S/m. Reading A.**

| Input | 0.1C | 0.5C | 1C | 2C |
|---|---:|---:|---:|---:|
| open-circuit voltage, positive electrode | 9.7 | 10.1 | 10.7 | 12.0 |
| diffusion coefficient in the particles of the positive electrode | 1.0 | 5.5 | 11.5 | 22.5 |
| Bruggeman exponent of the solid electrolyte in the positive electrode | 0.0 | 0.0 | 0.5 | 30.8 |
| conductivity of the solid electrolyte | 0.0 | 0.0 | 0.0 | 0.0 |
| exchange-current density, positive electrode | 0.0 | 0.0 | 0.0 | 0.0 |
| thickness of the solid-electrolyte layer | 0.0 | 0.0 | 0.0 | 0.0 |
| exchange-current density, lithium metal | 0.0 | 0.0 | 0.0 | 0.0 |
| electronic conductivity of the positive electrode | 0.0 | 0.0 | 0.0 | 0.0 |

**LLTO tetragonal, 0.1 S/m. Reading A.**

| Input | 0.1C | 0.5C | 1C | 2C |
|---|---:|---:|---:|---:|
| open-circuit voltage, positive electrode | 9.7 | 10.1 | 10.7 | 12.0 |
| diffusion coefficient in the particles of the positive electrode | 1.0 | 5.5 | 11.5 | 22.5 |
| Bruggeman exponent of the solid electrolyte in the positive electrode | 0.0 | 0.0 | 0.0 | 19.6 |
| conductivity of the solid electrolyte | 0.0 | 0.0 | 0.0 | 0.0 |
| exchange-current density, positive electrode | 0.0 | 0.0 | 0.0 | 0.0 |
| thickness of the solid-electrolyte layer | 0.0 | 0.0 | 0.0 | 0.0 |
| exchange-current density, lithium metal | 0.0 | 0.0 | 0.0 | 0.0 |
| electronic conductivity of the positive electrode | 0.0 | 0.0 | 0.0 | 0.0 |

**LGPS, 1.2 S/m. Reading A.**

| Input | 0.1C | 0.5C | 1C | 2C |
|---|---:|---:|---:|---:|
| open-circuit voltage, positive electrode | 9.7 | 10.1 | 10.7 | 12.0 |
| diffusion coefficient in the particles of the positive electrode | 1.0 | 5.5 | 11.5 | 22.5 |
| exchange-current density, positive electrode | 0.0 | 0.0 | 0.0 | 0.0 |
| Bruggeman exponent of the solid electrolyte in the positive electrode | 0.0 | 0.0 | 0.0 | 0.0 |
| exchange-current density, lithium metal | 0.0 | 0.0 | 0.0 | 0.0 |
| electronic conductivity of the positive electrode | 0.0 | 0.0 | 0.0 | 0.0 |
| conductivity of the solid electrolyte | 0.0 | 0.0 | 0.0 | 0.0 |
| thickness of the solid-electrolyte layer | 0.0 | 0.0 | 0.0 | 0.0 |

**Reading B** changes an input by its stated deviation, in both directions: conductivity of the solid electrolyte: MS8, the distance of the mean of the other measured conductivities; Bruggeman exponent of the solid electrolyte in the positive electrode: MS9, 1.91 against 1.5; exchange-current density, positive electrode: MS9, a stated spread of a factor of 10; exchange-current density, lithium metal: the same factor of 10, assumed here. The numbers are again the largest change in per cent; 100 means that the cell delivers nothing.

| Electrolyte | Rate | conductivity of the solid electrolyte | Bruggeman exponent of the solid electrolyte in the positive electrode | exchange-current density, positive electrode | exchange-current density, lithium metal |
|---|---:|---:|---:|---:|---:|
| LLZO:Ta cubic | 0.1C | 0.0 | 0.0 | 0.0 | 0.0 |
| LLZO:Ta cubic | 0.5C | 0.0 | 0.0 | 0.0 | 0.0 |
| LLZO:Ta cubic | 1C | 0.0 | 0.0 | 0.0 | 0.0 |
| LLZO:Ta cubic | 2C | 22.9 | 0.0 | 0.0 | 0.0 |
| LLTO tetragonal | 0.1C | 0.0 | 0.0 | 0.0 | 0.0 |
| LLTO tetragonal | 0.5C | 0.0 | 0.0 | 0.0 | 0.0 |
| LLTO tetragonal | 1C | 0.0 | 0.0 | 0.0 | 0.0 |
| LLTO tetragonal | 2C | 1.6 | 0.0 | 0.0 | 0.0 |
| LGPS | 0.1C | 0.0 | 0.0 | 0.0 | 0.0 |
| LGPS | 0.5C | 0.0 | 0.0 | 0.0 | 0.0 |
| LGPS | 1C | 0.0 | 0.0 | 0.0 | 0.0 |
| LGPS | 2C | 0.0 | 0.0 | 0.0 | 0.0 |

## The conductivity that is predicted, and the one that the cell needs

Capacity in A.h at 1C when the conductivity of the solid electrolyte is not the measured one but a predicted one. The prediction of MS8 comes from hop barriers that a random forest predicts, through a hop network; its interval is the 95 % interval of the draws. The bond-valence landscape and the mean of the other measured conductivities are the two simpler values of MS8.

| Electrolyte | Measured | Point of MS8 | Lower end of the interval | Upper end | Interval holds the measured cell | Bond-valence landscape | Mean of the others |
|---|---:|---:|---:|---:|---|---:|---:|
| LLZO:Ta cubic | 5.442 | no discharge | no discharge | 5.442 | yes | 5.442 | 5.442 |
| LLTO tetragonal | 5.442 | no discharge | no discharge | 5.442 | yes | no discharge | 5.442 |
| LGPS | 5.442 | 5.442 | no discharge | 5.442 | yes | no discharge | 5.442 |

The conductivities behind these columns, in S/m:

| Electrolyte | Measured | Point of MS8 | Interval of MS8 | Bond-valence landscape | Mean of the others |
|---|---:|---:|---:|---:|---:|
| LLZO:Ta cubic | 0.084 | 6.2e-13 | 8.3e-24 to 63 | 0.18 | 0.35 |
| LLTO tetragonal | 0.1 | 1.5e-08 | 1.4e-20 to 2.6e+04 | 3.7e-10 | 0.32 |
| LGPS | 1.2 | 0.82 | 0.00026 to 5.4e+04 | 0.00015 | 0.092 |

**How far the conductivity may be from the measured value** before the capacity changes by 5 %, in decades (powers of ten) below the measured value. A larger conductivity never changes the capacity by that much, so the upper side is open in every row.

| Electrolyte | 0.1C | 0.5C | 1C | 2C |
|---|---:|---:|---:|---:|
| LLZO:Ta cubic | 1.72 | 1.03 | 0.76 | 0.42 |
| LLTO tetragonal | 1.79 | 1.07 | 0.80 | 0.53 |
| LGPS | 2.83 | 2.15 | 1.84 | 1.56 |

For comparison, the width of the 95 % interval of the conductivity that MS8 predicts, against the standard deviation of the predicted hop barrier: 0.503 eV gives 20.2 decades; 0.251 eV gives 10.7 decades; 0.126 eV gives 5.8 decades; 0.050 eV gives 2.6 decades; 0.025 eV gives 1.6 decades. The attempt frequency alone gives 1.0 decades. An interval that is symmetric in the logarithm fits inside the tolerance when its width is at most twice the number in the table above.

The standard deviation of the barrier that this asks for at 1C: LLZO:Ta cubic: below 0.025 eV, the smallest value that MS8 tried (a width of 1.52 decades is asked for); LLTO tetragonal: below 0.025 eV, the smallest value that MS8 tried (a width of 1.60 decades is asked for); LGPS: 0.075 eV.

## The parameters of the positive electrode, drawn from their deviations

The parameters of MS9 that belong to the positive electrode, each drawn 100 times from its deviation with the others unchanged, at 1C. The interval is the 95 % interval of the capacity. A draw with no discharge counts with a capacity of zero. A draw that the cell model refuses is left out of the interval. The share is the share of the variance of the capacity among these four parameters. Where the interval does not hold the unchanged cell, the distance of the unchanged cell from the interval is given.

A shift of the voltage curve changes how much lithium the positive electrode holds when the cell is fully charged, because the cell is charged to the same voltage limit. A curve shifted up by a volt leaves the electrode full, so nothing can be discharged. A curve shifted down leaves it emptier than the published curve does, so the cell delivers more than the unchanged cell; this is outside the range in which the curve was measured. A curve shifted down by about two volts gives less than no lithium, and the cell model refuses it.

| Electrolyte | Parameter | Predicted | Capacity of the unchanged cell, A.h | Capacity at the predicted value | Interval | Holds the unchanged cell | Draws with no discharge, % | Draws the cell model refused, % | Draws that failed in the solver, % | Share of the variance, % |
|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| LLZO:Ta cubic | Positive particle diffusivity [m2.s-1] | yes | 5.442 | 0.577 | 0.577 to 6.054 | yes | 0 | 0 | 0 | 21.8 |
| LLZO:Ta cubic | Positive electrode OCP [V] | yes | 5.442 | 3.434 | 0.000 to 7.984 | yes | 33 | 2 | 0 | 78.2 |
| LLZO:Ta cubic | Positive electrode Bruggeman coefficient (electrolyte) | yes | 5.442 | 5.442 | 5.442 to 5.442 | no, by 3.8e-05 A.h | 0 | 0 | 0 | 0.0 |
| LLZO:Ta cubic | Positive electrode exchange-current density [A.m-2] | no | 5.442 | 5.442 | 5.442 to 5.442 | yes | 0 | 0 | 0 | 0.0 |
| LLTO tetragonal | Positive particle diffusivity [m2.s-1] | yes | 5.442 | 0.577 | 0.577 to 6.054 | yes | 0 | 0 | 0 | 21.6 |
| LLTO tetragonal | Positive electrode OCP [V] | yes | 5.442 | 3.434 | 0.000 to 8.014 | yes | 33 | 2 | 0 | 78.4 |
| LLTO tetragonal | Positive electrode Bruggeman coefficient (electrolyte) | yes | 5.442 | 5.442 | 5.442 to 5.442 | no, by 3.0e-05 A.h | 0 | 0 | 0 | 0.0 |
| LLTO tetragonal | Positive electrode exchange-current density [A.m-2] | no | 5.442 | 5.442 | 5.442 to 5.442 | yes | 0 | 0 | 0 | 0.0 |
| LGPS | Positive particle diffusivity [m2.s-1] | yes | 5.442 | 0.577 | 0.577 to 6.054 | yes | 0 | 0 | 0 | 20.7 |
| LGPS | Positive electrode OCP [V] | yes | 5.442 | 3.434 | 0.000 to 8.088 | yes | 33 | 2 | 0 | 79.3 |
| LGPS | Positive electrode Bruggeman coefficient (electrolyte) | yes | 5.442 | 5.442 | 5.442 to 5.442 | no, by 1.8e-06 A.h | 0 | 0 | 0 | 0.0 |
| LGPS | Positive electrode exchange-current density [A.m-2] | no | 5.442 | 5.442 | 5.442 to 5.442 | yes | 0 | 0 | 0 | 0.0 |

## A resistance at each interface of the solid electrolyte

The cells above have no resistance at the interfaces of the solid electrolyte. This stage adds one, at one interface at a time. Both are area-specific resistances in ohm cm2: the voltage lost at the interface per unit of current density through it. At the **lithium metal** the interface is flat, so its area is the area of the cell and the resistance acts in series with the whole cell. At the **particles** of the positive electrode the resistance is a layer on the particle surface, which is 28.9 times the area of the cell. Both resistances are constant: they do not grow with time. The values are scanned from 1 to 3000 ohm cm2. They are not measured values of these three electrolytes and not predictions.

A resistance in series lowers the voltage of the cell and hardly changes the charge it delivers until the voltage limit is reached early. The capacity is therefore the wrong quantity to judge it by, and this stage also reports the energy of the discharge.

These six expectations were written after a first trial of the model at 1C and before the stage was run.

| No. | Expectation | Held | Found |
|---:|---|---|---|
| 1 | A resistance of 1e-12 ohm m2 at either interface changes neither the capacity nor the energy: switching the resistance on changes nothing by itself. | no | largest change 6.4e-06 (A.h or W.h) |
| 2 | At the lithium metal, up to 100 ohm cm2, the mean voltage falls by the current density times the resistance, to 2 mV. | yes | largest difference 0.23 mV over 57 runs |
| 3 | At the particles, up to 1000 ohm cm2, the mean voltage falls by the current density times the resistance divided by the ratio of the particle surface to the cell area, to 20 %. | yes | largest relative difference 3.3 % over 84 runs; the ratio is 28.9 |
| 4 | At 1C a resistance of 100 ohm cm2 at the lithium metal loses more than 5 % of the energy and less than 5 % of the capacity, and 1000 ohm cm2 gives no discharge. | yes | energy lost 13.1 to 13.4 %, capacity lost 0.02 to 0.03 %, no discharge at 1000 ohm cm2 in 3 of 3 cells |
| 5 | At 1C a resistance of 100 ohm cm2 at the particles loses less than 5 % of the energy. | yes | energy lost 0.45 to 0.47 % |
| 6 | The resistance at the lithium metal that loses 5 % of the energy is 3 to 5 times larger at 0.5C than at 2C: it falls as the current rises. | yes | 4.12 to 4.28 times |

**A resistance at the lithium metal, LLZO:Ta cubic, 1C.** Without a resistance: 5.442 A.h, 19.81 W.h, mean voltage 3.639 V.

| Resistance, ohm cm2 | Capacity, A.h | Energy, W.h | Energy lost, % | Mean voltage, V | Fall of the mean voltage, V | Fall by Ohm's law, V |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.442 | 19.78 | 0.1 | 3.634 | 0.005 | 0.005 |
| 3 | 5.442 | 19.73 | 0.4 | 3.625 | 0.015 | 0.015 |
| 10 | 5.442 | 19.54 | 1.3 | 3.591 | 0.049 | 0.049 |
| 30 | 5.442 | 19.01 | 4.0 | 3.493 | 0.146 | 0.146 |
| 100 | 5.441 | 17.15 | 13.4 | 3.153 | 0.487 | 0.487 |
| 300 | 0.439 | 1.12 | 94.3 | 2.557 | 1.082 | 1.461 |
| 1000 | no discharge | 0 | 100.0 | none | none | 4.869 |
| 3000 | no discharge | 0 | 100.0 | none | none | 14.606 |

**A resistance at the particles, LLZO:Ta cubic, 1C.** Without a resistance: 5.442 A.h, 19.81 W.h, mean voltage 3.639 V.

| Resistance, ohm cm2 | Capacity, A.h | Energy, W.h | Energy lost, % | Mean voltage, V | Fall of the mean voltage, V | Fall by Ohm's law, V |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 5.442 | 19.80 | 0.0 | 3.639 | 0.000 | 0.000 |
| 3 | 5.442 | 19.80 | 0.0 | 3.639 | 0.001 | 0.001 |
| 10 | 5.442 | 19.80 | 0.0 | 3.638 | 0.002 | 0.002 |
| 30 | 5.442 | 19.78 | 0.1 | 3.634 | 0.005 | 0.005 |
| 100 | 5.442 | 19.71 | 0.5 | 3.622 | 0.017 | 0.017 |
| 300 | 5.442 | 19.53 | 1.4 | 3.588 | 0.051 | 0.051 |
| 1000 | 5.442 | 18.88 | 4.7 | 3.469 | 0.171 | 0.169 |
| 3000 | 5.428 | 17.00 | 14.2 | 3.132 | 0.508 | 0.506 |

**The resistance at which 5 % is lost**, in ohm cm2, for the energy and for the capacity. "Above" means that the largest resistance of the scan still loses less.

| Electrolyte | Interface | Quantity | 0.1C | 0.5C | 1C | 2C |
|---|---|---|---:|---:|---:|---:|
| LLZO:Ta cubic | lithium metal | energy | 389 | 76.4 | 37.3 | 17.9 |
| LLZO:Ta cubic | lithium metal | capacity | 1140 | 335 | 111 | 36.7 |
| LLZO:Ta cubic | particles | energy | above 3000 | 2190 | 1060 | 500 |
| LLZO:Ta cubic | particles | capacity | above 3000 | above 3000 | above 3000 | 1160 |
| LLTO tetragonal | lithium metal | energy | 390 | 76.6 | 37.5 | 18 |
| LLTO tetragonal | lithium metal | capacity | 1140 | 335 | 111 | 37.5 |
| LLTO tetragonal | particles | energy | above 3000 | 2200 | 1070 | 510 |
| LLTO tetragonal | particles | capacity | above 3000 | above 3000 | above 3000 | 1180 |
| LGPS | lithium metal | energy | 390 | 77.3 | 38.2 | 18.8 |
| LGPS | lithium metal | capacity | 1140 | 335 | 112 | 48.7 |
| LGPS | particles | energy | above 3000 | 2230 | 1100 | 542 |
| LGPS | particles | capacity | above 3000 | above 3000 | above 3000 | 1380 |

## The interface resistances grow on cycling

In the section above the resistances are constant. Here one of them grows with the time, by the parabolic law: resistance = growth constant x square root of the time. This is the law of a layer that grows by a reaction whose reactants must diffuse through the layer that is already there. The resistance of the new cell is zero. The growth constant is in ohm cm2 per square root of an hour. It is an input with assumed values, not a measured value of these materials and not a prediction.

What is cycled. One cycle is a charge and a discharge at the same rate, so it lasts 2 hours divided by the rate. The resistance during a cycle is its value at the start of the cycle. Nothing but the resistance changes from cycle to cycle: the cell model loses no lithium and no active material, the charge is not simulated, and every discharge starts from the fully charged cell. A cycle therefore depends only on its own resistance. The cycle life follows from the resistance at which the energy falls to a share of the energy of the new cell, and that resistance is found by halving an interval with one discharge per step.

These seven expectations were written from the results of the section above, before this stage was run.

| No. | Expectation | Held | Found |
|---:|---|---|---|
| 1 | Without growth the cycles 1, 100, 1000 have the same energy, to 1e-9 W.h. | yes | largest difference 0.0e+00 W.h |
| 2 | At the lithium metal the fall of the mean voltage is twice as large after 400 cycles as after 100, to 2 %: it follows the square root of the time. | yes | 2.0000 times |
| 3 | The resistance that loses 5 % of the energy, read between two points of the scan in the section above, agrees to 5 % with the one found here by halving the interval. | no | largest difference 16.1 % at the first run. The scan was read on a logarithmic axis of the resistance, but the loss is proportional to the resistance. With the reading corrected to a linear axis the largest difference is 0.7 % over 18 cells |
| 4 | At 1C a growth constant of 1 ohm cm2 per square root of an hour at the lithium metal keeps 95 % of the energy for 500 to 650 cycles. | no | 698 cycles. The range came from the resistance of 34 ohm cm2 that the first reading of the scan gave |
| 5 | At 1C the same constant at the particles loses less than 1 % of the energy in 1000 cycles. | yes | 0.21 % lost |
| 6 | At 1C a growth constant of 10 ohm cm2 per square root of an hour at the lithium metal keeps 80 % of the energy for 50 to 200 cycles. | yes | 110 cycles |
| 7 | A discharge run at the last cycle of each cycle life has at least the share of the energy, and the one run at the next cycle has less. | yes | 11 of 11 cycle lives |

**Discharges of the cycled cell, LLZO:Ta cubic, 1C.** The energy kept is the share of the energy of the first cycle.

| Interface | Growth constant, ohm cm2 per square root of an hour | Cycle | Time, h | Resistance, ohm cm2 | Capacity, A.h | Energy, W.h | Energy kept, % | Mean voltage, V |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lithium metal | 1 | 1 | 0 | 0.0 | 5.442 | 19.81 | 100.0 | 3.639 |
| lithium metal | 1 | 10 | 18 | 4.2 | 5.442 | 19.69 | 99.4 | 3.619 |
| lithium metal | 1 | 30 | 58 | 7.6 | 5.442 | 19.60 | 99.0 | 3.602 |
| lithium metal | 1 | 100 | 198 | 14.1 | 5.442 | 19.43 | 98.1 | 3.571 |
| lithium metal | 1 | 300 | 598 | 24.5 | 5.442 | 19.16 | 96.7 | 3.520 |
| lithium metal | 1 | 1000 | 1998 | 44.7 | 5.442 | 18.62 | 94.0 | 3.422 |
| lithium metal | 10 | 1 | 0 | 0.0 | 5.442 | 19.81 | 100.0 | 3.639 |
| lithium metal | 10 | 10 | 18 | 42.4 | 5.442 | 18.68 | 94.3 | 3.433 |
| lithium metal | 10 | 30 | 58 | 76.2 | 5.441 | 17.79 | 89.8 | 3.269 |
| lithium metal | 10 | 100 | 198 | 140.7 | 5.436 | 16.06 | 81.1 | 2.955 |
| lithium metal | 10 | 300 | 598 | 244.5 | 2.023 | 5.41 | 27.3 | 2.673 |
| lithium metal | 10 | 1000 | 1998 | 447.0 | no discharge | 0.00 | 0.0 | none |
| particles | 1 | 1 | 0 | 0.0 | 5.442 | 19.81 | 100.0 | 3.639 |
| particles | 1 | 10 | 18 | 4.2 | 5.442 | 19.80 | 100.0 | 3.639 |
| particles | 1 | 30 | 58 | 7.6 | 5.442 | 19.80 | 100.0 | 3.638 |
| particles | 1 | 100 | 198 | 14.1 | 5.442 | 19.79 | 99.9 | 3.637 |
| particles | 1 | 300 | 598 | 24.5 | 5.442 | 19.78 | 99.9 | 3.635 |
| particles | 1 | 1000 | 1998 | 44.7 | 5.442 | 19.76 | 99.8 | 3.632 |
| particles | 10 | 1 | 0 | 0.0 | 5.442 | 19.81 | 100.0 | 3.639 |
| particles | 10 | 10 | 18 | 42.4 | 5.442 | 19.77 | 99.8 | 3.632 |
| particles | 10 | 30 | 58 | 76.2 | 5.442 | 19.73 | 99.6 | 3.626 |
| particles | 10 | 100 | 198 | 140.7 | 5.442 | 19.67 | 99.3 | 3.615 |
| particles | 10 | 300 | 598 | 244.5 | 5.442 | 19.58 | 98.9 | 3.598 |
| particles | 10 | 1000 | 1998 | 447.0 | 5.442 | 19.39 | 97.9 | 3.563 |

**The resistance at which the energy falls to a share of the energy of the new cell**, in ohm cm2.

| Electrolyte | Interface | Energy kept, % | 0.5C | 1C | 2C |
|---|---|---:|---:|---:|---:|
| LLZO:Ta cubic | lithium metal | 95 | 76.4 | 37.3 | 17.9 |
| LLZO:Ta cubic | lithium metal | 80 | 305 | 148 | 63.9 |
| LLZO:Ta cubic | particles | 95 | 2190 | 1060 | 503 |
| LLZO:Ta cubic | particles | 80 | 8650 | 4080 | 1750 |
| LLTO tetragonal | lithium metal | 95 | 76.6 | 37.5 | 18 |
| LLTO tetragonal | lithium metal | 80 | 306 | 149 | 66.9 |
| LLTO tetragonal | particles | 95 | 2200 | 1070 | 510 |
| LLTO tetragonal | particles | 80 | 8710 | 4150 | 1840 |
| LGPS | lithium metal | 95 | 77.3 | 38.2 | 18.8 |
| LGPS | lithium metal | 80 | 309 | 153 | 74.9 |
| LGPS | particles | 95 | 2230 | 1100 | 542 |
| LGPS | particles | 80 | 8930 | 4410 | 2160 |

**The cycle life, LLZO:Ta cubic:** the number of cycles before the energy falls below the share. One cycle lasts 4 h at 0.5C, 2 h at 1C, 1 h at 2C.

| Interface | Energy kept, % | Rate | constant 0.1 | constant 0.3 | constant 1 | constant 3 | constant 10 | constant 30 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| lithium metal | 95 | 0.5C | above 10000 | above 10000 | 1461 | 163 | 15 | 2 |
| lithium metal | 95 | 1C | above 10000 | 7747 | 698 | 78 | 7 | 1 |
| lithium metal | 95 | 2C | above 10000 | 3542 | 319 | 36 | 4 | 1 |
| lithium metal | 80 | 0.5C | above 10000 | above 10000 | above 10000 | 2592 | 234 | 26 |
| lithium metal | 80 | 1C | above 10000 | above 10000 | above 10000 | 1221 | 110 | 13 |
| lithium metal | 80 | 2C | above 10000 | above 10000 | 4082 | 454 | 41 | 5 |
| particles | 95 | 0.5C | above 10000 | above 10000 | above 10000 | above 10000 | above 10000 | 1337 |
| particles | 95 | 1C | above 10000 | above 10000 | above 10000 | above 10000 | 5671 | 631 |
| particles | 95 | 2C | above 10000 | above 10000 | above 10000 | above 10000 | 2530 | 282 |
| particles | 80 | 0.5C | above 10000 | above 10000 | above 10000 | above 10000 | above 10000 | above 10000 |
| particles | 80 | 1C | above 10000 | above 10000 | above 10000 | above 10000 | above 10000 | 9243 |
| particles | 80 | 2C | above 10000 | above 10000 | above 10000 | above 10000 | above 10000 | 3409 |

## The lithium that the growing layers consume

A layer that grows at an interface is made of reaction products that hold lithium. That lithium no longer takes part in the discharge. This section follows it. A layer with the resistance R (per area) and the resistivity rho has the thickness R / rho, so the lithium in it is proportional to its resistance and to its area.

- The material of both layers: resistivity 200000 ohm m and 20866 mol of lithium per cubic metre. These are the values of the layer on graphite in the published set of the cell with a liquid electrolyte. For a solid electrolyte they are assumed, not measured. A layer with a resistance of 100 ohm cm2 is then 50 nanometres thick.
- Per 100 ohm cm2 the layer at the lithium metal holds 0.0029 A.h, and the layer on the particles 0.0830 A.h, because the surface of the particles is 28.9 times the area of the cell.
- The lithium of the cell. The cell is built with a positive electrode in which every lithium site is filled. After the first charge to the upper voltage limit the lithium metal holds 6.072 A.h. A lithium foil that the cell is built with adds 0.212 A.h per micrometre of its thickness.
- A discharge moves lithium from the metal into the positive electrode. It ends at the lower voltage limit, or earlier when the lithium metal is used up. The lithium that the layers have consumed since the new cell is taken from the lithium metal.

These seven expectations were written after a trial of the model at 1C and before the stage was run.

| No. | Expectation | Held | Found |
|---:|---|---|---|
| 1 | A layer that holds no lithium gives the cell of the section above: the energy of the cycles 1, 100, 1000 is the same to 1e-9 W.h. | yes | largest difference 0.0e+00 W.h |
| 2 | A discharge that ends because the lithium is used up delivers the lithium that was there, to 1e-6 A.h. | yes | largest difference 1.1e-09 A.h over 139 discharges |
| 3 | The layer at the lithium metal never limits by its lithium: at the resistance that leaves 80 % of the energy it has consumed less than 5 % of the lithium that the cell has to spare, and the cycle life with a constant of 10 is the one of the resistance alone. | yes | 0.1 to 2.8 % of the spare lithium; 110 cycles against 110 |
| 4 | Without a lithium foil the layer on the particles uses up the spare lithium before its resistance has cost 5 % of the energy at 0.5C and at 1C, and not at 2C. | yes | 0.5C: lithium at 380 ohm cm2, 5 % at 2194; 1C: lithium at 759 ohm cm2, 5 % at 1065; 2C: lithium at 1514 ohm cm2, 5 % at 503 |
| 5 | At 1C, without a foil and with a constant of 30 on the particles, the cell keeps 80 % of its energy for 1000 to 3000 cycles, less than half of what the resistance alone allows. | yes | 1609 cycles against 9243 |
| 6 | A foil of 20 micrometres gives back the cycle life of the resistance alone, to one cycle. | yes | 9243 cycles against 9243 |
| 7 | A foil of 5 micrometres gives a cycle life between the two. | yes | 3954 cycles |

**What limits first, LLZO:Ta cubic, a cell built without a lithium foil.** The spare lithium is what the lithium metal of the charged cell holds beyond the capacity of the discharge. All resistances are in ohm cm2.

| Rate | Capacity, A.h | Spare lithium, A.h | Interface | Resistance at which the spare lithium is used up | Resistance that loses 5 % of the energy | Resistance that loses 20 % of the energy |
|---:|---:|---:|---|---:|---:|---:|
| 0.5C | 5.757 | 0.315 | lithium metal | 11000 | 76.4 | 305 |
| 0.5C | 5.757 | 0.315 | particles | 380 | 2190 | 8650 |
| 1C | 5.442 | 0.630 | lithium metal | 21900 | 37.3 | 148 |
| 1C | 5.442 | 0.630 | particles | 759 | 1060 | 4080 |
| 2C | 4.816 | 1.256 | lithium metal | 43700 | 17.9 | 63.9 |
| 2C | 4.816 | 1.256 | particles | 1510 | 503 | 1750 |

**Discharges of the cycled cell, LLZO:Ta cubic, 1C, no lithium foil, the layer on the particles grows.**

| Growth constant, ohm cm2 per square root of an hour | Cycle | Resistance, ohm cm2 | Lithium consumed, A.h | Lithium in the metal, A.h | Capacity, A.h | Energy kept, % | The discharge ends at |
|---:|---:|---:|---:|---:|---:|---:|---|
| 10 | 1 | 0.0 | 0.000 | 6.072 | 5.442 | 100.0 | the voltage limit |
| 10 | 10 | 42.4 | 0.035 | 6.037 | 5.442 | 99.8 | the voltage limit |
| 10 | 100 | 140.7 | 0.117 | 5.955 | 5.442 | 99.3 | the voltage limit |
| 10 | 300 | 244.5 | 0.203 | 5.869 | 5.442 | 98.9 | the voltage limit |
| 10 | 1000 | 447.0 | 0.371 | 5.701 | 5.442 | 97.9 | the voltage limit |
| 10 | 3000 | 774.5 | 0.643 | 5.430 | 5.430 | 96.2 | lithium used up |
| 30 | 1 | 0.0 | 0.000 | 6.072 | 5.442 | 100.0 | the voltage limit |
| 30 | 10 | 127.3 | 0.106 | 5.967 | 5.442 | 99.4 | the voltage limit |
| 30 | 100 | 422.1 | 0.350 | 5.722 | 5.442 | 98.0 | the voltage limit |
| 30 | 300 | 733.6 | 0.609 | 5.464 | 5.442 | 96.6 | the voltage limit |
| 30 | 1000 | 1341.0 | 1.113 | 4.960 | 4.960 | 86.2 | lithium used up |
| 30 | 3000 | 2323.4 | 1.928 | 4.144 | 4.144 | 69.6 | lithium used up |

**The cycle life with the lithium followed, LLZO:Ta cubic, the layer on the particles grows:** the number of cycles before the energy falls below 80 % of the new cell. "Resistance alone" is the cycle life of the section above, where the layer consumes no lithium.

| Rate | Lithium foil, micrometres | constant 3 | constant 10 | constant 30 | constant 100 |
|---:|---|---:|---:|---:|---:|
| 0.5C | 0 | above 10000 | 6786 | 754 | 68 |
| 0.5C | 5 | above 10000 | above 10000 | 2118 | 191 |
| 0.5C | 20 | above 10000 | above 10000 | above 10000 | 914 |
| 0.5C | resistance alone | above 10000 | above 10000 | above 10000 | 1869 |
| 1C | 0 | above 10000 | above 10000 | 1609 | 145 |
| 1C | 5 | above 10000 | above 10000 | 3954 | 356 |
| 1C | 20 | above 10000 | above 10000 | 9243 | 832 |
| 1C | resistance alone | above 10000 | above 10000 | 9243 | 832 |
| 2C | 0 | above 10000 | above 10000 | 3409 | 307 |
| 2C | 5 | above 10000 | above 10000 | 3409 | 307 |
| 2C | 20 | above 10000 | above 10000 | 3409 | 307 |
| 2C | resistance alone | above 10000 | above 10000 | 3409 | 307 |

## What this benchmark does not show

- It does not compare the cell with a measured solid-state cell. There is no published parameter set with discharges for one in PyBaMM, and this benchmark does not add one.
- The interface resistances and their growth constants are scanned. Which resistance a given pair of materials has, and how fast it grows, is not predicted here. The growth follows a stated law of the time only; it does not depend on the current or the voltage.
- The material of the layers is assumed. The lithium that a layer consumes is proportional to its lithium concentration divided by its resistivity, and so is every number of the last section. The layer on the particles takes no active material out of use, and the first charge of a real cell loses lithium that is not counted here.
- Loss of contact and the growth of lithium filaments are not in the model.
- The Bruggeman exponent of 1.5 is the value of the liquid cell. A pressed mixture of two solids can be much more winding, and the scan shows how strongly the cell responds.
- The exchange-current densities were fitted for liquid electrolytes. They are inputs here, not predictions.

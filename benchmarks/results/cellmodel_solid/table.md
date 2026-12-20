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
| 6 | The resistance at the lithium metal that loses 5 % of the energy is 3 to 5 times larger at 0.5C than at 2C: it falls as the current rises. | yes | 4.19 to 4.33 times |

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
| LLZO:Ta cubic | lithium metal | energy | 350 | 66.7 | 34 | 15.4 |
| LLZO:Ta cubic | lithium metal | capacity | 1080 | 318 | 106 | 33.7 |
| LLZO:Ta cubic | particles | energy | above 3000 | 1930 | 1040 | 423 |
| LLZO:Ta cubic | particles | capacity | above 3000 | above 3000 | above 3000 | 1090 |
| LLTO tetragonal | lithium metal | energy | 350 | 66.9 | 34.1 | 15.5 |
| LLTO tetragonal | lithium metal | capacity | 1080 | 318 | 106 | 34.1 |
| LLTO tetragonal | particles | energy | above 3000 | 1940 | 1040 | 430 |
| LLTO tetragonal | particles | capacity | above 3000 | above 3000 | above 3000 | 1100 |
| LGPS | lithium metal | energy | 350 | 67.7 | 34.6 | 16.2 |
| LGPS | lithium metal | capacity | 1080 | 318 | 107 | 41.4 |
| LGPS | particles | energy | above 3000 | 1970 | 1060 | 455 |
| LGPS | particles | capacity | above 3000 | above 3000 | above 3000 | 1230 |

## What this benchmark does not show

- It does not compare the cell with a measured solid-state cell. There is no published parameter set with discharges for one in PyBaMM, and this benchmark does not add one.
- The interface resistances are constant and their values are scanned. In real solid-state cells they grow on cycling, contact is lost, and lithium filaments grow; none of this is in the model. Which resistance a given pair of materials has is not predicted here.
- The Bruggeman exponent of 1.5 is the value of the liquid cell. A pressed mixture of two solids can be much more winding, and the scan shows how strongly the cell responds.
- The exchange-current densities were fitted for liquid electrolytes. They are inputs here, not predictions.

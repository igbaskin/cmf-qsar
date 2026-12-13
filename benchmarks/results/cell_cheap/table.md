# What limits a battery cell, and what measured discharges can tell

The cell is the Chen2020 cell, the full model (DFN), one discharge, the measured electrolyte. The first part ranks 12 inputs by the change of the capacity and asks whether cheap alternatives give the same ranking as reading A of the scan. The second part asks which inputs the four measured discharges could have shown to be wrong.

## Control

The scan of reading A was run again at 263 K and 1.5C. The largest difference to the stored scan is 0 (a share of the capacity), and the base capacity is 3.5116 A.h against 3.5116 A.h stored. The new sizes are made the same way.

## Part 1: does the ranking of the inputs depend on how it is made?

The numbers are the rank correlation (Spearman) with reading A over the 12 inputs and, after the slash, how many of the 3 inputs that change the capacity most are the same.

| Condition | size 1.1 | size 1.3 | size 4 | simpler model | room temperature | stated deviations | Capacity, simpler model, A.h | Capacity, full model, A.h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 298 K and 1C | 0.90 / 3 | 0.94 / 3 | 0.82 / 1 | 1.00 / 3 | 1.00 / 3 | 0.42 / 1 | 4.987 | 4.987 |
| 298 K and 1.5C | 0.77 / 1 | 0.83 / 1 | 0.74 / 2 | 0.97 / 3 | 0.88 / 1 | 0.56 / 1 | 4.903 | 4.899 |
| 298 K and 2C | 0.83 / 2 | 0.93 / 2 | 0.85 / 2 | 0.99 / 3 | 0.81 / 1 | 0.59 / 2 | 4.807 | 4.789 |
| 298 K and 2.5C | 0.94 / 2 | 0.99 / 3 | 0.84 / 2 | 0.94 / 3 | 0.68 / 1 | 0.75 / 2 | 4.682 | 4.609 |
| 263 K and 1C | 0.94 / 2 | 0.97 / 3 | 0.94 / 2 | 0.71 / 3 | 0.32 / 1 | 0.64 / 2 | 4.898 | 4.755 |
| 263 K and 1.5C | 0.97 / 3 | 0.99 / 3 | 0.97 / 2 | 0.85 / 3 | 0.21 / 1 | 0.83 / 3 | 0.316 | 3.512 |
| 253 K and 1C | 0.97 / 3 | 0.97 / 3 | 0.95 / 2 | 0.89 / 3 | 0.16 / 1 | 0.64 / 2 | 4.744 | 3.788 |
| 253 K and 1.5C | 0.97 / 3 | 0.97 / 3 | 0.97 / 3 | 0.85 / 3 | 0.22 / 1 | 0.74 / 2 | 0.173 | 2.409 |

- **size 1.1**: rank correlation 0.77 to 0.97, mean 0.91; top 3 equal in 4 of 8 conditions.
- **size 1.3**: rank correlation 0.83 to 0.99, mean 0.95; top 3 equal in 6 of 8 conditions.
- **size 4**: rank correlation 0.74 to 0.97, mean 0.88; top 3 equal in 1 of 8 conditions.
- **simpler model**: rank correlation 0.71 to 1.00, mean 0.90; top 3 equal in 8 of 8 conditions.
- **room temperature**: rank correlation 0.16 to 1.00, mean 0.54; top 3 equal in 1 of 8 conditions.
- **stated deviations**: rank correlation 0.42 to 0.83, mean 0.65; top 3 equal in 1 of 8 conditions.

The three sizes of change belong to the same full model. The simpler model is SPMe, the room-temperature ranking is reading A at 298 K and 1C used for every condition, and the stated deviations are reading B of the scan (8 inputs have one).

## Part 2: which inputs could the measured discharges show?

The model is run at 298 K without heat at the four rates of the measured set, with one input changed at a time, starting from the published set. The change of the voltage curve is the root mean square difference (mV) to the unchanged curve at equal discharged capacity. The spread is the largest minus the smallest voltage difference of the published set over the three measured cells. An input is visible when a change moves the capacity by more than 5 % or the voltage curve by more than the spread. The numbers are the larger of the lower and the upper change.

**Change by a factor of 2 (a shift of 0.05 V or 0.05 for the two shifted inputs).**

| Input | C/10: voltage, mV | C/10: capacity, % | C/10: seen | C/2: voltage, mV | C/2: capacity, % | C/2: seen | 1C: voltage, mV | 1C: capacity, % | 1C: seen | 1.5C: voltage, mV | 1.5C: capacity, % | 1.5C: seen |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---|
| salt diffusion coefficient of the electrolyte | 3.1 | 0.0 | cells | 17.3 | 0.1 | cells | 61.4 | 0.5 | model | 259.3 | 42.1 | model |
| thermodynamic factor | 3.4 | 0.0 | cells | 17.2 | 0.1 | cells | 37.3 | 0.2 | cells | 60.9 | 0.6 | model |
| cation transference number | 0.4 | 0.0 | no | 2.3 | 0.0 | no | 5.7 | 0.0 | no | 11.2 | 0.1 | cells |
| conductivity of the electrolyte | 2.1 | 0.0 | cells | 10.5 | 0.1 | cells | 22.5 | 0.1 | cells | 38.2 | 0.4 | model |
| exchange-current density, negative electrode | 12.5 | 0.1 | cells | 30.0 | 0.2 | cells | 33.4 | 0.2 | cells | 34.3 | 0.3 | model |
| exchange-current density, positive electrode | 1.4 | 0.0 | no | 7.6 | 0.1 | cells | 16.2 | 0.1 | cells | 24.4 | 0.3 | cells |
| diffusion coefficient in the particles, negative electrode | 3.2 | 0.2 | cells | 13.8 | 0.9 | cells | 22.9 | 1.9 | cells | 28.8 | 2.8 | cells |
| diffusion coefficient in the particles, positive electrode | 8.3 | 0.0 | cells | 37.8 | 0.2 | cells | 65.3 | 0.5 | model | 87.1 | 6.7 | model |
| Bruggeman exponent of the electrolyte, negative electrode | 24.1 | 0.1 | cells | 193.3 | 30.8 | model | 258.7 | 86.4 | model | 43.9 | 91.5 | model |
| Bruggeman exponent of the electrolyte, positive electrode | 6.6 | 0.0 | cells | 36.7 | 0.2 | cells | 164.1 | 14.5 | model | 342.5 | 57.1 | model |
| Bruggeman exponent of the electrolyte, separator | 1.1 | 0.0 | no | 5.4 | 0.0 | cells | 13.3 | 0.1 | cells | 27.6 | 0.3 | cells |
| open-circuit voltage, positive electrode | 37.4 | 2.7 | cells | 35.7 | 2.7 | cells | 33.5 | 2.7 | cells | 31.2 | 2.7 | cells |

**Change by the stated deviation of the input.**

| Input | C/10: voltage, mV | C/10: capacity, % | C/10: seen | C/2: voltage, mV | C/2: capacity, % | C/2: seen | 1C: voltage, mV | 1C: capacity, % | 1C: seen | 1.5C: voltage, mV | 1.5C: capacity, % | 1.5C: seen |
|---|---:|---:|---|---:|---:|---|---:|---:|---|---:|---:|---|
| salt diffusion coefficient of the electrolyte | 2.2 | 0.0 | cells | 11.8 | 0.1 | cells | 38.6 | 0.3 | cells | 149.3 | 19.1 | model |
| thermodynamic factor | 3.5 | 0.0 | cells | 17.9 | 0.1 | cells | 38.9 | 0.3 | cells | 63.4 | 0.6 | model |
| cation transference number | 1.0 | 0.0 | no | 5.0 | 0.0 | cells | 12.7 | 0.1 | cells | 25.2 | 0.3 | cells |
| exchange-current density, negative electrode | 0.0 | 0.0 | no | 0.0 | 0.0 | no | 0.0 | 0.0 | no | 0.0 | 0.0 | no |
| exchange-current density, positive electrode | 0.0 | 0.0 | no | 0.0 | 0.0 | no | 0.0 | 0.0 | no | 0.0 | 0.0 | no |
| Bruggeman exponent of the electrolyte, negative electrode | 2.4 | 0.0 | cells | 12.4 | 0.1 | cells | 35.1 | 0.2 | cells | 84.4 | 1.1 | model |
| Bruggeman exponent of the electrolyte, positive electrode | 0.9 | 0.0 | no | 4.5 | 0.0 | cells | 11.5 | 0.1 | cells | 26.3 | 0.3 | cells |
| Bruggeman exponent of the electrolyte, separator | 0.2 | 0.0 | no | 0.9 | 0.0 | no | 2.3 | 0.0 | no | 4.5 | 0.0 | no |

**Spread between the three measured cells, and the voltage difference of the published set.**

| Rate | Spread, mV | Published set, mV |
|---|---:|---:|
| C/10 | 1.4 | 70 |
| C/2 | 3.2 | 68 |
| 1C | 7.9 | 51 |
| 1.5C | 10.5 | 32 |

- With a factor of 2, 12 of 12 inputs are larger than the spread between the cells at some rate: salt diffusion coefficient of the electrolyte; thermodynamic factor; cation transference number; conductivity of the electrolyte; exchange-current density, negative electrode; exchange-current density, positive electrode; diffusion coefficient in the particles, negative electrode; diffusion coefficient in the particles, positive electrode; Bruggeman exponent of the electrolyte, negative electrode; Bruggeman exponent of the electrolyte, positive electrode; Bruggeman exponent of the electrolyte, separator; open-circuit voltage, positive electrode.
- With a factor of 2, 7 of 12 inputs are larger than the voltage difference of the published set at some rate: salt diffusion coefficient of the electrolyte; thermodynamic factor; conductivity of the electrolyte; exchange-current density, negative electrode; diffusion coefficient in the particles, positive electrode; Bruggeman exponent of the electrolyte, negative electrode; Bruggeman exponent of the electrolyte, positive electrode.
- With the stated deviation, 5 of 8 inputs are larger than the spread between the cells at some rate: salt diffusion coefficient of the electrolyte; thermodynamic factor; cation transference number; Bruggeman exponent of the electrolyte, negative electrode; Bruggeman exponent of the electrolyte, positive electrode.
- With the stated deviation, 3 of 8 inputs are larger than the voltage difference of the published set at some rate: salt diffusion coefficient of the electrolyte; thermodynamic factor; Bruggeman exponent of the electrolyte, negative electrode.

## Part 3: what the four measured discharges say about the program's inputs

From the three stored comparisons of the cell stage, each at the four rates. **No heat**: the cell stays at 298 K. **Heat**: a lumped thermal model lets the cell warm, as the measured cells did (to 29, 35, 46 and 58 degrees Celsius). **Heat and temperature**: the curves of the program's electrolyte also depend on the temperature. The voltage difference is the root mean square difference to the three measured cells, in mV. The last columns give the difference of each set to the published set, and whether the set works by the rule of the stage.

| Setting | Rate | Published set, mV | Measured electrolyte, mV | Program's electrolyte, mV | Program's electrolyte and Bruggeman exponent, mV | Measured electrolyte minus published, mV | Program's electrolyte and Bruggeman exponent minus published, mV | Program's electrolyte and Bruggeman exponent works | Spread between the cells, mV |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| No heat | C/10 | 70.4 | 68.8 | 70.5 | 69.8 | -1.5 | -0.6 | yes | 1.4 |
| No heat | C/2 | 67.7 | 59.3 | 68.0 | 64.1 | -8.4 | -3.6 | yes | 3.2 |
| No heat | 1C | 51.0 | 35.1 | 49.5 | 38.0 | -15.9 | -13.1 | yes | 7.9 |
| No heat | 1.5C | 32.4 | 21.8 | 30.3 | 28.3 | -10.6 | -4.1 | yes | 10.5 |
| Heat | C/10 | 71.3 | 70.1 | 71.5 | 70.8 | -1.2 | -0.5 | yes | 1.4 |
| Heat | C/2 | 75.5 | 72.4 | 76.7 | 73.0 | -3.1 | -2.5 | yes | 3.2 |
| Heat | 1C | 74.2 | 80.4 | 76.3 | 66.3 | +6.1 | -7.9 | yes | 7.9 |
| Heat | 1.5C | 68.0 | 96.0 | 71.1 | 49.8 | +28.0 | -18.3 | yes | 10.5 |
| Heat and temperature | C/10 | 71.3 | 70.1 | 71.9 | 71.2 | -1.2 | -0.1 | yes | 1.4 |
| Heat and temperature | C/2 | 75.5 | 72.4 | 80.9 | 78.2 | -3.1 | +2.7 | yes | 3.2 |
| Heat and temperature | 1C | 74.2 | 80.4 | 96.1 | 91.8 | +6.1 | +17.5 | no | 7.9 |
| Heat and temperature | 1.5C | 68.0 | 96.0 | 116.9 | 111.4 | +28.0 | +43.3 | no | 10.5 |

- No heat: the program's electrolyte and Bruggeman exponent come closer to the measured curve than the published set by more than the spread between the cells at C/2, 1C.
- Heat: the program's electrolyte and Bruggeman exponent come closer to the measured curve than the published set by more than the spread between the cells at 1C, 1.5C.
- Heat and temperature: the program's electrolyte and Bruggeman exponent come closer to the measured curve than the published set by more than the spread between the cells at no rate.


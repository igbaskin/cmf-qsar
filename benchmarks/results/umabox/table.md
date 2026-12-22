# A small box on the machine-learned potential UMA

LiPF6 in EC:EMC 3:7, 1.11 mol/kg, 298.15 K, 1034 atoms, density of the fixed-charge box 1.183 g/cm3. 20002 frames, 80 blocks.

Ion pairs in contact per frame: mean 2.07, standard deviation 1.53, from 0 to 8. Li-O contacts: mean 30.6. Correlation of the two counts -0.87. Standard deviation of U_UMA - U_FF(0.7): 3.88 eV.

| factor on the ion charges | slope b, eV per contact pair | 95 % interval |
|---|---|---|
| 0.5 | -0.010 | -0.079 to +0.059 |
| 0.6 | -0.006 | -0.075 to +0.064 |
| 0.7 | +0.034 | -0.034 to +0.104 |
| 0.8 | +0.111 | +0.043 to +0.182 |
| 0.9 | +0.225 | +0.156 to +0.298 |
| 1.0 | +0.377 | +0.304 to +0.451 |

First reading, 5001 frames: b(0.7) +0.035 (-0.125 to +0.172); factor with b = 0 0.62 (0.52 to 0.87); not readable.

Factor with b = 0: 0.62 (95 % interval 0.53 to 0.75; defined in 62 % of the bootstrap samples).

| reading | result |
|---|---|
| readable (half-width of b(0.7) at most 0.10 eV: 0.069; interval of the factor at most 0.2 wide) | no |
| UMA supports the factor 0.7 | no |
| UMA can replace the measurement (factor between 0.6 and 0.8) | no |

## Short UMA runs (described only)

First Li-O peak with the fixed-charge force field: 2.01 angstrom.

| start, ps | temperature, K | pressure, bar | first Li-O peak, angstrom | contact pairs: start, UMA, force field | Li-O contacts: start, UMA, force field |
|---|---|---|---|---|---|
| 0 | 294 | -2108 | 1.95 | 2, 1.2, 2.0 | 31, 29.2, 30.5 |
| 2000 | 291 | -2904 | 1.97 | 2, 2.0, 2.0 | 29, 30.0, 30.2 |
| 4000 | 292 | -1921 | 1.93 | 1, 1.0, 0.0 | 32, 31.4, 33.0 |

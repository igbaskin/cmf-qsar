# How accurately the film of the negative electrode has to be known (plan item BT13, tolerance stage)

The cell is the published Chen2020 cell of item MS9 with the film parameters of the OKane2022 set, cycled 300 times under seven of the eight conditions of the stress stage (2.5C at 298 K cannot be discharged by the single-particle model). The quantity is the capacity lost between the first and the last cycle. A parameter is changed over a fixed set of points; the tolerated range is the range in which the lost capacity stays within a share of the published loss. A factor is written as x and a number; a shift in mV or J/mol. An end is marked 'open' when the points ran out and 'refused' when the cell model gave no usable run at the next point.

## Capacity lost by the published cell

| Film model | Condition | Capacity at the first cycle, A.h | Capacity lost, A.h | Share of the first capacity, % |
|---|---|---:|---:|---:|
| solvent-diffusion limited | 298 K, 1C | 4.992 | 0.0162 | 0.324 |
| solvent-diffusion limited | 298 K, 1.5C | 4.909 | 0.016 | 0.325 |
| solvent-diffusion limited | 298 K, 2C | 4.809 | 0.0168 | 0.349 |
| solvent-diffusion limited | 263 K, 1C | 4.961 | 0.00514 | 0.104 |
| solvent-diffusion limited | 263 K, 1.5C | 4.868 | 0.00524 | 0.108 |
| solvent-diffusion limited | 253 K, 1C | 4.95 | 0.00344 | 0.0694 |
| solvent-diffusion limited | 253 K, 1.5C | 4.854 | 0.00355 | 0.0732 |
| reaction limited | 298 K, 1C | 4.992 | 0.272 | 5.44 |
| reaction limited | 298 K, 1.5C | 4.909 | 0.289 | 5.89 |
| reaction limited | 298 K, 2C | 4.809 | 0.329 | 6.84 |
| reaction limited | 263 K, 1C | 4.961 | 0.35 | 7.06 |
| reaction limited | 263 K, 1.5C | 4.868 | 0.392 | 8.05 |
| reaction limited | 253 K, 1C | 4.95 | 0.402 | 8.12 |
| reaction limited | 253 K, 1.5C | 4.854 | 0.459 | 9.45 |
| electron-migration limited | 298 K, 1C | 4.992 | 0.00881 | 0.176 |
| electron-migration limited | 298 K, 1.5C | 4.909 | 0.00887 | 0.181 |
| electron-migration limited | 298 K, 2C | 4.809 | 0.00947 | 0.197 |
| electron-migration limited | 263 K, 1C | 4.961 | 0.00267 | 0.0538 |
| electron-migration limited | 263 K, 1.5C | 4.868 | 0.00283 | 0.058 |
| electron-migration limited | 253 K, 1C | 4.95 | 0.00178 | 0.0361 |
| electron-migration limited | 253 K, 1.5C | 4.854 | 0.00191 | 0.0394 |
| interstitial-diffusion limited | 298 K, 1C | 4.992 | 0.00104 | 0.0208 |
| interstitial-diffusion limited | 298 K, 1.5C | 4.909 | 0.00107 | 0.0219 |
| interstitial-diffusion limited | 298 K, 2C | 4.809 | 0.00119 | 0.0247 |
| interstitial-diffusion limited | 263 K, 1C | 4.961 | 0.0015 | 0.0302 |
| interstitial-diffusion limited | 263 K, 1.5C | 4.868 | 0.00161 | 0.0331 |
| interstitial-diffusion limited | 253 K, 1C | 4.95 | 0.00177 | 0.0357 |
| interstitial-diffusion limited | 253 K, 1.5C | 4.854 | 0.00192 | 0.0396 |
| ec reaction limited | 298 K, 1C | 4.951 | 2.71 | 54.7 |
| ec reaction limited | 298 K, 1.5C | 4.882 | 3.55 | 72.7 |
| ec reaction limited | 298 K, 2C | 4.789 | 4.47 | 93.4 |
| ec reaction limited | 263 K, 1C | 4.958 | 1.05 | 21.1 |
| ec reaction limited | 263 K, 1.5C | 4.866 | 1.24 | 25.5 |
| ec reaction limited | 253 K, 1C | 4.949 | 0.796 | 16.1 |
| ec reaction limited | 253 K, 1.5C | 4.853 | 0.937 | 19.3 |

## Tolerated range at 298 K and the one-hour rate, loss within 10 % of the published loss

| Parameter | Film model | Part | Tolerated range |
|---|---|---|---|
| resistivity of the film (ion transport) | solvent-diffusion limited | b | x0.01 (open) to x2.04 |
| diffusivity of the solvent in the film | solvent-diffusion limited | - | x0.837 to x1.16 |
| partial molar volume of the film | solvent-diffusion limited | - | x0.724 to x1.45 |
| rate of the film-forming reaction (exchange current density) | reaction limited | a | x0.885 to x1.09 |
| potential of the film-forming reaction | reaction limited | a | -5.667 mV to +5.112 mV |
| resistivity of the film (ion transport) | reaction limited | b | x0.01 (open) to x1.79 |
| partial molar volume of the film | reaction limited | - | x0.01 (open) to x1.8 |
| electron conductivity of the film | electron-migration limited | - | x0.85 to x1.14 |
| potential of the film-forming reaction | electron-migration limited | a | -41.11 mV to +43.25 mV |
| diffusivity of lithium in the film (ion transport) | interstitial-diffusion limited | b | x0.88 to x1.1 |
| rate constant of the film-forming reaction | ec reaction limited | a | x0.0451 to x100 (open) |
| resistivity of the film (ion transport) | ec reaction limited | b | x0.782 to x1.11 |

## Tolerated range at 298 K and the one-hour rate, loss within 25 % of the published loss

| Parameter | Film model | Part | Tolerated range |
|---|---|---|---|
| resistivity of the film (ion transport) | solvent-diffusion limited | b | x0.01 (open) to x3.3 |
| diffusivity of the solvent in the film | solvent-diffusion limited | - | x0.63 to x1.44 |
| partial molar volume of the film | solvent-diffusion limited | - | x0.468 to x3.28 |
| rate of the film-forming reaction (exchange current density) | reaction limited | a | x0.736 to x1.25 |
| potential of the film-forming reaction | reaction limited | a | -15.59 mV to +11.86 mV |
| resistivity of the film (ion transport) | reaction limited | b | x0.01 (open) to x2.75 |
| partial molar volume of the film | reaction limited | - | x0.01 (open) to x2.77 |
| electron conductivity of the film | electron-migration limited | - | x0.659 to x1.4 |
| potential of the film-forming reaction | electron-migration limited | a | -98.63 mV to +100 mV (open) |
| diffusivity of lithium in the film (ion transport) | interstitial-diffusion limited | b | x0.727 to x1.27 |
| rate constant of the film-forming reaction | ec reaction limited | a | x0.0115 to x100 (open) |
| resistivity of the film (ion transport) | ec reaction limited | b | x0.336 to x1.29 |

## Tolerated range at 298 K and the one-hour rate, loss within 50 % of the published loss

| Parameter | Film model | Part | Tolerated range |
|---|---|---|---|
| resistivity of the film (ion transport) | solvent-diffusion limited | b | x0.01 (open) to x4.96 |
| diffusivity of the solvent in the film | solvent-diffusion limited | - | x0.34 to x1.96 |
| partial molar volume of the film | solvent-diffusion limited | - | x0.238 to x100 (open) |
| rate of the film-forming reaction (exchange current density) | reaction limited | a | x0.486 to x1.51 |
| potential of the film-forming reaction | reaction limited | a | -38.85 mV to +21.44 mV |
| resistivity of the film (ion transport) | reaction limited | b | x0.01 (open) to x3.12 |
| partial molar volume of the film | reaction limited | - | x0.01 (open) to x3.13 |
| electron conductivity of the film | electron-migration limited | - | x0.375 to x1.84 |
| potential of the film-forming reaction | electron-migration limited | a | -100 mV (open) to +100 mV (open) |
| diffusivity of lithium in the film (ion transport) | interstitial-diffusion limited | b | x0.47 to x1.56 |
| rate constant of the film-forming reaction | ec reaction limited | a | x0.01 (open) to x100 (open) |
| resistivity of the film (ion transport) | ec reaction limited | b | x0.01 (open) to x1.58 |

## Least tolerant condition, loss within 25 %

| Parameter | Film model | Part | Condition | Tolerated range | Tolerated shift of the barrier at 298 K, eV | Answer |
|---|---|---|---|---|---|---|
| resistivity of the film (ion transport) | solvent-diffusion limited | b | 298 K, 2C | x0.0418 to x1.89 | 0.016 | the model is not accurate enough |
| diffusivity of the solvent in the film | solvent-diffusion limited | - | 253 K, 1.5C | x0.705 to x1.32 | - | a published value is not enough, and no model of this rate exists |
| partial molar volume of the film | solvent-diffusion limited | - | 298 K, 1C | x0.468 to x3.28 | - | a published value is not enough, and no model of this rate exists |
| activation energy of the film growth | solvent-diffusion limited | - | 253 K, 1.5C | -3871 J/mol to +4875 J/mol | - | a published value is not enough, and no model of this rate exists |
| rate of the film-forming reaction (exchange current density) | reaction limited | a | 298 K, 2C | x0.745 to x1.22 | - | a published value is not enough, and no model of this rate exists |
| potential of the film-forming reaction | reaction limited | a | 253 K, 1.5C | -13.47 mV to +10.29 mV | - | the model is not accurate enough |
| resistivity of the film (ion transport) | reaction limited | b | 298 K, 2C | x0.165 to x1.49 | 0.010 | the model is not accurate enough |
| partial molar volume of the film | reaction limited | - | 298 K, 2C | x0.164 to x1.49 | - | a published value is not enough, and no model of this rate exists |
| electron conductivity of the film | electron-migration limited | - | 253 K, 1.5C | x0.721 to x1.28 | - | a published value is not enough, and no model of this rate exists |
| potential of the film-forming reaction | electron-migration limited | a | 263 K, 1C | -95.15 mV to +100 mV (open) | - | the model is not accurate enough |
| diffusivity of lithium in the film (ion transport) | interstitial-diffusion limited | b | 298 K, 1.5C | x0.729 to x1.27 | 0.006 | the model is not accurate enough |
| rate constant of the film-forming reaction | ec reaction limited | a | 298 K, 1.5C | x0.013 to x100 (open) | - | a published value is enough |
| resistivity of the film (ion transport) | ec reaction limited | b | 298 K, 1.5C | x0.729 to x1.26 | 0.006 | the model is not accurate enough |

The model error is 0.212 eV for the hop barrier of part (b) and 0.390 V for the reduction potential of part (a). A published value is enough when the tolerated range holds a factor of 10 on both sides.

## Check of the response curve at 298 K and the one-hour rate

The cell was run at the ends of the range read at 25 %. The relative change of the lost capacity should be +0.25 at the upper end and the opposite sign at the lower one, within 0.05.

| Parameter | Film model | Lower end | Upper end |
|---|---|---|---|
| resistivity of the film (ion transport) | solvent-diffusion limited | - | +0.221 |
| diffusivity of the solvent in the film | solvent-diffusion limited | -0.253 | +0.248 |
| partial molar volume of the film | solvent-diffusion limited | +0.249 | -0.257 |
| rate of the film-forming reaction (exchange current density) | reaction limited | -0.256 | +0.237 |
| potential of the film-forming reaction | reaction limited | -0.253 | +0.247 |
| resistivity of the film (ion transport) | reaction limited | - | +0.240 |
| partial molar volume of the film | reaction limited | - | +0.241 |
| electron conductivity of the film | electron-migration limited | -0.253 | +0.250 |
| potential of the film-forming reaction | electron-migration limited | -0.250 | - |
| diffusivity of lithium in the film (ion transport) | interstitial-diffusion limited | -0.254 | +0.240 |
| rate constant of the film-forming reaction | ec reaction limited | -0.246 | - |
| resistivity of the film (ion transport) | ec reaction limited | -0.253 | +0.186 |

## The gate

1. The default film model gives a measurable loss under all seven conditions: yes.
2. Every parameter changes the loss by at least 5 % somewhere: yes.
3. A range that is not open on its nearer side at 298 K and the one-hour rate: part (a) yes, part (b) yes.

**Gate of the tolerance stage of item BT13: met.**

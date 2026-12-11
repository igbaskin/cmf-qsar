The five field totals of the CMC benchmark (`run_cmc.py`): what each one is, which ones the model needs, and whether the field kernel adds to them. Same data, folds, selection rule and bootstrap as `run_cmc.py`; the intervals of the series test draw whole series.

| Field total | mean | standard deviation | correlation with formal charge | with clogP | with molar refractivity | with heavy atoms |
|---|---:|---:|---:|---:|---:|---:|
| electrostatic | 0.78 | 1.14 | +1.000 | +0.620 | +0.489 | +0.381 |
| steric | 5.97 | 2.68 | +0.419 | +0.584 | +0.991 | +0.984 |
| hydrophobic | 5.96 | 3.83 | +0.620 | +1.000 | +0.649 | +0.539 |
| hba | 1.89 | 2.10 | -0.326 | -0.314 | +0.457 | +0.589 |
| hbd | 0.48 | 0.80 | -0.052 | -0.477 | +0.027 | +0.089 |

| Model | training part, CV, random folds | training part, CV, series held out | the SurfPro test set | MAE, test set |
|---|---:|---:|---:|---:|
| field totals | +0.684 (0.609) | +0.613 (0.674) | +0.791 (0.508) | 0.383 |
| hydrophobic total alone | +0.153 (0.997) | +0.133 (1.009) | +0.105 (1.051) | 0.791 |
| field totals without electrostatic | +0.586 (0.698) | +0.476 (0.784) | +0.739 (0.567) | 0.433 |
| field totals without steric | +0.649 (0.642) | +0.574 (0.707) | +0.767 (0.537) | 0.419 |
| field totals without hydrophobic | +0.625 (0.663) | +0.523 (0.749) | +0.772 (0.530) | 0.409 |
| field totals without hba | +0.642 (0.648) | +0.597 (0.688) | +0.753 (0.553) | 0.420 |
| field totals without hbd | +0.629 (0.660) | +0.515 (0.754) | +0.716 (0.592) | 0.435 |
| field totals + Klevens descriptors | +0.721 (0.572) | +0.659 (0.633) | +0.785 (0.515) | 0.375 |
| invariant, cosine | +0.585 (0.699) | +0.516 (0.754) | +0.629 (0.677) | 0.544 |
| invariant + field totals | +0.718 (0.576) | +0.638 (0.652) | +0.805 (0.491) | 0.361 |
| invariant + field totals + Klevens descriptors | +0.741 (0.551) | +0.677 (0.616) | +0.800 (0.497) | 0.361 |

| Difference of q² or R² | Test | Mean [95 % interval] |
|---|---|---|
| invariant + field totals minus field totals | training part, CV, random folds | +0.042 [+0.030, +0.054] |
| invariant + field totals minus field totals | training part, CV, series held out | +0.034 [+0.009, +0.059] |
| invariant + field totals minus field totals | the SurfPro test set | +0.014 [-0.009, +0.037] |
| invariant + field totals minus invariant, cosine | training part, CV, random folds | +0.110 [+0.082, +0.139] |
| invariant + field totals minus invariant, cosine | training part, CV, series held out | +0.106 [+0.069, +0.142] |
| invariant + field totals minus invariant, cosine | the SurfPro test set | +0.176 [+0.095, +0.264] |
| invariant + field totals minus field totals + Klevens descriptors | training part, CV, random folds | +0.004 [-0.012, +0.021] |
| invariant + field totals minus field totals + Klevens descriptors | training part, CV, series held out | -0.012 [-0.051, +0.024] |
| invariant + field totals minus field totals + Klevens descriptors | the SurfPro test set | +0.019 [-0.017, +0.064] |
| invariant + field totals + Klevens descriptors minus field totals + Klevens descriptors | training part, CV, random folds | +0.028 [+0.017, +0.039] |
| invariant + field totals + Klevens descriptors minus field totals + Klevens descriptors | training part, CV, series held out | +0.025 [+0.003, +0.048] |
| invariant + field totals + Klevens descriptors minus field totals + Klevens descriptors | the SurfPro test set | +0.015 [-0.009, +0.043] |
| field totals minus invariant + eight counts | training part, CV, random folds | -0.062 [-0.091, -0.036] |
| field totals minus invariant + eight counts | training part, CV, series held out | +0.042 [-0.025, +0.114] |
| field totals minus invariant + eight counts | the SurfPro test set | -0.045 [-0.116, +0.010] |
| field totals minus eight counts | training part, CV, random folds | -0.001 [-0.032, +0.030] |
| field totals minus eight counts | training part, CV, series held out | +0.184 [+0.103, +0.272] |
| field totals minus eight counts | the SurfPro test set | -0.032 [-0.121, +0.032] |
| field totals minus Klevens refitted | training part, CV, random folds | +0.208 [+0.162, +0.252] |
| field totals minus Klevens refitted | training part, CV, series held out | +0.177 [+0.107, +0.246] |
| field totals minus Klevens refitted | the SurfPro test set | +0.269 [+0.160, +0.393] |
| hydrophobic total alone minus field totals | training part, CV, random folds | -0.535 [-0.584, -0.487] |
| hydrophobic total alone minus field totals | training part, CV, series held out | -0.493 [-0.561, -0.423] |
| hydrophobic total alone minus field totals | the SurfPro test set | -0.686 [-0.841, -0.526] |
| field totals + Klevens descriptors minus field totals | training part, CV, random folds | +0.037 [+0.022, +0.054] |
| field totals + Klevens descriptors minus field totals | training part, CV, series held out | +0.047 [+0.016, +0.079] |
| field totals + Klevens descriptors minus field totals | the SurfPro test set | -0.006 [-0.044, +0.025] |
| field totals without electrostatic minus field totals | training part, CV, random folds | -0.091 [-0.117, -0.066] |
| field totals without electrostatic minus field totals | training part, CV, series held out | -0.119 [-0.175, -0.068] |
| field totals without electrostatic minus field totals | the SurfPro test set | -0.052 [-0.100, -0.014] |
| field totals without steric minus field totals | training part, CV, random folds | -0.035 [-0.050, -0.021] |
| field totals without steric minus field totals | training part, CV, series held out | -0.039 [-0.065, -0.016] |
| field totals without steric minus field totals | the SurfPro test set | -0.024 [-0.052, +0.001] |
| field totals without hydrophobic minus field totals | training part, CV, random folds | -0.058 [-0.074, -0.043] |
| field totals without hydrophobic minus field totals | training part, CV, series held out | -0.075 [-0.105, -0.046] |
| field totals without hydrophobic minus field totals | the SurfPro test set | -0.019 [-0.077, +0.044] |
| field totals without hba minus field totals | training part, CV, random folds | -0.042 [-0.060, -0.024] |
| field totals without hba minus field totals | training part, CV, series held out | -0.023 [-0.051, +0.005] |
| field totals without hba minus field totals | the SurfPro test set | -0.038 [-0.081, -0.006] |
| field totals without hbd minus field totals | training part, CV, random folds | -0.043 [-0.064, -0.022] |
| field totals without hbd minus field totals | training part, CV, series held out | -0.086 [-0.143, -0.038] |
| field totals without hbd minus field totals | the SurfPro test set | -0.075 [-0.164, -0.010] |

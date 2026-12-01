# A pretrained 3D representation as a kernel view (plan item ND8)

A Gaussian kernel on the pooled, rotation-invariant hidden states of the potential UMA (`uma-s-1p2p1`, task `omol`; 384 numbers per molecule), which was trained on other data and is not trained again, is stacked under the field kernels and gets a weight by the evidence (plan item E6). The protocol is that of plan item ND7: the weights and the ridge by the evidence on the whole set, ten folds, the same folds for every variant. The sets are the eight Sutherland series and 2,000 molecules of COMPAS-1D. *invariant* is the rotation-invariant autocorrelation kernel of plan item C5, *graph* the graph neural tangent kernel of plan item ND7.

## The kernel-correlation check (plan item EC5)

The correlation of two kernels over all pairs of two different molecules, after both are normalised to a diagonal of one. The kernels of the fields and of the views are summed with equal weights, so no fit enters. A value near one means that the view adds no new description.

| Set | pretrained against fields | pretrained against fields + invariant | pretrained against fields + graph | pretrained against invariant | pretrained against graph | invariant against fields | graph against fields |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACE | 0.279 | 0.318 | 0.305 | 0.307 | 0.593 | 0.258 | 0.163 |
| AChE | 0.486 | 0.520 | 0.506 | 0.541 | 0.587 | 0.779 | 0.093 |
| BZR | 0.513 | 0.492 | 0.558 | 0.260 | 0.889 | 0.649 | 0.536 |
| COX2 | 0.186 | 0.207 | 0.217 | 0.233 | 0.721 | 0.735 | 0.161 |
| DHFR | 0.215 | 0.266 | 0.255 | 0.401 | 0.780 | 0.459 | 0.131 |
| GPB | 0.330 | 0.448 | 0.367 | 0.613 | 0.666 | 0.560 | 0.289 |
| THER | 0.459 | 0.525 | 0.495 | 0.634 | 0.696 | 0.714 | 0.310 |
| THR | 0.551 | 0.608 | 0.590 | 0.647 | 0.536 | 0.782 | 0.313 |
| COMPAS-1D | 0.191 | 0.346 | 0.198 | 0.401 | 0.608 | 0.331 | 0.280 |

## Test R² of every variant

Cross-validated $q^2$ from the same ten folds. The last column is the mean over the eight Sutherland series.

| Variant | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | COMPAS-1D | Mean of the Sutherland series |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fields | +0.688 | +0.587 | +0.401 | +0.565 | +0.641 | +0.604 | +0.462 | +0.723 | +0.439 | +0.584 |
| fields + invariant | +0.720 | +0.611 | +0.569 | +0.599 | +0.667 | +0.610 | +0.477 | +0.726 | +0.904 | +0.622 |
| fields + graph | +0.692 | +0.611 | +0.413 | +0.566 | +0.712 | +0.605 | +0.468 | +0.728 | +0.908 | +0.599 |
| fields + pretrained | +0.705 | +0.613 | +0.481 | +0.593 | +0.672 | +0.611 | +0.463 | +0.721 | +0.987 | +0.608 |
| fields + invariant + pretrained | +0.731 | +0.616 | +0.563 | +0.627 | +0.689 | +0.614 | +0.479 | +0.720 | +0.987 | +0.630 |
| fields + pretrained, sum | +0.702 | +0.628 | +0.487 | +0.580 | +0.647 | +0.621 | +0.469 | +0.722 | - | +0.607 |
| fields + pretrained, half width | +0.701 | +0.615 | +0.468 | +0.598 | +0.649 | +0.619 | +0.461 | +0.717 | - | +0.603 |
| fields + pretrained, double width | +0.704 | +0.598 | +0.495 | +0.578 | +0.699 | +0.608 | +0.468 | +0.727 | - | +0.610 |

## Paired differences

Difference of the absolute error of the cross-validated predictions on the same molecules, in units of the activity (for COMPAS-1D in eV), with a 95 % bootstrap interval over the molecules. A negative value means that the first variant has the smaller error.

| Number | Comparison | ACE | AChE | BZR | COX2 | DHFR | GPB | THER | THR | COMPAS-1D | Sets better | Sets worse |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | fields + pretrained against fields + invariant | +0.058 [-0.008, +0.122] | +0.003 [-0.042, +0.044] | +0.049 [+0.005, +0.089] | -0.015 [-0.042, +0.012] | +0.011 [-0.014, +0.036] | +0.003 [-0.022, +0.030] | +0.025 [-0.003, +0.057] | -0.008 [-0.023, +0.008] | -0.064 [-0.068, -0.061] | 1 | 1 |
| 2 | fields + pretrained against fields | -0.015 [-0.078, +0.044] | -0.013 [-0.058, +0.028] | -0.030 [-0.061, +0.002] | -0.037 [-0.058, -0.018] | -0.016 [-0.038, +0.007] | +0.005 [-0.021, +0.034] | -0.004 [-0.026, +0.020] | -0.012 [-0.028, +0.005] | -0.208 [-0.216, -0.201] | 2 | 0 |
| 3 | fields + pretrained against fields + graph | -0.016 [-0.058, +0.028] | -0.002 [-0.042, +0.038] | -0.029 [-0.057, +0.000] | -0.038 [-0.057, -0.018] | +0.025 [+0.005, +0.045] | +0.005 [-0.019, +0.031] | +0.001 [-0.018, +0.022] | -0.008 [-0.024, +0.008] | -0.062 [-0.065, -0.058] | 2 | 1 |
| 4 | fields + invariant + pretrained against fields + invariant | -0.009 [-0.053, +0.034] | -0.003 [-0.042, +0.034] | +0.006 [-0.020, +0.031] | -0.035 [-0.053, -0.017] | +0.015 [-0.014, +0.045] | +0.007 [-0.017, +0.035] | -0.004 [-0.022, +0.017] | -0.009 [-0.024, +0.006] | -0.065 [-0.068, -0.061] | 2 | 0 |
| 5 | fields + graph against fields + invariant | +0.075 [+0.019, +0.128] | +0.005 [-0.019, +0.031] | +0.078 [+0.037, +0.115] | +0.022 [+0.003, +0.043] | -0.014 [-0.038, +0.010] | -0.001 [-0.012, +0.010] | +0.024 [-0.001, +0.051] | +0.000 [-0.007, +0.009] | -0.003 [-0.006, +0.001] | 0 | 3 |
| 6 | fields + pretrained, sum against fields + pretrained | +0.005 [-0.050, +0.062] | -0.012 [-0.065, +0.039] | -0.011 [-0.044, +0.024] | +0.012 [-0.004, +0.028] | +0.016 [-0.002, +0.034] | -0.019 [-0.083, +0.047] | -0.001 [-0.043, +0.044] | +0.023 [+0.002, +0.043] | - | 0 | 1 |
| 7 | fields + pretrained, half width against fields + pretrained | +0.002 [-0.027, +0.030] | +0.001 [-0.025, +0.024] | +0.001 [-0.015, +0.016] | -0.003 [-0.012, +0.006] | +0.013 [-0.001, +0.026] | -0.006 [-0.021, +0.007] | +0.001 [-0.023, +0.026] | +0.004 [-0.007, +0.015] | - | 0 | 0 |
| 8 | fields + pretrained, double width against fields + pretrained | +0.010 [-0.020, +0.041] | +0.007 [-0.014, +0.030] | -0.005 [-0.032, +0.023] | +0.016 [+0.006, +0.026] | -0.011 [-0.025, +0.004] | +0.002 [-0.008, +0.011] | -0.001 [-0.011, +0.009] | +0.000 [-0.008, +0.009] | - | 0 | 1 |

## The share of the pretrained view in the joint kernel

The weight times the scale of the term, divided by the sum over the terms.

| Set | In fields + pretrained | In fields + invariant + pretrained | Of the invariant kernel in fields + invariant | Of the graph kernel in fields + graph |
|---|---:|---:|---:|---:|
| ACE | 25% | 18% | 24% | 24% |
| AChE | 11% | 10% | 8% | 19% |
| BZR | 41% | 10% | 6% | 20% |
| COX2 | 17% | 13% | 29% | 7% |
| DHFR | 29% | 18% | 32% | 95% |
| GPB | 10% | 10% | 7% | 17% |
| THER | 8% | 8% | 16% | 13% |
| THR | 1% | 1% | 3% | 6% |
| COMPAS-1D | 99% | 98% | 100% | 100% |

## The gate

*fields + pretrained* must have a smaller absolute error than *fields + invariant* on COMPAS-1D and on DHFR, with an interval that excludes zero on both.

| Set | Difference of the absolute error | Gate |
|---|---:|---|
| COMPAS-1D | -0.0644 [-0.0679, -0.0609] | met |
| DHFR | +0.0108 [-0.0137, +0.0357] | not met |

The gate is not met.

# Denoising, variational and semi-supervised field autoencoders (item E11)

COMPAS-1D, the model of record, the random0 split of 6,942 / 868 / 868 molecules. Every autoencoder has 16 code dimensions and 32 pseudo-atoms. Errors are in eV. Intervals are 95 % bootstrap intervals over the 868 test molecules (2000 draws).

## The autoencoders

Error of the field reconstruction on the test molecules, relative to the size of the field. The last column gives the same error when the input is a corrupted copy (atoms removed with probability 0.1, atoms moved by 0.1 A) and the target is the clean field.

| Model | Weight of the prior | Validation error | Test error | Test error, corrupted input | Distance of the code to the prior | Epochs |
|---|---|---|---|---|---|---|
| plain | 0 | 0.0838 | 0.0832 | 0.1719 | 0.00 | 150 |
| denoising | 0 | 0.0977 | 0.0963 | 0.1183 | 0.00 | 150 |
| variational 0.0001 | 0.0001 | 0.0845 | 0.0830 | 0.1705 | 41.12 | 150 |
| variational 0.001 | 0.001 | 0.1049 | 0.1042 | 0.1777 | 18.61 | 150 |
| variational 0.01 | 0.01 | 0.2076 | 0.2101 | 0.2505 | 5.02 | 150 |

The variational model judged below is `variational 0.0001`: the largest weight whose validation error is at most 1.2 times that of the plain autoencoder.

## Version (ii): denoising

Kernel ridge regression on 2000 training molecules, the ridge chosen on the validation molecules, the gap predicted for the test molecules. 'Decoded' means that every molecule is replaced by the pseudo-atoms its code decodes to.

| Fields used by the model | Mean absolute error | Root mean squared error | Correlation of its kernel with the raw kernel |
|---|---|---|---|
| raw fields | 0.1454 | 0.1884 | - |
| decoded, plain autoencoder | 0.1703 | 0.2355 | 0.997 |
| decoded, denoising autoencoder | 0.1756 | 0.2418 | 0.993 |

| Comparison (difference in mean absolute error) | Value and interval |
|---|---|
| denoising decoded minus raw (the gate) | +0.0303 [+0.0184, +0.0430] |
| plain decoded minus raw | +0.0249 [+0.0135, +0.0369] |
| denoising decoded minus plain decoded | +0.0054 [-0.0030, +0.0138] |

**Gate (ii): not met.**

## Version (iii): variational

**(c1) Samples.** 500 codes decoded, then the largest cosine overlap of the decoded field with any of the 6,942 training fields.

| Source of the code | Mean of the largest cosine overlap | Smallest distance between two pseudo-atoms (A) |
|---|---|---|
| fitted Gaussian | 0.961 | 0.09 |
| reconstructed test molecules | 0.983 | - |
| variational prior | 0.970 | 0.14 |

Variational prior minus fitted Gaussian: +0.009 [+0.007, +0.010]. **(c1) met.**

**(c2) Steering.** 100 validation molecules, 20 steps of length 0.1 in the code, matched to the 868 test molecules. Mean measured gap (eV) of the matched library molecule:

| Code that is decoded and matched | Mean measured gap | Mean cosine overlap with the match | Different library molecules matched |
|---|---|---|---|
| unmoved | 3.197 | 0.972 | 94 |
| steered along the gradient | 3.120 | 0.964 | 94 |
| moved in a random direction | 3.214 | 0.967 | 94 |

The molecules the steps start from have a mean gap of 3.184 eV. Mean of the gap the kernel model predicts for the decoded field: 3.140 before and 1.591 after the steps.

| Comparison (difference in measured gap of the match) | Value and interval |
|---|---|
| steered minus unmoved (the gate) | -0.076 [-0.134, -0.020] |
| random direction minus unmoved | +0.018 [-0.040, +0.079] |
| steered minus random direction | -0.094 [-0.170, -0.022] |

**(c2) met. Gate (iii): met.**

## Version (iv): the code as one more kernel view

Labels are given to a random part of the training molecules, 10 draws of each size; the others are unlabelled. Mean absolute error on the test molecules (eV), averaged over the draws.

| Labelled molecules | Model | Mean absolute error | Share of the code view in the kernel | Difference to fields only |
|---|---|---|---|---|
| 200 | fields | 0.1993 | - | - |
| 200 | fields + code, plain | 0.1890 | 55.2% | -0.0103 [-0.0126, -0.0078] |
| 200 | fields + code, variational | 0.1864 | 62.8% | -0.0129 [-0.0158, -0.0100] |
| 200 | control: fields + Gaussian of the field distance | 0.1812 | 88.4% | -0.0180 [-0.0219, -0.0140] |
| 200 | control: fields + Gaussian of kernel PCA coordinates | 0.1846 | 77.4% | -0.0146 [-0.0182, -0.0108] |
| 1000 | fields | 0.1627 | - | - |
| 1000 | fields + code, plain | 0.1455 | 50.9% | -0.0172 [-0.0225, -0.0120] |
| 1000 | fields + code, variational | 0.1390 | 50.7% | -0.0237 [-0.0293, -0.0182] |
| 1000 | control: fields + Gaussian of the field distance | 0.1273 | 83.7% | -0.0354 [-0.0415, -0.0294] |
| 1000 | control: fields + Gaussian of kernel PCA coordinates | 0.1347 | 59.1% | -0.0280 [-0.0340, -0.0223] |

The two controls use no autoencoder. 'Gaussian of the field distance' is a Gaussian kernel on the distance between two fields in the field space. 'Gaussian of kernel PCA coordinates' is a Gaussian kernel on the first 16 principal coordinates of the training molecules. In both, the Gaussian kernel is mixed with the joint kernel of record in the same way as the code view.

**Gate (iv): met** (the plain code view, at both label sizes). Both controls gain more than the code view does, so the gain is not something the autoencoder learned.



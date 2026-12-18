# Polymers: infrared spectrum and other properties than Tg (SP1, half b, follow-up)

Whole polymers are held out (5 folds, 20 repeats). Differences are in units of the standard deviation (sd) of the property, with a 95 % interval over the polymers. Several values of the table look like model output and not like measurements (a stated uncertainty, negative strengths).

## Error of every description (mean absolute error as a share of the sd)

| Property | Polymers | sd | Mean of the training part | Spectrum | Fingerprint | Element counts | Spectrum and fingerprint |
|---|---|---|---|---|---|---|---|
| Tm | 127 | 96.5 | 0.826 | 0.722 | 0.597 | 0.678 | 0.618 |
| Tm without an uncertainty | 67 | 107 | 0.866 | 0.674 | 0.601 | 0.663 | 0.617 |
| Td | 60 | 72.6 | 0.804 | 0.761 | 0.713 | 0.728 | 0.738 |
| tensile strength | 58 | 32.7 | 0.738 | 0.734 | 0.721 | 0.758 | 0.737 |
| Young's modulus | 60 | 1.26e+03 | 0.770 | 0.774 | 0.603 | 0.726 | 0.626 |
| CO2 permeability (log10) | 60 | 1.15 | 0.816 | 0.617 | 0.627 | 0.708 | 0.596 |
| O2 permeability (log10) | 60 | 1.08 | 0.812 | 0.670 | 0.635 | 0.700 | 0.619 |

## Differences (first minus second, as a share of the sd)

| Property | Spectrum minus mean | Spectrum minus element counts | Spectrum with fingerprint minus fingerprint | Reading |
|---|---|---|---|---|
| Tm | -0.104 [-0.178, -0.028] | +0.045 [-0.031, +0.114] | +0.021 [-0.002, +0.044] | carries; does not reach the counts; does not add to the fingerprint |
| Tm without an uncertainty | -0.192 [-0.316, -0.072] | +0.011 [-0.081, +0.104] | +0.016 [-0.036, +0.067] | carries; reaches the counts; does not add to the fingerprint |
| Td | -0.042 [-0.155, +0.074] | +0.034 [-0.075, +0.138] | +0.025 [-0.036, +0.087] | does not carry; reaches the counts; does not add to the fingerprint |
| tensile strength | -0.004 [-0.090, +0.084] | -0.024 [-0.088, +0.035] | +0.016 [-0.034, +0.067] | does not carry; reaches the counts; does not add to the fingerprint |
| Young's modulus | +0.004 [-0.094, +0.100] | +0.047 [-0.041, +0.135] | +0.024 [-0.003, +0.050] | does not carry; does not reach the counts; does not add to the fingerprint |
| CO2 permeability (log10) | -0.198 [-0.329, -0.068] | -0.091 [-0.183, -0.008] | -0.031 [-0.112, +0.050] | carries; beats the counts; does not add to the fingerprint |
| O2 permeability (log10) | -0.142 [-0.278, -0.013] | -0.030 [-0.125, +0.056] | -0.016 [-0.095, +0.063] | carries; reaches the counts; does not add to the fingerprint |

## Over all sets

Of 7 sets: the spectrum carries the property in 4; it reaches or beats the element counts in 5; it adds to the fingerprint in 0; the fingerprint is the best single description in 6.

Run time 36 s.

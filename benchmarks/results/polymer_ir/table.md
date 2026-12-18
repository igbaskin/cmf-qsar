# Polymers: infrared spectrum and glass transition temperature (SP1, half b)

127 polymers with 847 measured spectra; the standard deviation of Tg is 81.4 K. Whole polymers are held out (5 folds, 20 repeats). Errors in K.

## Error of every description

| Description | Mean absolute error (K) | Root mean square error (K) |
|---|---|---|
| mean of the training part | 64.3 | 82.1 |
| spectrum | 51.6 | 66.4 |
| fingerprint | 44.5 | 59.6 |
| composition | 50.5 | 64.2 |
| spectrum and fingerprint | 45.0 | 59.7 |

## Differences in the mean absolute error (first minus second, 95 % interval over the polymers)

| Comparison | Difference |
|---|---|
| spectrum minus mean of the training part | -12.6 K [-19.6, -5.8] |
| fingerprint minus mean of the training part | -19.8 K [-26.5, -13.2] |
| spectrum minus fingerprint | +7.1 K [+1.6, +12.5] |
| spectrum minus composition (element counts) | +1.1 K [-5.1, +7.4] |
| composition minus fingerprint | +6.0 K [-0.2, +12.3] |
| spectrum with fingerprint minus fingerprint | +0.5 K [-3.2, +4.3] |

## The same polymer on both sides of a split

With the 847 spectra as units, the mean absolute error of the spectrum is 28.2 K with random folds and 52.5 K with whole polymers held out.

## The gate

The spectrum alone against the composition descriptor: reaches. The spectrum with the fingerprint does not add to the fingerprint. The gate is met.

Run time 196 s.

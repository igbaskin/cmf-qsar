# Butter: calibration transfer between a benchtop and three handheld instruments (SP5)

99 butters, 66 to fit and 33 to test in every one of 20 splits; 250 points, 1102 to 1600 nm. Errors are the root mean square error divided by the standard deviation of the property.

## What differs between two instruments (fitted on the mean spectra)

| Pair | Shift of the axis (nm) | Difference in width (nm) | Difference per sample, rms | After the mean difference | After offset, gain and slope per sample |
|---|---|---|---|---|---|
| benchtop DS2500 and handheld Aurora | 0.40 | -4.0 | 0.0997 | 0.0687 | 0.0018 |
| benchtop DS2500 and handheld ISC | 0.60 | 8.0 | 0.1105 | 0.0663 | 0.0043 |
| benchtop DS2500 and handheld JDSU | -1.90 | 12.0 | 0.0948 | 0.0283 | 0.0026 |
| handheld Aurora and handheld ISC | 0.20 | 8.0 | 0.1733 | 0.0808 | 0.0042 |
| handheld Aurora and handheld JDSU | -2.30 | 16.0 | 0.0954 | 0.0851 | 0.0022 |
| handheld ISC and handheld JDSU | -2.70 | 16.0 | 0.1718 | 0.0741 | 0.0042 |

A positive width means that the second instrument is the coarser one.

## Within one instrument (kernel ridge on the slopes, as measured)

| Instrument | Moisture (%) | Fat (%) | C16:0 (%) | C18:1 (%) | S SFA (%) |
|---|---|---|---|---|---|
| benchtop DS2500 | 0.710 | 1.763 | 1.048 | 0.658 | 1.126 |
| handheld Aurora | 0.762 | 1.874 | 0.999 | 0.673 | 1.148 |
| handheld ISC | 2.160 | 2.238 | 6.158 | 4.649 | 6.183 |
| handheld JDSU | 0.795 | 1.994 | 1.025 | 0.685 | 1.043 |

## Crossing, averaged over the 12 crossings (error / sd)

| Property | PLS as measured | Ours: centred, shift fitted | Ours with widths fitted | PLS with PDS, 8 standards | PLS with PDS, 16 standards |
|---|---|---|---|---|---|
| Moisture (%) | 4.116 | 1.188 | 2.608 | 1.623 | 1.184 |
| Fat (%) | 3.650 | 1.310 | 1.505 | 1.326 | 1.059 |
| C16:0 (%) | 10.189 | 1.982 | 5.764 | 1.930 | 1.409 |
| C18:1 (%) | 7.475 | 1.604 | 7.546 | 1.733 | 1.298 |
| S SFA (%) | 6.844 | 1.422 | 5.672 | 1.548 | 1.192 |

## Fitted difference in width for every crossing (nm, mean over the splits)

| Source to target | Width |
|---|---|
| benchtop DS2500 to handheld Aurora | -4.0 (sd 0.0) |
| benchtop DS2500 to handheld ISC | +8.0 (sd 0.0) |
| benchtop DS2500 to handheld JDSU | +12.0 (sd 0.0) |
| handheld Aurora to benchtop DS2500 | +4.0 (sd 0.0) |
| handheld Aurora to handheld ISC | +8.0 (sd 0.0) |
| handheld Aurora to handheld JDSU | +16.0 (sd 0.0) |
| handheld ISC to benchtop DS2500 | -8.0 (sd 0.0) |
| handheld ISC to handheld Aurora | -8.0 (sd 0.0) |
| handheld ISC to handheld JDSU | +16.0 (sd 0.0) |
| handheld JDSU to benchtop DS2500 | -12.0 (sd 0.0) |
| handheld JDSU to handheld Aurora | -15.8 (sd 0.9) |
| handheld JDSU to handheld ISC | -16.0 (sd 0.0) |

## The two parts of the claim

(a) Ours against PLS with PDS on 8 standards, 60 cells: 23 below, 28 within, 9 above; 40 or more below or within are needed: supported.
Against PLS as measured: 56 below, 4 within, 0 above.

(b) Widths fitted against ours: 50 cells have a fitted width of 8 nm or more; the mean ratio of the errors there is 3.610 and 6 % of those cells are below; over all 60 cells the mean ratio is 3.156. The step hurts.

Run time 1216 s.

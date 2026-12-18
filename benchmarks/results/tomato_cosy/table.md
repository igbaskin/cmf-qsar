# Tomato extracts: 2D proton correlation spectra (SP4)

10 repeats; the maps are cut to 0.8-4.5 ppm.  Peaks per map (mean, fewest, most): MTBLS131 193 (76-241); MTBLS132 171 (149-190).

## Stage of development, whole trusses held out (balanced accuracy)

| Study | Peak lists, kernel | Peak lists, PLS-DA | Bins, kernel | Bins, PLS-DA | Map as measured, PLS-DA | Peak kernel minus bins PLS-DA (95 % interval) | Verdict |
|---|---|---|---|---|---|---|---|
| MTBLS131 | 0.769 | 0.753 | 0.778 | 0.725 | 0.783 | +0.044 [-0.161, +0.253] | matches |
| MTBLS132 | 0.878 | 0.961 | 0.872 | 0.797 | 0.806 | +0.081 [-0.064, +0.269] | matches |

## PLS-DA at every single bin size (stage, balanced accuracy)

| Study | 0.02 ppm | 0.04 ppm | 0.08 ppm | 0.16 ppm | 0.32 ppm |
|---|---|---|---|---|---|
| MTBLS131 | 0.717 | 0.775 | 0.781 | 0.731 | 0.789 |
| MTBLS132 | 0.567 | 0.658 | 0.808 | 0.817 | 0.844 |

## Seconds to compute the kernels (all samples of the study)

| Study | Peak lists (6 widths) | Bins 0.02 ppm | Bins 0.04 ppm | Bins 0.08 ppm | Bins 0.16 ppm | Bins 0.32 ppm |
|---|---|---|---|---|---|---|
| MTBLS131 | 11.51 | 1.39 | 1.27 | 1.13 | 1.12 | 0.98 |
| MTBLS132 | 10.77 | 0.61 | 0.49 | 0.43 | 0.42 | 0.32 |

## Null: stages shuffled inside every truss, the same folds (chance is 0.25)

| Study | Peak lists, kernel | Bins, PLS-DA |
|---|---|---|
| MTBLS131 | 0.244 | 0.217 |
| MTBLS132 | 0.217 | 0.178 |

## Truss, whole groups held out (below chance by design; see the text)

| Study | Peak lists, kernel | Peak lists, PLS-DA | Bins, kernel | Bins, PLS-DA |
|---|---|---|---|---|
| MTBLS131 | 0.194 | 0.153 | 0.100 | 0.183 |
| MTBLS132 | 0.111 | 0.042 | 0.092 | 0.108 |

## Fitted at one field, used at the other (stage, a truss not seen)

| Direction | Peak lists, kernel | Peak lists, PLS-DA | Bins, kernel | Bins, PLS-DA | Peak kernel minus bins PLS-DA (95 % interval) | Verdict |
|---|---|---|---|---|---|---|
| 500 to 700 MHz | 0.431 | 0.375 | 0.458 | 0.419 | +0.011 [-0.150, +0.219] | matches |
| 700 to 500 MHz | 0.353 | 0.272 | 0.456 | 0.511 | -0.158 [-0.478, +0.156] | loses |

## Descriptions chosen most often (stage, within a field)

* MTBLS131: peaks|kernel -> peaks 0.01x3|plain; peaks|pls -> peaks 0.01x3|plain; bins|kernel -> bins 0.32|cosine; bins|pls -> bins 0.04|cosine; map as measured|pls -> map as measured|plain; bins 0.02|pls -> bins 0.02|cosine; bins 0.04|pls -> bins 0.04|cosine; bins 0.08|pls -> bins 0.08|cosine; bins 0.16|pls -> bins 0.16|cosine; bins 0.32|pls -> bins 0.32|cosine
* MTBLS132: peaks|kernel -> peaks 0.08x1|cosine; peaks|pls -> peaks 0.08x1|plain; bins|kernel -> bins 0.32|cosine; bins|pls -> bins 0.08|plain; map as measured|pls -> map as measured|plain; bins 0.02|pls -> bins 0.02|cosine; bins 0.04|pls -> bins 0.04|cosine; bins 0.08|pls -> bins 0.08|cosine; bins 0.16|pls -> bins 0.16|cosine; bins 0.32|pls -> bins 0.32|cosine

Run time 303 s.

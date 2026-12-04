# Guests of synthetic cavity hosts (plan item SC4)

87 guests of 8 hosts, from the SAMPL6 to SAMPL9 answer sheets (`examples/hostguest/`). Each guest is held out once. The error is the squared difference in log10 K between the prediction and the measurement; the host level is removed first (the mean of the training guests of the same host). Ridge 0.1, fixed before the run.

## Result: all hosts together, one model

| Model | Mean squared error | Root mean squared error | Share of the error of the host mean removed |
|---|---:|---:|---:|
| Mean of the host (no model) | 1.788 | 1.337 | +0 % |
| Heavy-atom count, one line | 1.815 | 1.347 | -1 % |
| Atom-type counts | 1.956 | 1.399 | -9 % |
| Five fields | 1.580 | 1.257 | +12 % |
| Five fields and water probe | 1.572 | 1.254 | +12 % |
| Water probe alone | 1.742 | 1.320 | +3 % |

## The gate

| Question | Difference in mean squared error (95 % interval) | Rule | Answer |
|---|---:|---|---|
| Water probe added to the five fields | -0.008 [-0.089, +0.065] | helps: interval below zero; does not help: interval inside +/-10 % of the error of the five fields (+/-0.158) | **does not help** |
| Five fields against the heavy-atom count | -0.235 [-0.654, +0.235] | better: interval below zero | **not shown better** |
| Five fields against atom-type counts (not part of the gate) | -0.376 [-0.827, +0.104] | | |

## One model for each host (no assumption about the other hosts)

| Model | Mean squared error | Share of the error of the host mean removed |
|---|---:|---:|
| Mean of the host (no model) | 1.788 | +0 % |
| Heavy-atom count, one line | 2.161 | -21 % |
| Atom-type counts | 1.838 | -3 % |
| Five fields | 1.415 | +21 % |
| Five fields and water probe | 1.407 | +21 % |
| Water probe alone | 1.426 | +20 % |

Water probe added to the five fields, within host: -0.008 [-0.109, +0.092], **does not help** (reported; only the pooled measurement decides).

## Host by host (all hosts together, one model)

| Host | Guests | log K range | Error of the host mean | Error of the heavy-atom count | Error of the five fields | Error of the five fields and water probe |
|---|---:|---|---:|---:|---:|---:|
| OA | 14 | 3.37 to 6.05 | 0.934 | 0.858 | 0.931 | 0.994 |
| TEMOA | 12 | 3.03 to 6.17 | 1.086 | 1.025 | 0.636 | 0.657 |
| exo-OA | 7 | 0.95 to 5.62 | 3.160 | 3.099 | 2.364 | 2.232 |
| TEETOA | 4 | 2.43 to 3.79 | 0.422 | 0.449 | 0.285 | 0.247 |
| CB8 | 14 | 4.72 to 9.92 | 1.747 | 2.194 | 1.501 | 1.535 |
| CB8 drugs | 7 | 5.18 to 10.32 | 3.838 | 3.894 | 4.262 | 4.276 |
| TrimerTrip | 16 | 4.49 to 8.70 | 1.852 | 1.741 | 1.001 | 1.019 |
| WP6 | 13 | 3.96 to 7.95 | 1.901 | 1.864 | 2.478 | 2.355 |

## Other ridge values (mean squared error, all hosts together)

| Ridge | Five fields | Five fields and water probe | Heavy-atom count |
|---:|---:|---:|---:|
| 0.1 | 1.580 | 1.572 | 1.815 |
| 0.01 | 2.110 | 2.029 | 1.815 |
| 1 | 1.505 | 1.494 | 1.815 |

For scale: the paired differences between the two field models have a standard deviation of 0.369, so with 87 guests a difference of about 0.078 in the mean squared error is the smallest that this set can resolve.

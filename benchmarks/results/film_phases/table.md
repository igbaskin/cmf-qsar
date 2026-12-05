# Is the film of a battery inside the domain of the hop model? (plan item BT13, part b)

The model: a random forest on the field description of a hop, fitted to 1652 hops of 852 crystals of nebDFT2k. The reference: a nudged elastic band with VASP (PBE) for the vacancy hop of lithium in a supercell of each phase. The deviation is the spread of the trees, multiplied by the factor that gives the z values of the held-out hops a root mean square of one.

* Arm *fields*: factor 1.07; on the held-out hops of nebDFT2k the mean absolute error is 0.228 eV and 96 % of the barriers lie within 2 deviations.
* Arm *fields with bond-valence barrier*: factor 1.05; on the held-out hops of nebDFT2k the mean absolute error is 0.222 eV and 97 % of the barriers lie within 2 deviations.

| Hop | Length (A) | Bond-valence barrier here (eV) | VASP barrier (eV) | Band converged | Predicted, fields (eV) | Deviation (eV) | z | Predicted, with bond-valence (eV) | z |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| LiF hop 1 | 2.89 | 0.45 | 0.624 | yes | 0.656 | 0.618 | -0.05 | 0.700 | -0.11 |
| Li2O hop 1 | 2.33 | 0.17 | 0.230 | yes | 0.978 | 0.668 | -1.12 | 0.771 | -0.83 |
| Li2CO3 hop 1 | 2.66 | 0.37 | 0.599 | yes | 0.422 | 0.218 | +0.81 | 0.310 | +1.38 |
| Li2CO3 hop 2 | 2.99 | 0.23 | 0.276 | yes | 0.416 | 0.233 | -0.60 | 0.323 | -0.22 |
| Li2CO3 hop 3 | 3.08 | 0.23 | 0.116 | yes | 0.480 | 0.280 | -1.30 | 0.362 | -0.91 |

## The gate

| Arm | Hops used | Mean absolute error (eV) | Root mean square of z | Largest |z| | Rank correlation | Answer |
|---|---:|---:|---:|---:|---:|---|
| fields | 5 | 0.292 | 0.89 | 1.30 | -0.10 | inside the domain |
| fields with bond-valence barrier | 5 | 0.240 | 0.84 | 1.38 | -0.20 | inside the domain |

Rule: inside the domain if every |z| is at most 2 and the root mean square is at most 1.5; outside if any |z| is above 3 or the root mean square is above 2; not decided otherwise. The gate is the arm *fields*. The model's own mean absolute error on held-out hops is 0.212 eV.

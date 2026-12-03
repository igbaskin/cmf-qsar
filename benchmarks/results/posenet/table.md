# A network that predicts the pose of a molecule in the frame of its series (ND6)

The protocol of plan item C1: the held-out ligands of 16 FEP sets are scrambled to a random rigid pose and each method recovers the pose; RMSD to the crystal pose without superposition (symmetry-aware, heavy atoms). `search` is the full search of C1 (20 restarts, any orientation). `net` is the raw network pose, `refine` the network pose after a short local search, `pipeline` the network and the refinement where the network trusts its pose, and the full search elsewhere. `mcs` is the substructure superposition of C1, for comparison. Seconds include featurising the molecule.

## The pooled model

Trained on 1,227 molecules of 88 series (21,158 ordered pairs of two molecules of one series), 121 validation molecules, 25 epochs, 45 minutes. On the validation molecules the raw network pose is within 1 A for 100% (median 0.10 A). The confidence threshold is 0.4194; it trusts 100% of the validation molecules, 100% of them within 1 A.

## The pooled model (the gate)

16 sets, 140 held-out ligands.

| method | molecules | median RMSD (A) | within 1 A | within 2 A | seconds per molecule |
|---|---:|---:|---:|---:|---:|
| scrambled | 140 | 5.22 | 0% | 0% | 0.00 |
| mcs | 140 | 0.10 | 94% | 99% | 0.39 |
| search | 140 | 0.10 | 100% | 100% | 3.03 |
| net | 140 | 0.10 | 99% | 100% | 0.01 |
| refine | 140 | 0.10 | 100% | 100% | 0.46 |
| pipeline | 140 | 0.10 | 100% | 100% | 0.46 |

| set | n | search within 1 A | net within 1 A | pipeline within 1 A | trusted | search s | pipeline s | R2pred search | R2pred pipeline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| syk | 13 | 100% | 100% | 100% | 100% | 4.80 | 0.78 | -0.363 | -0.363 |
| hif2a | 11 | 100% | 100% | 100% | 100% | 2.31 | 0.32 | +0.578 | +0.578 |
| bace | 11 | 100% | 100% | 100% | 100% | 4.09 | 0.52 | +0.256 | +0.256 |
| pde10 | 10 | 100% | 90% | 100% | 100% | 4.67 | 0.61 | -0.609 | -0.609 |
| bace_hunt | 10 | 100% | 100% | 100% | 100% | 3.55 | 0.48 | +0.374 | +0.374 |
| pfkfb3 | 10 | 100% | 100% | 100% | 100% | 2.96 | 0.48 | +0.584 | +0.584 |
| cdk8 | 9 | 100% | 100% | 100% | 100% | 2.79 | 0.56 | +0.268 | +0.268 |
| p38 | 9 | 100% | 100% | 100% | 100% | 2.48 | 0.41 | +0.105 | +0.105 |
| eg5 | 8 | 100% | 100% | 100% | 100% | 3.00 | 0.51 | +0.608 | +0.608 |
| tnks2 | 8 | 100% | 100% | 100% | 100% | 2.12 | 0.32 | +0.212 | +0.212 |
| mcl1 | 8 | 100% | 100% | 100% | 100% | 2.28 | 0.32 | +0.387 | +0.387 |
| shp2 | 7 | 100% | 100% | 100% | 100% | 2.00 | 0.29 | +0.301 | +0.301 |
| ptp1b | 7 | 100% | 100% | 100% | 100% | 2.28 | 0.38 | +0.786 | +0.786 |
| thrombin | 7 | 100% | 100% | 100% | 100% | 2.70 | 0.37 | +0.440 | +0.440 |
| jnk1 | 6 | 100% | 100% | 100% | 100% | 1.60 | 0.24 | +0.625 | +0.625 |
| pde2 | 6 | 100% | 100% | 100% | 100% | 2.31 | 0.38 | +0.442 | +0.442 |

## The gate

(i) the share within 1 A of `pipeline` is at most 5 points below that of `search`, and `pipeline` costs less per molecule; (ii) the interval of the mean difference of the squared error of the predicted activity (`pipeline` minus `search`) is not entirely above zero.

| quantity | search | pipeline |
|---|---:|---:|
| share within 1 A | 100.0% | 100.0% |
| seconds per molecule | 3.03 | 0.46 |

Factor in cost, search over pipeline: 6.60. Mean difference of the squared error (pipeline minus search): -0.0000, interval -0.0000 to +0.0000.

* (i) accuracy: yes
* (i) cost: yes
* (ii) prediction: yes

**The gate is met.** The network with refinement replaces the full search where it trusts its pose.

## Leave one protein out (not part of the gate)

16 sets, 140 held-out ligands.

| method | molecules | median RMSD (A) | within 1 A | within 2 A | seconds per molecule |
|---|---:|---:|---:|---:|---:|
| scrambled | 140 | 5.22 | 0% | 0% | 0.00 |
| mcs | 140 | 0.10 | 94% | 99% | 0.39 |
| search | 140 | 0.10 | 100% | 100% | 3.01 |
| net | 140 | 0.24 | 87% | 98% | 0.01 |
| refine | 140 | 0.10 | 99% | 99% | 0.42 |
| pipeline | 140 | 0.10 | 99% | 99% | 0.42 |

| set | n | search within 1 A | net within 1 A | pipeline within 1 A | trusted | search s | pipeline s | R2pred search | R2pred pipeline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| syk | 13 | 100% | 54% | 100% | 100% | 4.75 | 0.72 | -0.363 | -0.363 |
| hif2a | 11 | 100% | 100% | 100% | 100% | 2.29 | 0.31 | +0.578 | +0.578 |
| bace | 11 | 100% | 100% | 100% | 100% | 4.06 | 0.50 | +0.256 | +0.256 |
| pde10 | 10 | 100% | 50% | 90% | 100% | 4.61 | 0.54 | -0.609 | -1.007 |
| bace_hunt | 10 | 100% | 100% | 100% | 100% | 3.53 | 0.48 | +0.374 | +0.374 |
| pfkfb3 | 10 | 100% | 100% | 100% | 100% | 2.95 | 0.43 | +0.584 | +0.584 |
| cdk8 | 9 | 100% | 100% | 100% | 100% | 2.77 | 0.42 | +0.268 | +0.268 |
| p38 | 9 | 100% | 89% | 100% | 100% | 2.47 | 0.39 | +0.105 | +0.105 |
| eg5 | 8 | 100% | 75% | 100% | 100% | 3.00 | 0.40 | +0.608 | +0.608 |
| tnks2 | 8 | 100% | 100% | 100% | 100% | 2.13 | 0.30 | +0.212 | +0.212 |
| mcl1 | 8 | 100% | 100% | 100% | 100% | 2.30 | 0.32 | +0.387 | +0.387 |
| shp2 | 7 | 100% | 100% | 100% | 100% | 2.00 | 0.29 | +0.301 | +0.301 |
| ptp1b | 7 | 100% | 57% | 100% | 100% | 2.27 | 0.28 | +0.786 | +0.786 |
| thrombin | 7 | 100% | 100% | 100% | 100% | 2.70 | 0.39 | +0.440 | +0.440 |
| jnk1 | 6 | 100% | 83% | 100% | 100% | 1.58 | 0.25 | +0.625 | +0.625 |
| pde2 | 6 | 100% | 100% | 100% | 100% | 2.31 | 0.42 | +0.442 | +0.442 |

The same test as the gate, for these models: the share within 1 A is 99.3% for `pipeline` and 100.0% for `search`, the cost is 0.42 and 3.01 seconds per molecule (a factor of 7.14), and the mean difference of the squared error of the predicted activity is +0.0149 (interval -0.0000 to +0.0447). Accuracy: yes; cost: yes; prediction: yes.

## Control: the same search without the network (crystal conformations)

16 sets, 140 held-out ligands, the pooled model. `blind_refine` is the refinement of `pipeline` started at the scrambled pose (2 restarts, a turn of at most 30 degrees). `search_k` is the search of C1 with k restarts from any orientation, without the network.

| method | molecules | median RMSD (A) | within 1 A | within 2 A | seconds per molecule |
|---|---:|---:|---:|---:|---:|
| scrambled | 140 | 5.22 | 0% | 0% | 0.00 |
| mcs | 140 | 0.10 | 94% | 99% | 0.39 |
| search | 140 | 0.10 | 100% | 100% | 3.01 |
| net | 140 | 0.10 | 99% | 100% | 0.02 |
| refine | 140 | 0.10 | 100% | 100% | 0.47 |
| pipeline | 140 | 0.10 | 100% | 100% | 0.47 |
| blind_refine | 140 | 0.14 | 70% | 70% | 0.43 |
| search_1 | 140 | 0.13 | 73% | 73% | 0.28 |
| search_2 | 140 | 0.11 | 84% | 84% | 0.44 |
| search_3 | 140 | 0.11 | 89% | 89% | 0.58 |
| search_5 | 140 | 0.10 | 96% | 96% | 0.88 |

Share within 1 A and seconds per molecule of the blind controls: `blind_refine` 70.0% at 0.43 s; `search_1` 72.9% at 0.28 s; `search_2` 84.3% at 0.44 s; `search_3` 88.6% at 0.58 s; `search_5` 96.4% at 0.88 s. `pipeline`: 100.0% at 0.47 s.

The best blind control that costs no more than `pipeline` is `search_2` with 84.3% within 1 A.

**The network adds value.** `pipeline` finds at least 5 points more than every blind control of the same cost.

## Generated conformations: the whole pipeline

16 sets, 140 held-out ligands. Every molecule arrives in a conformation that RDKit generated, then scrambled (the protocol of C1 for regenerated conformations). The best rigid placement of such a conformation still leaves an RMSD (`limit`); the last column counts the molecules within 0.5 A of it. The network was trained on crystal conformations only.

| method | molecules | median RMSD (A) | median excess over the limit (A) | within 0.5 A of the limit | seconds per molecule |
|---|---:|---:|---:|---:|---:|
| scrambled | 140 | 6.13 | 4.33 | 0% | 0.00 |
| mcs | 140 | 1.95 | 0.09 | 86% | 0.39 |
| search | 140 | 2.12 | 0.42 | 57% | 2.97 |
| net | 140 | 1.88 | 0.13 | 85% | 0.02 |
| refine | 140 | 2.13 | 0.43 | 56% | 0.44 |
| pipeline | 140 | 2.13 | 0.43 | 56% | 0.44 |
| blind_refine | 140 | 3.43 | 1.15 | 34% | 0.44 |
| search_1 | 140 | 3.70 | 1.36 | 33% | 0.29 |
| search_2 | 140 | 2.53 | 0.55 | 46% | 0.43 |
| search_3 | 140 | 2.30 | 0.47 | 52% | 0.59 |
| search_5 | 140 | 2.25 | 0.44 | 54% | 0.87 |

Median of the limit: 1.68 A. The confidence trusts 100% of the molecules (the others get the full search).

Share within 0.5 A of the limit: `search` 57.1%, `pipeline` 55.7%, `net` 85.0%. Seconds per molecule: `search` 2.97, `pipeline` 0.44 (a factor of 6.73). Mean difference of the squared error of the predicted activity (`pipeline` minus `search`): +0.0206, interval -0.0306 to +0.0804.

* (i) accuracy: yes
* (i) cost: yes
* (ii) prediction: yes

**For generated conformations the network is as good as the search.**

Blind controls, share within 0.5 A of the limit: `blind_refine` 34.3% at 0.44 s; `search_1` 32.9% at 0.29 s; `search_2` 46.4% at 0.43 s; `search_3` 52.1% at 0.59 s; `search_5` 53.6% at 0.87 s.

## Training with generated conformations

A second model with the same data, settings and seed as the pooled model, except that 50% of the pairs bring the molecule in one of 4 conformations that RDKit generated (the target is always the crystal pose). 1,227 molecules, 102 minutes. On the 121 validation molecules in a generated conformation the raw pose is within 0.5 A of the best rigid placement for 93%; the confidence threshold (0.5313) trusts 98% of them.

Generated conformations (the same 140 ligands, split and scrambling as before; the rows of `search` and `mcs` are read from the earlier record):

| method | median RMSD (A) | median excess over the limit (A) | within 0.5 A of the limit | seconds per molecule |
|---|---:|---:|---:|---:|
| mcs | 1.95 | 0.09 | 86% | 0.39 |
| search | 2.12 | 0.42 | 57% | 2.97 |
| net, pooled model | 1.88 | 0.13 | 85% | 0.02 |
| net, model with generated conformations | 1.87 | 0.07 | 95% | 0.02 |
| refine, model with generated conformations | 2.15 | 0.40 | 57% | 0.49 |
| pipeline, model with generated conformations | 2.15 | 0.40 | 57% | 0.60 |

Crystal conformations (the harm check):

| method | within 1 A | seconds per molecule |
|---|---:|---:|
| net, pooled model | 99% | 0.02 |
| net, model with generated conformations | 99% | 0.02 |
| pipeline, model with generated conformations | 100% | 0.48 |

* (G1) generated conformations: `net` of the new model 95.0%, against 85.0% for `net` of the pooled model and 86.4% for `mcs`. The difference to the larger (mcs) is +0.086 (interval +0.036 to +0.143): yes
* (G2) crystal conformations: `net` of the new model 98.6% within 1 A, against 99.3%: yes
* (G3) the squared error of the predicted activity, `net` of the new model minus `mcs`: -0.0757 (interval -0.1967 to +0.0456): yes

Seconds: the first judging of the new model ran on a machine that was about 8 times slower than for the earlier rows, so the judge was run again at normal speed (a search of one set took 1.67 s, against 1.58 s in the record). All poses and all shares were the same in both runs; only the seconds differ. The network has the same architecture as the pooled one, so its cost is the same.

The confidence trusts 97% of the molecules. Of the trusted ones 95% are within 0.5 A of the limit for the raw network, of the others 100%. The pipeline (refinement where trusted, the full search elsewhere) reaches 57.1%, the refinement of every network pose 57.1%.

**The test is met: training with generated conformations improves the network.**

## Training with generated conformations, leave one protein out

One network per judged set, trained without any file of the protein of the set and with half of the pairs in a generated conformation (16 networks). 140 held-out ligands in a generated conformation. The comparison network is the one of `loso` (crystal conformations only), judged on the same generated conformations.

| set | n | `net` of the `loso` network | `net` of the new network | `mcs` |
|---|---:|---:|---:|---:|
| syk | 13 | 15% | 46% | 85% |
| hif2a | 11 | 91% | 100% | 91% |
| bace | 11 | 64% | 91% | 100% |
| pde10 | 10 | 30% | 10% | 40% |
| bace_hunt | 10 | 100% | 100% | 100% |
| pfkfb3 | 10 | 100% | 100% | 100% |
| cdk8 | 9 | 89% | 100% | 89% |
| p38 | 9 | 89% | 89% | 89% |
| eg5 | 8 | 75% | 50% | 75% |
| tnks2 | 8 | 88% | 88% | 88% |
| mcl1 | 8 | 88% | 88% | 100% |
| shp2 | 7 | 71% | 71% | 71% |
| ptp1b | 7 | 14% | 14% | 57% |
| thrombin | 7 | 86% | 100% | 100% |
| jnk1 | 6 | 83% | 83% | 100% |
| pde2 | 6 | 50% | 100% | 100% |

Share within 0.5 A of the best rigid placement, all sets: `net` of the new networks 76.4%, `net` of the `loso` networks 70.0%, `mcs` 86.4%. Against the `loso` networks the new networks are better for 6 sets, equal for 8 and worse for 2.

* (L1) the difference of the new networks to the larger of the other two (mcs) is -0.100 (interval -0.171 to -0.029): no
* (L2) crystal conformations: `net` of the new networks 81.4% within 1 A, against 87.1% for the `loso` networks: no
* (L3) the squared error of the predicted activity, `net` of the new networks minus `mcs`: -0.0384 (interval -0.1381 to +0.0672): yes

Sets in which the new network finds fewer than half of the ligands within 1 A for crystal conformations (share in brackets): pde10 (0%), eg5 (38%), ptp1b (14%).

The confidence trusts 74% of the molecules. The pipeline (refinement where trusted) reaches 57.9%, the refinement of every network pose 57.1%.

**The test is not met** (L1, L2 and L3 were named before the run).

## Replacing the confidence head

Signals of the raw network pose that do not use the crystal pose. A larger value means a more doubtful pose. A pose counts as a failure when it is beyond 1 A of the crystal pose (crystal conformations) or beyond the best rigid placement plus 0.5 A (generated conformations). The AUROC is the probability that a failing pose has a larger signal than a pose that is found: 0.5 is no better than chance, 1 is a perfect ranking.

| condition | failing poses of 140 | head (the existing one) | `drift` | `overlap` | `cycle` | `pair` (two networks) |
|---|---:|---:|---:|---:|---:|---:|
| `pooled` (fewer than 10 failures: not in the mean) | 1 | 0.91 | 0.93 | 0.99 | 0.99 | 0.99 |
| `gen_crystal` (fewer than 10 failures: not in the mean) | 2 | 0.86 | 0.93 | 0.66 | 0.90 | 0.98 |
| `loso` | 18 | 0.67 | 0.78 | 0.82 | 0.90 | 0.86 |
| `gen_loso_crystal` | 26 | 0.85 | 0.82 | 0.90 | 0.86 | 0.91 |
| `generated` | 21 | 0.53 | 0.74 | 0.75 | 0.64 | 0.81 |
| `gen_generated` (fewer than 10 failures: not in the mean) | 7 | 0.50 | 0.69 | 0.68 | 0.62 | 0.57 |
| `loso_generated` | 42 | 0.61 | 0.83 | 0.87 | 0.84 | 0.87 |
| `gen_loso_generated` | 33 | 0.74 | 0.79 | 0.84 | 0.85 | 0.87 |
| mean over the five conditions of the test (T1) | | 0.68 | 0.79 | 0.84 | 0.82 | 0.87 |

Routing to `mcs` (conditions `loso_generated` and `gen_loso_generated`, 280 ligands, protein held out, generated conformations). The network pose alone is found for 73.2%, `mcs` alone for 86.4%, a perfect ranking would give 91.4%.

| signal | share found when 30% of the ligands (largest signal) take the `mcs` pose | share that the validation threshold does not trust | share found with the validation threshold |
|---|---:|---:|---:|
| head (the existing one) | 81.4% | 57% | 84.6% |
| `drift` | 83.6% | 39% | 85.7% |
| `overlap` | 84.3% | 44% | 84.6% |
| `cycle` | 84.6% | 51% | 85.4% |
| `pair` (two networks) | 84.3% | 41% | 83.9% |

The test, for every candidate (T1: the mean AUROC is at least 0.08 above the head and the interval of the difference is above zero; T2: the routed share is at least 0.05 above the head, the interval is above zero, and it is within 0.02 of `mcs` alone; T3: the validation threshold does not trust between 10% and 60% of the ligands and the routed share is within 0.02 of `mcs` alone):

* `drift`: (T1) mean AUROC +0.112 against the head (interval +0.048 to +0.178): yes; (T2) routed share +0.021 against the head (interval -0.021 to +0.064): no; (T3) 39% not trusted: yes.
* `overlap`: (T1) mean AUROC +0.158 against the head (interval +0.106 to +0.216): yes; (T2) routed share +0.029 against the head (interval -0.011 to +0.068): no; (T3) 44% not trusted: yes.
* `cycle`: (T1) mean AUROC +0.141 against the head (interval +0.081 to +0.203): yes; (T2) routed share +0.032 against the head (interval -0.004 to +0.071): no; (T3) 51% not trusted: yes.
* `pair` (two networks): (T1) mean AUROC +0.186 against the head (interval +0.131 to +0.244): yes; (T2) routed share +0.029 against the head (interval -0.007 to +0.064): no; (T3) 41% not trusted: no.

Crystal conformations, protein held out: share within 1 A when the 30% most doubtful poses are refined (the network pose alone: `loso` 87.1%, `gen_loso_crystal` 81.4%):

| signal | `loso` | `gen_loso_crystal` |
|---|---:|---:|
| head (the existing one) | 91.4% | 95.7% |
| `drift` | 94.3% | 92.9% |
| `overlap` | 95.7% | 97.1% |
| `cycle` | 97.9% | 96.4% |
| `pair` (two networks) | 96.4% | 97.1% |

**No candidate passes all three parts** (T1 to T3 were named before the run). The head stays.

## Checks that are not part of the gate

**What the confidence says.** The raw network pose is beyond 1 A for 1 of 140 held-out ligands: pde10 (1.17 A; 50 % of the molecules of its set are as confident or more). The threshold (0.4194) trusts 100% of the held-out ligands, so the full search was never used as a fallback: these data do not test the fallback.

**Molecules known in another form.** 4 of 140 held-out ligands have a molecule of the same connectivity (the same atoms and bonds, any charge or stereochemistry) in the training pool, from another file. Without them (136 ligands) the raw network pose is within 1 A for 99.3% and the pipeline for 100.0%.

**A molecule in a generated conformation.** The raw network (trained on crystal conformations only) on the held-out ligands whose conformation RDKit generated (the protocol of C1 for regenerated conformations), with the same scrambling:

| quantity | value |
|---|---:|
| median RMSD (A) | 1.88 |
| within 1 A | 14% |
| within 2 A | 54% |
| median RMSD that the best rigid placement leaves (A) | 1.68 |
| median excess over that limit (A) | 0.13 |
| within 0.5 A of that limit | 85% |


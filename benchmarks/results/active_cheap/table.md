# Is a model needed to find an active?

8 Sutherland sets, 10 runs each (80 in all). Every run starts from 20 molecules drawn at random and holding no hit, and makes molecules one at a time (11 to 40 per set; a quarter of the molecules left, at most 40). The starting sets and the draws are those of `run_active.py`, so every rule is compared run by run. A **hit** is a molecule in the top 5 % of its set. "Best found" is the best activity made, as a share of the best activity in the set.

## The rules

| rule | best found | runs that found a hit | median acquisitions to the first hit |
|---|---:|---:|---:|
| random | 92.2% | 79% | 6 |
| ucb (model, beta 1) | 96.6% | 95% | 4 |
| mean of the 3 most similar molecules made (no model) | 97.3% | 100% | 3 |
| most similar to the best molecule made (no model) | 92.1% | 100% | 4 |
| oracle (uses the true activities; a ceiling) | 100.0% | 100% | 1 |

## Differences, run by run (95 % interval from 4000 resamples of the runs)

| comparison | best found, difference | hit found, difference |
|---|---:|---:|
| knn3 minus random | +0.051 [+0.029, +0.074] | +0.212 [+0.125, +0.300] |
| ucb minus random | +0.043 [+0.023, +0.064] | +0.163 [+0.062, +0.263] |
| knn3 minus ucb | +0.007 [-0.006, +0.023] | +0.050 [+0.013, +0.100] |
| nearbest minus random | -0.002 [-0.025, +0.021] | +0.212 [+0.125, +0.300] |

## Each set

| set | molecules | random | ucb | knn3 | oracle |
|---|---:|---:|---:|---:|---:|
| ACE | 114 | 0.986 | 1.000 | 1.000 | 1.000 |
| AChE | 111 | 0.963 | 0.981 | 0.939 | 1.000 |
| BZR | 147 | 0.991 | 0.983 | 0.992 | 1.000 |
| COX2 | 282 | 0.966 | 0.998 | 0.988 | 1.000 |
| DHFR | 361 | 0.890 | 0.996 | 0.982 | 1.000 |
| GPB | 66 | 0.819 | 0.918 | 0.951 | 1.000 |
| THER | 76 | 0.800 | 0.851 | 0.934 | 1.000 |
| THR | 88 | 0.965 | 0.999 | 1.000 | 1.000 |

## The width of the confidence term of ucb

| beta | best found | runs that found a hit |
|---:|---:|---:|
| 0.25 | 95.5% | 99% |
| 0.5 | 95.8% | 96% |
| 1 | 96.6% | 95% |
| 2 | 95.7% | 88% |
| 4 | 94.2% | 86% |

## The number of neighbours of knn

| k | best found | runs that found a hit |
|---:|---:|---:|
| 1 | 96.7% | 100% |
| 2 | 96.1% | 100% |
| 3 | 97.3% | 100% |
| 5 | 97.5% | 99% |
| 10 | 97.0% | 100% |

## The attenuation of the kernel of knn3

| alpha | best found | runs that found a hit |
|---:|---:|---:|
| 0.2 | 95.6% | 100% |
| 0.5 | 96.3% | 100% |
| 1 | 97.3% | 100% |
| 2 | 97.2% | 100% |

## The size of the starting set

| molecules at the start | random | ucb | knn3 |
|---:|---:|---:|---:|
| 10 | 92.2%, 80% hit | 97.3%, 94% hit | 97.6%, 100% hit |
| 20 | 92.2%, 79% hit | 96.6%, 95% hit | 97.3%, 100% hit |
| 40 | 92.8%, 84% hit | 96.7%, 94% hit | 97.1%, 100% hit |

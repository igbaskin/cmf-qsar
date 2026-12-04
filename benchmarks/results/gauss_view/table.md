# A Gaussian kernel as one more view of the field kernel, on eight sets

`benchmarks/run_gauss_view.py`. Mean absolute error of three models on a fixed test fifth of each set, with 100, 300 and 1,000 labelled compounds (ten random draws each; a size is used only if it is at most half of the pool). All three use the cosine-normalised field autocorrelation kernel at one width per set. 'Linear' is ridge regression on it. 'Searched layer' replaces it by exp(-g d²), with g and the ridge chosen by the evidence. 'Mixed view' fits the sum of the linear kernel and exp(-g d²) at the median width, with the weights and the ridge chosen by the evidence and no width searched. Differences are in brackets: mixed view minus linear, as the mean over the draws with a 95 % bootstrap interval over the test compounds.

| Set | Compounds | Width, A | Labels | Linear | Searched layer | Mixed view | Mixed view minus linear | Mixed view against linear, % | Share of the Gaussian view |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| logp_huuskonen | 1847 | 0.1 | 100 | 0.5451 | 0.5287 | 0.5297 | -0.0154 [-0.0194, -0.0115] | -2.8 | 0.30 |
| logp_huuskonen | 1847 | 0.1 | 300 | 0.4805 | 0.4364 | 0.4364 | -0.0441 [-0.0533, -0.0349] | -9.2 | 0.52 |
| logp_sangster_p | 2999 | 0.05 | 100 | 0.8271 | 0.8206 | 0.8216 | -0.0056 [-0.0074, -0.0037] | -0.7 | 0.24 |
| logp_sangster_p | 2999 | 0.05 | 300 | 0.7401 | 0.7277 | 0.7254 | -0.0147 [-0.0195, -0.0099] | -2.0 | 0.50 |
| logp_sangster_p | 2999 | 0.05 | 1000 | 0.6695 | 0.6136 | 0.6162 | -0.0533 [-0.0667, -0.0395] | -8.0 | 0.90 |
| solubility_delaney | 1114 | 0.1 | 100 | 0.7362 | 0.7063 | 0.7125 | -0.0237 [-0.0308, -0.0166] | -3.2 | 0.24 |
| solubility_delaney | 1114 | 0.1 | 300 | 0.6167 | 0.5756 | 0.5726 | -0.0441 [-0.0619, -0.0280] | -7.2 | 0.51 |
| solubility_aqsoldb_reliable | 1002 | 0.1 | 100 | 0.7735 | 0.7494 | 0.7550 | -0.0184 [-0.0247, -0.0121] | -2.4 | 0.32 |
| solubility_aqsoldb_reliable | 1002 | 0.1 | 300 | 0.7168 | 0.6423 | 0.6411 | -0.0757 [-0.0956, -0.0558] | -10.6 | 0.60 |
| boiling_physprop_train | 4059 | 0.1 | 100 | 32.8258 | 32.2032 | 32.2850 | -0.5409 [-0.6914, -0.3879] | -1.6 | 0.18 |
| boiling_physprop_train | 4059 | 0.1 | 300 | 26.3153 | 24.2098 | 24.1225 | -2.1928 [-2.5251, -1.8576] | -8.3 | 0.34 |
| boiling_physprop_train | 4059 | 0.1 | 1000 | 21.2584 | 17.4509 | 17.3118 | -3.9465 [-4.4732, -3.3719] | -18.6 | 0.42 |
| boiling_echemportal | 1617 | 0.1 | 100 | 48.1871 | 47.3478 | 47.4006 | -0.7865 [-1.2231, -0.3526] | -1.6 | 0.55 |
| boiling_echemportal | 1617 | 0.1 | 300 | 44.4647 | 42.0529 | 42.3392 | -2.1255 [-2.8155, -1.4401] | -4.8 | 0.78 |
| vapour_physprop_train | 2016 | 0.05 | 100 | 1.2490 | 1.2245 | 1.2318 | -0.0173 [-0.0217, -0.0128] | -1.4 | 0.14 |
| vapour_physprop_train | 2016 | 0.05 | 300 | 1.0572 | 0.9616 | 0.9688 | -0.0884 [-0.1011, -0.0764] | -8.4 | 0.30 |
| vapour_echemportal | 2884 | 0.01 | 100 | 2.0285 | 2.0338 | 2.0319 | +0.0034 [-0.0005, +0.0073] | +0.2 | 0.24 |
| vapour_echemportal | 2884 | 0.01 | 300 | 1.8643 | 1.8395 | 1.8408 | -0.0235 [-0.0288, -0.0181] | -1.3 | 0.36 |
| vapour_echemportal | 2884 | 0.01 | 1000 | 1.7256 | 1.6769 | 1.6814 | -0.0442 [-0.0584, -0.0299] | -2.6 | 0.83 |

The gate, at the largest size of each set:

* (a) mixed view below linear with the whole interval below zero: 8 of 8 sets (at least 6 needed): met.
* (b) mean relative change of the error, mixed view against linear: -8.6 % (at most -3 % needed): met.
* (c) mean relative difference of the error, mixed view against searched layer: +0.1 % (at most +2 % needed): met.
* For reference, the searched layer against linear: -8.7 %.

**The gate is met.**

Change of the error with the number of labels, as the mean over the sets that have the size (mixed view against linear, searched layer against linear):

| Labels | Sets | Mixed view against linear, % | Searched layer against linear, % |
|---:|---:|---:|---:|
| 100 | 8 | -1.7 | -2.0 |
| 300 | 8 | -6.5 | -6.5 |
| 1000 | 3 | -9.7 | -9.7 |

# Peptide mimetics of the Smac peptide, scored against the bound peptide (plan item MC10)

The template is the conformation of Ala-Val-Pro-Ile bound to the BIR3 domain of XIAP (PDB 1G73). A compound is placed in its frame by a rigid-body search over its conformations that maximises the field overlap inside a mask on the side-chain atoms of the template. No model is fitted and no whole molecule is aligned.

## Part A: which compounds are active

Assays with at least 3 active (at most 1000 nM) and 3 inactive (at least 5000 nM) compounds: 14, from 14 documents. The measure is the area under the ROC curve (AUC; 0.5 is no better than chance, 1 is a perfect ranking), the mean over documents, with a 95 % interval from resampling documents.

| Ranking by | Mean AUC | Interval |
|---|---:|---|
| masked cosine | 0.596 | 0.494 to 0.693 |
| masked cosine, Boltzmann mean | 0.481 | 0.409 to 0.559 |
| masked coverage | 0.708 | 0.617 to 0.800 |
| whole-molecule cosine | 0.562 | 0.462 to 0.665 |
| Tanimoto to AVPI (Morgan fingerprint) | 0.586 | 0.467 to 0.698 |
| number of heavy atoms | 0.720 | 0.666 to 0.781 |

Masked cosine minus whole-molecule cosine: +0.034 (-0.012 to +0.093). Masked cosine minus fingerprint similarity: +0.010 (-0.115 to +0.114).

| Document | Assay | Compounds | Active | Masked cosine AUC | Whole-molecule cosine AUC | Fingerprint AUC |
|---|---|---:|---:|---:|---:|---:|
| CHEMBL1138671 | CHEMBL840078 | 8 | 3 | 0.400 | 0.400 | 0.967 |
| CHEMBL1138686 | CHEMBL826995 | 39 | 33 | 0.652 | 0.626 | 0.654 |
| CHEMBL1144303 | CHEMBL840084 | 10 | 7 | 0.714 | 0.714 | 0.667 |
| CHEMBL1152291 | CHEMBL940389 | 25 | 18 | 0.770 | 0.817 | 0.687 |
| CHEMBL1152772 | CHEMBL1010647 | 15 | 11 | 0.773 | 0.614 | 0.705 |
| CHEMBL1201862 | CHEMBL1613926 | 101 | 9 | 0.767 | 0.729 | 0.703 |
| CHEMBL1800023 | CHEMBL1803423 | 26 | 13 | 0.675 | 0.698 | 0.503 |
| CHEMBL2401611 | CHEMBL2406570 | 24 | 6 | 0.741 | 0.722 | 0.773 |
| CHEMBL3232969 | CHEMBL3241791 | 25 | 7 | 0.262 | 0.357 | 0.540 |
| CHEMBL3639218 | CHEMBL3705917 | 181 | 149 | 0.436 | 0.345 | 0.202 |
| CHEMBL3886164 | CHEMBL3887094 | 44 | 28 | 0.350 | 0.306 | 0.570 |
| CHEMBL3886507 | CHEMBL3887923 | 45 | 38 | 0.353 | 0.406 | 0.222 |
| CHEMBL3886594 | CHEMBL3888130 | 38 | 35 | 0.600 | 0.267 | 0.238 |
| CHEMBL4251755 | CHEMBL4256812 | 32 | 29 | 0.851 | 0.862 | 0.770 |

## Part B: which restriction is better

Pairs of a compound and its analogue with one ring more (the rule of item MC9), in one assay, with exact values: 410 pairs from 14 documents. The measure is the Spearman rank correlation of the predictor with the gain in pActivity, with a 95 % interval from resampling documents.

| Predictor | Spearman correlation | Interval |
|---|---:|---|
| change of the Boltzmann-weighted mean masked cosine | +0.024 | -0.200 to +0.158 |
| change of the best masked cosine | +0.290 | +0.062 to +0.446 |
| change of the Boltzmann-weighted mean whole-molecule cosine | +0.073 | -0.177 to +0.215 |
| rotatable bonds removed (the reference of item MC9) | +0.023 | -0.167 to +0.218 |

## The gate

| Test | Answer |
|---|---|
| A1: the AUC of the masked cosine is above 0.5 | not decided |
| A2: the masked cosine beats the whole-molecule cosine | not decided |
| B1: the change of the mean masked cosine predicts the gain of a ring closure | not decided |
| Gate of item MC10 (all three) | not met |

Rule: a test is met if its interval lies wholly above its bound (0.5 for A1, zero for A2 and B1), failed if wholly below, and not decided if it contains the bound.

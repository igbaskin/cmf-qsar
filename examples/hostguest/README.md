# Guests of synthetic cavity hosts (SAMPL challenges)

Eight tables of guests with a measured association constant, one per host. Plan item SC4.
Built by `examples/make_hostguest_examples.py` from the public answer sheets of the SAMPL6 to
SAMPL9 host-guest challenges (https://github.com/samplchallenges, MIT licence). The script
downloads four files from fixed commits and checks their SHA-256 (`checksums.txt`).

| File | Host | Guests | Medium |
|---|---|---:|---|
| `octa_acid.csv` | octa acid (OA), SAMPL6 and SAMPL7 | 14 | 10 mM sodium phosphate, pH 11.7, 298 K |
| `temoa.csv` | tetra-endo-methyl octa acid, SAMPL6 and SAMPL8 | 12 | the same, pH 11.7 and 11.5 |
| `exo_octa_acid.csv` | exo-octa acid, SAMPL7 | 7 | the same, pH 11.7 |
| `teetoa.csv` | tetra-endo-ethyl octa acid, SAMPL8 | 4 | the same, pH 11.5 |
| `cb8.csv` | cucurbit[8]uril, SAMPL6 | 14 | 25 mM sodium phosphate, pH 7.4, 298 K |
| `cb8_drugs.csv` | cucurbit[8]uril, drugs of abuse, SAMPL8 | 7 | 20 mM sodium phosphate, pH 7.4 |
| `trimertrip.csv` | the clip TrimerTrip, SAMPL7 | 16 | not stated in the sheet |
| `wp6.csv` | water-soluble pillar[6]arene, SAMPL9 | 13 | 1x PBS, pH 7.4, 298.15 K |

**Columns.** `smiles` is the guest in the charge state of the medium (Dimorphite-DL).
`activity` and `logK` are log10 of K in 1/M (the median if a guest was measured twice;
`n_values` and `spread` say how often and how far apart). `dG_kcal_mol` and `dG_error` are
from the sheets. `medium`, `pH`, `T_K` and `n_fitted` (the stoichiometry of the ITC fit) are
the conditions; an empty cell means that the sheet does not state it. `smiles_neutral` is the
structure before the charge state was set, `smiles_given` is the text of the sheet, and
`repaired` is `yes` where the text had to be repaired (counter-ions bonded to the nitrogen, one
mis-drawn cation).

**Left out.** Guests with no measured constant (exo-OA hexanoate, TEETOA cyclopentylacetic
acid) and the SAMPL7 cyclodextrin derivatives (two guests on nine hosts).

**What to keep in mind.** The sets are small (4 to 16 guests per host) and the media differ.
A constant of one host is not on the same scale as a constant of another. The benchmark
(`benchmarks/run_hostguest.py`) removes the level of each host before it compares models.
The cucurbit[7]uril tabulations of the literature are not included.

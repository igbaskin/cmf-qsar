# Measured onsets for the molecule-that-reacts-first check (plan item BT13, part a)

Plan item BT13, part (a), asks whether the order of the computed reduction and oxidation
potentials of electrolyte species agrees with the order of measured onsets. This folder holds the
measured values. They were read by hand from the PDFs in `papers/` (ten supplied by the user on
8 December 2026 and three on 9 December 2026; the PDFs are not committed).

## Reading rules (written before any computed potential of these species was looked at)

1. **What counts as a value.** A number that the paper prints for the onset (reduction) or the
   limit (oxidation) of one named species: a solvent, a salt anion or an additive. The value is
   in volts against Li/Li+. A range printed by the paper is kept as a low and a high value, and
   its midpoint is used for ranks.
2. **Primary and secondary.** A value is *primary* if the paper measured it. It is *secondary*
   if the paper quotes it from another work. The column `type` says which. Both are kept. The
   reading uses all rows, because almost every value in these papers is secondary.
3. **Mixtures.** A value that was measured in a mixture of solvents, or only as a range between
   two mixtures, is marked `mixture` in the column `note`. It is not a value of the pure species.
   The reading uses single-species rows only, and counts mixture rows separately.
4. **Computed values are not used.** Values that a paper calculated are not measured values and
   are not recorded.
5. **Repeatability.** For a species that two laboratories measured, the difference of the two
   values is a repeatability. The repeatability of the check is the largest of these
   differences. Two species are *separated* when their measured values differ by more than the
   repeatability.
6. **Matching.** A species is matched to the LIBE series by its molecular formula and its
   charge, and by one graph (the species must be the molecule that the paper names). A species
   with no member in the series is listed and not used.
7. **Reading.** Per kind (reduction or oxidation), the check is read only with at least 6
   matched single species. With fewer, the check is *not decided*. With 6 or more, it holds if
   the computed order agrees with the measured order for at least 80 % of the separated pairs.
   The Spearman rank correlation is also reported.

## Values added on 9 December 2026

The first reading (8 December) did not reach 6 matched single species for either kind. A search
for more measured values followed. These rows were added **after the computed potentials of the
species had been seen**. The rules above were not changed.

* **A correction.** Tables 4 and 5 of Xu 2004 (limits of solutes and of solvents on inert
  electrodes) were missed in the first reading. Their rows are now in the file.
* **Three more papers:** Ue et al. 1997 (limits of anions in two solvents and limits of solvents on
  glassy carbon), Zhang, Kostecki et al. 2001 (reduction potentials of five carbonates, each alone
  in an inert solvent, on gold) and Delp et al. 2016 (limits of whole electrolytes on glassy
  carbon).
* **Which rows were entered.** Every row of these tables for the seven species that the LIBE
  series can match: EC, FEC, VC, DMC, DEC, EMC and PF6-. Table I of Zhang, Kostecki et al. was
  entered whole. The rows of these tables for other species (other anions, PC, the ethers) were
  not entered. They cannot change the number of matched species. They could only raise the
  repeatability, so the repeatability in the result is a lower bound.
* **A value that two papers print is entered once**, from the paper that is closer to the
  measurement. The limits of EC, DMC, EMC and DEC on glassy carbon are entered from Ue et al.
  1997 and not again from Table 5 of Xu 2004. The reduction potentials of EC, DMC and DEC on gold
  are entered from Zhang, Kostecki et al. 2001 and not again from Table 5 of Xu 2004.
* **Every value of Delp et al. 2016 is for a mixture** (a salt in two solvents, with or without
  5 % of an additive). By rule 3 these rows do not count as values of a single species.
* **What the limit of an anion measures.** The values for PF6- go from 3.5 V (in 1,3-dioxolane) to
  8.4 V (in glutaronitrile). Ue et al. 1997 say that most of these limits are set by the solvent
  and not by the anion. The rules do not remove such values, so the repeatability becomes 4.9 V.

## Files

* `onsets.csv`: one row per value. Columns: `kind`, `species`, `formula`, `charge`, `smiles`, `low_V`,
  `high_V`, `electrode`, `electrolyte`, `criterion`, `source`, `page`, `type`, `note`.
* `sources.csv`: the papers, with their DOIs.
* `papers/`: the PDFs. They are not committed.

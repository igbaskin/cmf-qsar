# Measured onsets for the molecule-that-reacts-first check (plan item BT13, part a)

Plan item BT13, part (a), asks whether the order of the computed reduction and oxidation
potentials of electrolyte species agrees with the order of measured onsets. This folder holds the
measured values. They were read by hand from the ten PDFs in `papers/` (supplied by the user on
8 December 2026; the PDFs are not committed).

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

## Files

* `onsets.csv`: one row per value. Columns: `kind`, `species`, `formula`, `charge`, `smiles`, `low_V`,
  `high_V`, `electrode`, `electrolyte`, `criterion`, `source`, `page`, `type`, `note`.
* `sources.csv`: the papers, with their DOIs.
* `papers/`: the PDFs. They are not committed.

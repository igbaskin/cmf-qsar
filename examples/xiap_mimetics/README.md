# Peptide mimetics of Smac that bind XIAP BIR3 (plan item MC10)

Files, written by `benchmarks/prepare_mimetics.py`:

* `template.pdb`: residues 1 to 4 (Ala-Val-Pro-Ile) of chain A of PDB entry 1G73, Smac bound to the
  BIR3 domain of XIAP (resolution 2.0 A). This is the bound conformation that is used as the
  template.
* `records.csv`: one row per compound and assay. Columns: `molecule` (ChEMBL compound), `assay`
  (ChEMBL assay), `document` (ChEMBL document), `type` (Ki, Kd or IC50), `smiles`, `value_nM`, and
  `limit` (1 if the value is a lower limit, "greater than").

The rows are binding assays of the target XIAP (CHEMBL4198) whose description names BIR3 and not
BIR2, for compounds with 8 to 60 heavy atoms. Repeated values of one compound in one assay are
combined by their geometric mean. 1,383 records, 1,290 compounds, 69 assays.

Source: the ChEMBL web service (https://www.ebi.ac.uk/chembl/), licence CC BY-SA 3.0. The compound,
assay and document identifiers stay in every row. The structure is from the RCSB Protein Data Bank.

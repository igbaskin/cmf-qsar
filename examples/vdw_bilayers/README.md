# Bilayers of two-dimensional materials (plan item M16)

Files, written by `benchmarks/prepare_bilayers.py --table`:

* `bilayers.csv`: one row per bilayer. Columns: `bilayer` (identifier in the database),
  `monolayer` (the layer it is made from), `formula`, `n_atoms`, `distance` (between the layers, in
  angstrom), `binding_energy` (interlayer binding energy of the ground-state calculation, in meV
  per square angstrom), `gap_pbe` (band gap of the bilayer, in eV), `monolayer_gap_pbe`,
  `monolayer_ehull` (energy of the monolayer above the convex hull, in eV per atom), `magnetic`
  and `stoichiometry`.
* `structures.extxyz`: the same bilayers as structures, in the same order. The unit cell is
  periodic in the two in-plane directions and open along the normal.

4,171 bilayers made from 350 monolayers. Each monolayer has at least 4 bilayers (4 stackings).
The rules of the selection are in the docstring of `benchmarks/prepare_bilayers.py`.

Source: the van der Waals Bilayer Database (BiDB) of the Computational Materials Repository,
https://2dhub.org/bidb/bidb.html. Pakdel, Rasmussen, Taghizadeh, Kruse, Olsen and Thygesen,
Nature Communications 15, 932 (2024), https://doi.org/10.1038/s41467-024-45003-w. The data are
licensed CC BY-SA 4.0 (Creative Commons Attribution-ShareAlike 4.0 International). The
identifiers of the database stay in every row.

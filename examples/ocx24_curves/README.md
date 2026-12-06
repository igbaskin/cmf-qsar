# Electrode curves of the Open Catalyst Experiments 2024 (plan item EC9)

Files, written by `benchmarks/prepare_ocx24.py --table`:

* `curves.csv`: one row per electrode and current density. Columns: `sample` (identifier of the
  electrode), `composition` (the target composition, as element-share pairs), `xrf_composition`
  (the composition measured by X-ray fluorescence), `source` (`uoft` chemical reduction or `vsp`
  spark ablation), `batch`, `replicate`, `current_density` (mA per square centimetre), `voltage`
  (full cell, V), `fe_h2`, `fe_co`, `fe_c2h4` (Faradaic efficiency, per cent: the share of the charge
  that went to the product) and `rwp` (the weighted profile R-factor of the X-ray diffraction fit).
* `phases.csv`: the crystal phases of the best diffraction fit of each electrode: `sample`, `phase`
  (an identifier of the Materials Project `mp-`, or of Alexandria `dcgat-`) and `weight` (the weights of
  one electrode sum to 1; a phase with a weight below 0.05 is left out).
* `structures.extxyz`: the 40 phases as periodic structures, with the identifier in `uid`.

56 electrodes of 52 compositions, each with the five current densities 50, 100, 150, 200 and
300. The rules of the selection are in the docstring of `benchmarks/prepare_ocx24.py`. A further 136
electrodes pass the first two rules but have a phase from the Crystallography Open Database (COD)
or the Open Quantum Materials Database (OQMD), whose servers did not give a structure on
6 December 2026; they are not in these files. Running `prepare_ocx24.py --fetch --table` again adds
them when the servers answer.

Source: Abed et al., Open Catalyst Experiments 2024 (OCx24), https://arxiv.org/abs/2411.11783;
the tables are in https://github.com/facebookresearch/fairchem. The data are licensed
CC BY 4.0 (Creative Commons Attribution 4.0 International). The structures are from the Materials
Project and from Alexandria (both CC BY 4.0). The identifiers stay in every row.

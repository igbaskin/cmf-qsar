# Measured optical transitions of carbon nanotubes (plan item NT12)

`transitions.csv` lists 1,537 optical transitions of 647 single-wall carbon nanotube species. A
species is one pair of chiral indices (n, m); the structure is not in this repository, because
the tube follows exactly from (n, m). `prepare_nanotube_gaps.build_tube` rolls it: a cell of
20 to 14,284 atoms, periodic along the axis only. It agrees with `ase.build.nanotube` for every
tube ASE can build, and ASE refuses a cell of more than 6,000 atoms.

An optical transition is a photon energy at which the tube absorbs or emits light. The first
transition of a semiconducting tube, `S11`, is the closest measured counterpart of its band gap;
the gap itself is smaller than `S11` by the binding energy of the exciton (the bound pair of an
electron and a hole that the light creates).

## Source

* Data: Liu, Deslippe, Xiao, Capaz, Hong, Aloni, Zettl, Wang, Bai, Louie, Wang and Wang,
  "An atlas of carbon nanotube optical transitions", Nature Nanotechnology 7, 325-329 (2012),
  <https://doi.org/10.1038/nnano.2012.52>. The table used here is the second supplementary file
  of that paper, which the publisher serves without a sign-in. The paper is open access under
  CC BY 4.0, and its data availability statement says the data set is in the article and its
  supplementary files.
* Files used: `41565_2012_BFnnano201252_MOESM594_ESM.pdf` (the table, 895,500 bytes) and
  `41565_2012_BFnnano201252_MOESM593_ESM.pdf` (the notes, 436,805 bytes). `checksums.txt` holds
  the digests. They are kept in `benchmarks/cache/nanotube_gaps`, not in this repository.
* Method of the measured energies: Rayleigh scattering spectroscopy on single suspended
  nanotubes, with the chiral indices read from electron diffraction of the same tube
  (`source` = `rayleigh`), and fluorescence excitation spectroscopy of tubes in suspension
  (`source` = `fluorescence`). The rest of the table is interpolated by the authors between
  their measured values (`source` = `interpolated`); those rows are values of a fitted formula,
  not measurements.
* To rebuild the table:
  `python benchmarks/prepare_nanotube_gaps.py --fetch --table`.

## Columns of `transitions.csv`

| Column | Meaning |
|---|---|
| `n`, `m` | The chiral indices of the tube. They fix its diameter, its chiral angle and all its atoms |
| `p` | The transition index of the atlas. It counts the transitions of a tube in order of energy, so that the energy is close to a function of `p` divided by the diameter |
| `transition` | The usual name of the transition: `S11`, `S22`, `S33`, ... for a semiconducting tube and `M11`, `M22`, `M33` for a metallic one |
| `branch` | `single`, or `lower` and `upper` for the two sub-bands into which a metallic tube splits one transition. The two are equal for an armchair tube (n = m) |
| `energy_ev` | The transition energy in eV |
| `source` | `rayleigh` or `fluorescence` (measured), or `interpolated` (a value of the authors' fitted formula) |
| `character` | `metallic` when n - m is a multiple of three, otherwise `semiconducting` |
| `diameter_nm` | The diameter of the tube in nm, from n and m with a carbon-carbon bond of 1.42 A |
| `chiral_angle_deg` | The chiral angle in degrees: 0 for a zigzag tube (m = 0), 30 for an armchair tube (n = m) |
| `atoms_per_cell` | The number of atoms in the shortest cell that repeats along the axis |

## What the table holds

| Group | Transitions | Species |
|---|---|---|
| Measured by Rayleigh scattering | 367 | 152 |
| Measured by fluorescence | 70 | 35 |
| Interpolated by the authors | 1,100 | 462 |
| All | 1,537 | 647 |

The species run from n = 5 to n = 35, with diameters from 0.39 to 4.75 nm. The measured species
have diameters from 0.61 to 4.28 nm. Only the measured rows are used as labels in the benchmark.

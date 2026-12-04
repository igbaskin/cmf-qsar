# Simulated methane uptake of metal-organic frameworks (plan item NT10)

`mof_uptake.csv` lists 5,890 frameworks with one simulated methane uptake each. It is a summary of a
published data set. The structure files (CIF) are not in this repository.

## Source

* Data: Wang, Wang, Wei, Shi and Sun (Sun Yat-sen University), Zenodo record 21803305, file
  `ch4_dataset.tar.gz` (23 MB, MD5 `b5667e7e2927af2fa370033e4886c7b9`), licence CC BY 4.0,
  <https://doi.org/10.5281/zenodo.21803305>.
* Code that came with the data: <https://github.com/coldimal/cgcnn-mof-transfer> (MIT licence).
* The record describes the structures as the CoRE MOF 2019 collection. It does not give the unit of
  the uptake or the pressure and temperature of the simulation. The uptake is therefore a number of
  unknown unit, and it is a simulation, not a measurement.

`python benchmarks/prepare_mofuptake.py --fetch --table` downloads the archive into
`benchmarks/cache/nt10` and writes the table again.

## Columns

| Column | Meaning |
|---|---|
| `name` | File name of the framework without `.cif` |
| `group` | Family of the framework: the first four letters of a reference code, or the code of the paper. Folds of the benchmark hold out whole families |
| `uptake` | Simulated methane uptake from `id_prop.csv`, unit not given |
| `atoms` | Number of atoms in the cell |
| `cell_volume` | Volume of the cell in cubic angstrom |
| `mass_density` | Mass of the cell over its volume, in g/cm3 |
| `formula` | Number of atoms of each element in the cell |

Six frameworks of the original 5,896 are left out because their files list symmetry operations, so
the atoms in the file are not the whole cell: `DONNAW01_SL`, `HIHGEM_manual`,
`ja406030p_si_002_manual`, `ja406030p_si_007_manual`, `BIWSEG_ion_b` and `VEWLAM_clean`.

The benchmark `benchmarks/run_mofuptake.py` uses a random subset of 2,500 of these frameworks.

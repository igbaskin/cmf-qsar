# DFT energies of metal clusters (plan item NT12)

`clusters.csv` lists 2,963 clusters of six metals (Cu, Ag, Au, Ni, Pd, Pt) with 3 to 55 atoms. It is
a summary of a published data set. `few.xyz` holds six of the clusters with their coordinates, for
the tests. The other structures are not in this repository.

## Source

* Data: the Quantum Cluster Database (QCD). Manna, Hamilton, Soriano, Mueller and colleagues,
  "A database of low-energy atomically precise nanoclusters", Scientific Data 10, 308 (2023),
  <https://doi.org/10.1038/s41597-023-02200-4>. The database is at
  <https://muellergroup.jhu.edu/qcd/>. Licence CC BY 4.0.
* File used: `data_csv.tar.gz` (103,005,452 bytes, MD5 `73c5d1174394b945a953f365757d45f9`). It holds
  61,689 clusters of 55 elements. The paper describes 63,015 clusters, so the file is an earlier
  version of the database.
* Method of all energies: VASP, PBE, projector augmented waves, spin-polarised, gamma point only,
  no symmetry. The structures of the Cambridge Cluster Database are among the clusters.
* The web site refuses downloads by scripts (a protection service answers with a 403 page), so the
  file is downloaded by hand in a browser and saved in `benchmarks/cache/nt12`. Then
  `python benchmarks/prepare_clusters.py --fetch --table --features` checks and unpacks it, writes
  the table again and computes the descriptors.

## Columns of `clusters.csv`

| Column | Meaning |
|---|---|
| `cluster_id` | Identifier of the database: metal, number of atoms and rank. Rank 1 is the cluster of lowest energy of that metal and size |
| `element` | The metal |
| `n_atoms` | Number of atoms |
| `rank` | Rank of the cluster among the clusters of its metal and size |
| `energy_dft` | Total DFT energy of the cluster in eV |
| `energy_relative` | Energy above the lowest cluster of the same metal and size, in eV |
| `homo_lumo_gap` | Gap between the highest occupied and the lowest unoccupied orbital in eV |
| `magnetic_moment` | Total magnetic moment of the cluster in Bohr magnetons |

## The subset

For every metal and every size from 3 to 55 atoms: the cluster of rank 1 and up to nine more drawn
at random from the others (seed 0). That is 318 systems (a metal at one size) and 2,963 clusters.
All 7,892 clusters of the six metals are in the database file.

The benchmark is `benchmarks/run_clusters.py`.

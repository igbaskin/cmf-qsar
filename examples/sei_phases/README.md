# Crystal phases of the battery film (plan item BT13, part b)

The film that forms on the negative electrode of a lithium-ion battery (the solid-electrolyte
interphase) holds crystals of lithium fluoride, lithium oxide and lithium carbonate. This folder
holds the structures, the hops and the barriers that part (b) of plan item BT13 uses to ask whether
the lithium hop model of item BT7 is inside its domain for them. The benchmark is
`benchmarks/run_film_phases.py`.

## Files

| File | Content |
|---|---|
| `phases.json` | The three structures of the Materials Project (LiF `mp-1138`, Li2O `mp-1960`, Li2CO3 `mp-3054`), with the nearest-neighbour hops of lithium: one hop for every orbit of the space group. A hop is two lithium atoms of the primitive cell and a cell offset. |
| `jobs.json` | For every hop, a supercell with one lithium vacancy at each end: the initial and the final state, the moving atom and the charge of the vacancy (-1). Read by `benchmarks/vasp_neb.py`. |
| `barriers.json` | The result of each calculation with VASP: the energies of the end states and of the five images, whether each step reached its force criterion, and the barrier (highest image minus the initial state). |

## Source and method

* Structures: Materials Project, through its OPTIMADE interface (no key). The three phases were
  chosen because they are the crystals of the film that the plan names and that have a public
  structure. Lithium ethylene dicarbonate, the fourth phase of the plan, has none.
* Calculation: VASP 6.5.1 in WSL, gamma point only, PBE, plane waves to 520 eV, PAW potentials
  `Li_sv`, `F`, `O`, `C`, no spin. The vacancy is a missing lithium ion in a cell with one electron
  more (charge -1). The two end states are relaxed (forces below 0.03 eV/A); the band has five
  images and the climbing image (forces below 0.05 eV/A).
* Supercells have 63 to 74 atoms and are 8.2 to 8.3 A wide.

## Use

```bash
python benchmarks/prepare_film_phases.py        # phases.json and jobs.json
python benchmarks/run_film_phases.py --collect  # barriers.json, from the runs in WSL
```

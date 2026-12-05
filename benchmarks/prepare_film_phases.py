#!/usr/bin/env python
"""
The crystal phases of the lithium-ion battery film on the negative electrode: their structures
and the hops of a lithium vacancy that item BT13, part (b), asks about.

The film (the solid-electrolyte interphase, SEI) holds lithium fluoride, lithium oxide and
lithium carbonate as crystals. Part (b) of plan item BT13 asks whether the hop model of item BT7
is inside its domain for them. This script prepares the question; it does not answer it.

What it writes into ``examples/sei_phases``:

* ``phases.json`` -- the Materials Project structures of the three phases (OPTIMADE, no key), and
  the hops of each: every pair of lithium sites that is a nearest-neighbour pair up to 0.7 A
  longer than the shortest, one hop for every orbit of the space group of the crystal. A hop is
  stored as the model reads it: two lithium atoms of the primitive cell and a cell offset.
* ``jobs.json`` -- for every hop, a supercell with one lithium vacancy at each end of the hop,
  the two end states, in the form that ``benchmarks/vasp_neb.py`` reads.

Usage
-----
    python benchmarks/prepare_interphase.py          # structures, hops and jobs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

EXAMPLES = os.path.join(ROOT, "examples", "sei_phases")
CACHE = os.path.join(HERE, "cache", "interphase", "mp.json")

#: the phases that the Materials Project lists, with the name used here
PHASES = (("LiF", "mp-1138"), ("Li2O", "mp-1960"), ("Li2CO3", "mp-3054"))
#: hops longer than the shortest by more than this (in A) are not nearest-neighbour hops
HOP_WINDOW = 0.7
#: the supercell of a hop has at least this distance (A) between its periodic images
MIN_WIDTH = 8.0
#: the largest number of primitive cells tried for a supercell
MAX_CELLS = 64


def fetch() -> Dict[str, dict]:
    """The three structures, through the OPTIMADE interface of the Materials Project."""
    import prepare_litraj as PL

    have = PL.fetch_structures([m for _, m in PHASES], cache=CACHE)
    return {name: have[m] | {"id": m} for name, m in PHASES}


def atoms_of(row: dict):
    from ase import Atoms
    return Atoms(symbols=row["symbols"], positions=np.asarray(row["positions"], float),
                 cell=np.asarray(row["cell"], float), pbc=True)


def distinct_hops(atoms, mobile: str = "Li", window: float = HOP_WINDOW,
                  symprec: float = 1e-3) -> List[dict]:
    """The nearest-neighbour hops of the mobile ion, one for every orbit of the space group.

    Two hops are the same orbit when an operation of the space group maps the two end sites of
    one onto the two end sites of the other, in either order.
    """
    import spglib
    from cmfqsar.hops import enumerate_hops

    hops = enumerate_hops(atoms, mobile, d_min=0.5, d_max=6.0)
    d0 = min(float(np.linalg.norm(h.vector)) for h in hops)
    hops = [h for h in hops if np.linalg.norm(h.vector) <= d0 + window]
    cell = (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    sym = spglib.get_symmetry(cell, symprec=symprec)
    inv = np.linalg.inv(atoms.cell[:])
    frac = atoms.get_scaled_positions()
    ends = []
    for h in hops:
        fa = frac[h.a]
        fb = frac[h.b] + np.asarray(h.offset, float)
        ends.append((fa, fb))

    def same(p, q) -> bool:
        d = p - q
        return bool(np.allclose(d, np.round(d), atol=1e-3))

    reps: List[int] = []
    for k, (fa, fb) in enumerate(ends):
        seen = False
        for r in reps:
            ra, rb = ends[r]
            for R, t in zip(sym["rotations"], sym["translations"]):
                pa, pb = R @ ra + t, R @ rb + t
                if (same(pa, fa) and same(pb, fb) and same(pb - pa, fb - fa)) or \
                        (same(pa, fb) and same(pb, fa) and same(pb - pa, fa - fb)):
                    seen = True
                    break
            if seen:
                break
        if not seen:
            reps.append(k)
    out = []
    for k in reps:
        h = hops[k]
        out.append({"a": int(h.a), "b": int(h.b), "offset": [int(x) for x in h.offset],
                    "length": round(float(np.linalg.norm(h.vector)), 4)})
    out.sort(key=lambda x: x["length"])
    return out


def supercell(atoms, min_width: float = MIN_WIDTH, max_cells: int = MAX_CELLS):
    """A supercell of the primitive cell whose images are at least `min_width` A apart, with
    the fewest atoms of those that ase finds as the most cubic shape for a number of cells."""
    from ase.build import find_optimal_cell_shape, make_supercell

    best = None
    for n in range(1, max_cells + 1):
        P = find_optimal_cell_shape(atoms.cell[:], n, "sc")
        sc = make_supercell(atoms, P)
        v = abs(np.linalg.det(sc.cell[:]))
        c = sc.cell[:]
        widths = [v / np.linalg.norm(np.cross(c[(i + 1) % 3], c[(i + 2) % 3])) for i in range(3)]
        if min(widths) >= min_width:
            best = (sc, P, min(widths))
            break
    if best is None:
        raise RuntimeError("no supercell wide enough")
    return best


def end_states(atoms, hop: dict, sc) -> Tuple[object, object, int, int]:
    """The supercell with the lithium atom of the start site moved to the end site of the hop
    for the final state, and a vacancy at the other site in each; returns (initial, final,
    index of the moving atom, number of atoms)."""
    pos = atoms.get_positions()
    start = pos[hop["a"]]
    end = pos[hop["b"]] + np.asarray(hop["offset"], float) @ atoms.cell[:]
    spos = sc.get_positions()
    li = [i for i, s in enumerate(sc.get_chemical_symbols()) if s == "Li"]

    def nearest(p):
        d = [np.linalg.norm(sc.get_distances(i, [], mic=True, vector=False)) if False else 0 for i in li]
        best, bd = None, 1e9
        for i in li:
            v = spos[i] - p
            f = v @ np.linalg.inv(sc.cell[:])
            f -= np.round(f)
            dd = float(np.linalg.norm(f @ sc.cell[:]))
            if dd < bd:
                best, bd = i, dd
        return best, bd

    i, d1 = nearest(start)
    j, d2 = nearest(end)
    if d1 > 0.05 or d2 > 0.05 or i == j:
        raise RuntimeError(f"the hop does not fit the supercell (distances {d1:.3f}, {d2:.3f})")
    init = sc.copy()
    del init[j]
    fin = sc.copy()
    fin.positions[i] = spos[j]
    del fin[j]
    return init, fin, i, len(sc)


def to_json(atoms) -> dict:
    return {"symbols": atoms.get_chemical_symbols(),
            "cell": np.asarray(atoms.cell[:], float).round(8).tolist(),
            "positions": np.asarray(atoms.get_positions(), float).round(8).tolist()}


def prepare() -> Tuple[dict, dict]:
    phases, jobs = {}, {}
    for name, row in fetch().items():
        atoms = atoms_of(row)
        hops = distinct_hops(atoms)
        sc, P, width = supercell(atoms)
        phases[name] = {"id": row["id"], "formula": row["formula"], "nsites": row["nsites"],
                        "cell": row["cell"], "positions": row["positions"],
                        "symbols": row["symbols"], "hops": hops,
                        "supercell_cells": int(round(abs(np.linalg.det(P)))),
                        "supercell_atoms": len(sc), "supercell_width": round(float(width), 3)}
        for k, hop in enumerate(hops):
            init, fin, moving, n = end_states(atoms, hop, sc)
            jobs[f"{name}_{k}"] = {"phase": name, "hop": hop, "initial": to_json(init),
                                   "final": to_json(fin), "moving": int(moving),
                                   "charge": -1}
    return phases, jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.parse_args(argv)
    phases, jobs = prepare()
    os.makedirs(EXAMPLES, exist_ok=True)
    for name, doc in (("phases.json", phases), ("jobs.json", jobs)):
        with open(os.path.join(EXAMPLES, name), "w", encoding="utf-8", newline="\n") as fh:
            json.dump(doc, fh, indent=1)
    for name, p in phases.items():
        print(f"{name}: {p['id']}, {p['nsites']} atoms, hops "
              f"{[h['length'] for h in p['hops']]} A; supercell {p['supercell_atoms']} atoms, "
              f"width {p['supercell_width']} A")
    return 0


if __name__ == "__main__":
    sys.exit(main())

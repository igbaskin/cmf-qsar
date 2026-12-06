#!/usr/bin/env python
"""
Prepare the bilayer set of plan item M16 (an interface between two phases) from the van der Waals
Bilayer Database (BiDB).

BiDB (Pakdel, Rasmussen, Taghizadeh, Kruse, Olsen and Thygesen, Nature Communications 15, 932,
2024, doi:10.1038/s41467-024-45003-w; https://2dhub.org/bidb/bidb.html) holds 992 monolayers of
two-dimensional materials and 10,192 bilayers made from them by stacking the same monolayer on
itself in several ways. Every bilayer has the interlayer binding energy from DFT (PBE with a
dispersion correction, in meV per square angstrom). All CMR databases are licensed CC BY-SA 4.0.

Why this set is an interface set: a bilayer is two phases (two copies of one layer) that meet at
a plane. The plane and its normal are known from the structure. What differs between the
bilayers of one monolayer is only how the two layers are laid on each other. The binding energy
is an energy per area of that plane, like the energy of a grain boundary.

The file ``bidb.db`` is 50 MB and is kept in ``benchmarks/cache/m16`` (not in the repository).
What this script writes into the repository is ``examples/vdw_bilayers/bilayers.csv`` (one row
per bilayer) and ``structures.extxyz`` (the same bilayers as structures).

Selection rules, fixed before any score was computed
----------------------------------------------------
1. Bilayers with a binding energy (the ground-state value, ``binding_energy_gs``) above 0 and at
   most 100 meV/A^2 and an interlayer distance from 2 to 5 A. The database holds a few hundred
   values that are negative or far too large (down to -2,167 meV/A^2); they are failed
   calculations and not binding energies.
2. The bilayer splits into two layers of equal size at its largest gap along the normal, and the
   gap is at least 2 A. (A bilayer that does not is left out.)
3. A monolayer with at least 4 bilayers left after rules 1 and 2.
4. 350 of these monolayers, drawn at random (seed 0), with all their bilayers.

Stages
------
    python benchmarks/prepare_bilayers.py --fetch      # download and check bidb.db
    python benchmarks/prepare_bilayers.py --table      # write examples/vdw_bilayers
    python benchmarks/prepare_bilayers.py --features   # the descriptors, into benchmarks/cache/m16

Descriptors of one bilayer (third stage), all from the structure file and the field set of item
M1 (electrostatic with electronegativity charges, steric, electronegativity):

* ``plain`` -- the periodic autocorrelation of the cell as it stands (description (i) of the plan
  item): distance channels, the layer is periodic in two directions, no knowledge of the plane.
* ``height`` -- the same pairs resolved by the in-plane distance and the heights of both atoms
  above the mean plane, in 5 height channels (description (ii)): the declared normal.
* ``cross`` -- the pairs of atoms that lie in different layers only (description (iii)): the
  autocorrelation of the bilayer minus the autocorrelation of each layer alone in the same cell.
  It is exactly what the interface adds to the two layers.
* ``plane`` -- seven summary numbers of every field on the plane in the middle of the gap
  (description (iv)): the field on the dividing surface alone.
* ``reference`` -- the two phases and the geometry: numbers that describe the layer (size, area
  per atom, thickness, the elements) and the gap distance; the band gap and the energy above the
  hull of the monolayer, from BiDB.
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

EXAMPLES = os.path.join(ROOT, "examples", "vdw_bilayers")
CACHE = os.path.join(HERE, "cache", "m16")
DB = os.path.join(CACHE, "bidb.db")
FEATURES = os.path.join(CACHE, "features.npz")
META = os.path.join(CACHE, "features.json")
PAGE = "https://2dhub.org/bidb/bidb.html"
SIZE = 49745920
MD5 = "65111b0242fc7aafad989574d344e0ce"

BE_MAX = 100.0                  # meV / A^2
D_MIN, D_MAX = 2.0, 5.0         # A, the distance between the layers
GAP_MIN = 2.0                   # A, the vacuum gap between the two layers
MIN_STACKINGS = 4
N_MONOLAYERS = 350
SEED = 0

R_MAX = 8.0
SIGMA = 0.5
TAPER = 2.0
Z_MAX, Z_STEP, Z_SIGMA = 4.0, 2.0, 1.0
PLANE_GRID = 8                  # points per in-plane direction on the middle plane
PLANE_WIDTH = 1.5               # A, the width of the Gaussian that carries an atom's field


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #

def fetch() -> None:
    os.makedirs(CACHE, exist_ok=True)
    if os.path.exists(DB) and md5(DB) == MD5:
        log(f"{DB} is present and its MD5 sum is right")
        return
    with urllib.request.urlopen(PAGE, timeout=120) as r:
        page = r.read().decode("utf-8", "replace")
    href = re.search(r'href="([^"]*bidb\.db)"', page)
    if not href:
        raise SystemExit("the page of BiDB names no bidb.db")
    url = urllib.parse.urljoin(PAGE, href.group(1))
    log(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=600) as r, open(DB, "wb") as fh:
        fh.write(r.read())
    if md5(DB) != MD5:
        raise SystemExit(f"{DB}: the MD5 sum is {md5(DB)}, not {MD5}. The database may have been "
                         f"updated: look at it before the numbers are compared")
    log("downloaded and checked")


# --------------------------------------------------------------------------- #
# Layers
# --------------------------------------------------------------------------- #

def split_layers(atoms) -> Tuple[np.ndarray, float, float]:
    """Mask of the atoms of the upper layer, the gap between the layers (A) and the height of the
    middle of the gap, from the largest gap between the heights along the layer normal."""
    from cmfqsar.periodic import layer_normal
    n = layer_normal(atoms.get_cell()[:], atoms.get_pbc())
    z = atoms.get_positions() @ n
    order = np.argsort(z)
    gaps = np.diff(z[order])
    k = int(np.argmax(gaps))
    cut = 0.5 * (z[order][k] + z[order][k + 1])
    return z > cut, float(gaps[k]), float(cut)


def layer_ok(atoms, n_mono: int, gap_min: float = GAP_MIN) -> bool:
    upper, gap, _ = split_layers(atoms)
    return bool(gap >= gap_min and upper.sum() == n_mono == len(atoms) - upper.sum())


# --------------------------------------------------------------------------- #
# Table
# --------------------------------------------------------------------------- #

COLUMNS = ("bilayer", "monolayer", "formula", "n_atoms", "distance", "binding_energy",
           "gap_pbe", "monolayer_gap_pbe", "monolayer_ehull", "magnetic", "stoichiometry")


def select_rows():
    """All bilayers that pass rules 1 and 2, as (row, atoms) pairs grouped by monolayer."""
    from ase.db import connect
    db = connect(DB)
    mono = {}
    for r in db.select("number_of_layers=1"):
        mono[r.uid] = r
    groups: Dict[str, list] = {}
    n_all = n_energy = 0
    for r in db.select("number_of_layers=2"):
        n_all += 1
        be = r.get("binding_energy_gs")
        if be is None or not (0.0 < be <= BE_MAX) or not (D_MIN <= r.distance <= D_MAX):
            continue
        n_energy += 1
        m = mono.get(r.monolayer_uid)
        if m is None:
            continue
        atoms = r.toatoms()
        if not layer_ok(atoms, len(m.numbers)):
            continue
        groups.setdefault(r.monolayer_uid, []).append((r, atoms, m))
    log(f"{n_all} bilayers, {n_energy} pass rule 1, "
        f"{sum(len(v) for v in groups.values())} pass rule 2")
    return groups


def choose(groups: Dict[str, list]):
    """Rules 3 and 4."""
    eligible = sorted(u for u, v in groups.items() if len(v) >= MIN_STACKINGS)
    log(f"{len(eligible)} monolayers keep at least {MIN_STACKINGS} bilayers")
    rng = np.random.RandomState(SEED)
    pick = sorted(rng.choice(eligible, size=min(N_MONOLAYERS, len(eligible)), replace=False))
    return [(u, groups[u]) for u in pick]


def table() -> None:
    from ase.io import write
    chosen = choose(select_rows())
    os.makedirs(EXAMPLES, exist_ok=True)
    rows, structures = [], []
    for u, members in chosen:
        for r, atoms, m in sorted(members, key=lambda t: t[0].bilayer_uid):
            rows.append({
                "bilayer": r.bilayer_uid, "monolayer": u, "formula": atoms.get_chemical_formula(),
                "n_atoms": len(atoms), "distance": f"{r.distance:.4f}",
                "binding_energy": f"{r.binding_energy_gs:.4f}",
                "gap_pbe": "" if r.get("gap_pbe") is None else f"{r.gap_pbe:.4f}",
                "monolayer_gap_pbe": "" if m.get("gap_pbe") is None else f"{m.gap_pbe:.4f}",
                "monolayer_ehull": "" if m.get("ehull") is None else f"{m.ehull:.5f}",
                "magnetic": int(bool(r.get("magnetic", False))),
                "stoichiometry": r.get("stoichiometry", "")})
            atoms.info = {"uid": r.bilayer_uid}
            structures.append(atoms)
    with open(os.path.join(EXAMPLES, "bilayers.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COLUMNS), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    write(os.path.join(EXAMPLES, "structures.extxyz"), structures, format="extxyz")
    log(f"{len(rows)} bilayers of {len(chosen)} monolayers written to {EXAMPLES}")


def read_table() -> List[Dict[str, str]]:
    with open(os.path.join(EXAMPLES, "bilayers.csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def read_structures():
    from ase.io import read
    return read(os.path.join(EXAMPLES, "structures.extxyz"), index=":")


# --------------------------------------------------------------------------- #
# Descriptors
# --------------------------------------------------------------------------- #

def field_set():
    from cmfqsar import periodic
    return periodic.inorganic_fieldset(elements=[], physchem=periodic.INORGANIC_FIELDS,
                                       charge_model="electronegativity", alpha=1.0)


def specs():
    from cmfqsar.periodic import PeriodicSpec
    plain = PeriodicSpec(r_max=R_MAX, step=1.0, sigma=SIGMA, taper=TAPER)
    height = PeriodicSpec(r_max=R_MAX, step=1.0, sigma=SIGMA, taper=TAPER, z_max=Z_MAX,
                          z_step=Z_STEP, z_sigma=Z_SIGMA)
    return plain, height


def part(cf, mask: np.ndarray):
    """The structure of the atoms in `mask`, in the same cell (rows of the weights are cut, not
    recomputed, so that the fields of a layer are the fields it has inside the bilayer)."""
    idx = np.flatnonzero(mask)
    return dataclasses.replace(
        cf, coords=cf.coords[idx], weights=cf.weights[idx], radii=cf.radii[idx],
        symbols=[cf.symbols[i] for i in idx], atom_types=[cf.atom_types[i] for i in idx],
        charges=None if cf.charges is None else cf.charges[idx], descriptors=None)


def cross_rows(cf, upper: np.ndarray, spec) -> np.ndarray:
    """The autocorrelation of the pairs whose two atoms lie in different layers.

    The autocorrelation times the number of atoms is a sum over pairs (and a background that is
    also a sum over pairs), so the bilayer minus the two layers is the sum over the pairs
    between the layers, exactly.
    """
    from cmfqsar.periodic import periodic_autocorrelation
    n = cf.n_atoms
    whole = periodic_autocorrelation(cf, spec) * n
    up, lo = part(cf, upper), part(cf, ~upper)
    parts = periodic_autocorrelation(up, spec) * up.n_atoms + periodic_autocorrelation(lo, spec) * lo.n_atoms
    return (whole - parts) / n


def plane_rows(cf, atoms, cut: float, grid: int = PLANE_GRID, width: float = PLANE_WIDTH,
               reach: float = 6.0) -> np.ndarray:
    """Seven numbers per field of the values on the plane in the middle of the gap: the mean,
    the spread, the smallest and the largest value and the 10th, 50th and 90th percentile.

    The value of a field at a point is the sum over the atoms (and their periodic images within
    `reach`) of the atom's weight times a Gaussian of the distance, of width `width`. The points
    are a regular grid in the two periodic directions, so a shift of the origin or another choice
    of the cell moves them over each other and changes the statistics very little.
    """
    from cmfqsar.periodic import layer_normal
    cell = np.asarray(cf.cell, float)
    pbc = list(cf.pbc)
    axes = [k for k in range(3) if pbc[k]]
    a1, a2 = cell[axes[0]], cell[axes[1]]
    nrm = layer_normal(cell, pbc)
    area = float(np.linalg.norm(np.cross(a1, a2)))
    w1, w2 = area / np.linalg.norm(a2), area / np.linalg.norm(a1)       # widths between planes
    m1, m2 = int(np.ceil(reach / w1)) + 1, int(np.ceil(reach / w2)) + 1
    shifts = np.array([i * a1 + j * a2 for i in range(-m1, m1 + 1) for j in range(-m2, m2 + 1)])
    X = np.asarray(cf.coords, float)
    z = X @ nrm
    base = X - np.outer(z, nrm)                         # atoms projected on the plane z = 0
    uu, vv = np.meshgrid((np.arange(grid) + 0.5) / grid, (np.arange(grid) + 0.5) / grid)
    P = uu.reshape(-1, 1) * a1 + vv.reshape(-1, 1) * a2          # (G, 3) in the plane z = 0
    # atom images: (S, N, 3); distance to every point: (G, S, N)
    img = base[None, :, :] + shifts[:, None, :]
    d2_plane = ((P[:, None, None, :] - img[None, :, :, :]) ** 2).sum(-1)
    d2 = d2_plane + (z[None, None, :] - cut) ** 2
    G = np.exp(-d2 / (2.0 * width ** 2)) * (d2 < reach ** 2 + 4.0)
    values = np.einsum("gsn,nf->gf", G, np.asarray(cf.weights, float))
    out = []
    for f in range(values.shape[1]):
        v = values[:, f]
        out += [v.mean(), v.std(), v.min(), v.max(), *np.percentile(v, [10, 50, 90])]
    return np.array(out)


def reference_columns(atoms, rec: Dict[str, str], upper: np.ndarray) -> Dict[str, float]:
    """Numbers of the two phases (one layer and its elements) and of the geometry."""
    from ase.data import atomic_numbers, covalent_radii
    from cmfqsar.periodic import electronegativity, layer_normal
    layer = atoms[~upper]
    z = layer.get_atomic_numbers()
    chi = np.array([electronegativity(s) for s in layer.get_chemical_symbols()], float)
    chi = np.where(np.isfinite(chi), chi, 0.0)
    rad = np.array([covalent_radii[k] for k in z], float)
    nrm = layer_normal(atoms.get_cell()[:], atoms.get_pbc())
    h = layer.get_positions() @ nrm
    area = float(np.linalg.norm(np.cross(atoms.cell[0], atoms.cell[1])))

    def num(key):
        try:
            return float(rec[key])
        except (KeyError, ValueError):
            return float("nan")

    return {"atoms in a layer": float(len(layer)), "area per atom": area / len(layer),
            "layer thickness": float(h.max() - h.min()),
            "species": float(len(set(z))), "mean atomic number": float(z.mean()),
            "smallest atomic number": float(z.min()), "largest atomic number": float(z.max()),
            "mean electronegativity": float(chi.mean()),
            "spread of electronegativity": float(chi.std()),
            "mean covalent radius": float(rad.mean()),
            "distance between the layers": num("distance"),
            "gap of the monolayer": num("monolayer_gap_pbe"),
            "energy of the monolayer above the hull": num("monolayer_ehull")}


def describe(args) -> Dict[str, object]:
    atoms, rec = args
    warnings.filterwarnings("ignore")
    from cmfqsar import periodic
    fs = field_set()
    plain, height = specs()
    upper, gap, cut = split_layers(atoms)
    cf = periodic.crystal_fields(atoms, fs, rec["bilayer"])
    ref = reference_columns(atoms, rec, upper)
    return {"plain": periodic.periodic_autocorrelation(cf, plain),
            "height": periodic.periodic_autocorrelation(cf, height),
            "cross": cross_rows(cf, upper, plain),
            "plane": plane_rows(cf, atoms, cut), "reference": ref, "gap": gap}


def features(jobs: int = 8) -> None:
    recs = read_table()
    atoms = read_structures()
    if [a.info["uid"] for a in atoms] != [r["bilayer"] for r in recs]:
        raise SystemExit("structures.extxyz and bilayers.csv do not list the same bilayers")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        out = list(ex.map(describe, list(zip(atoms, recs)), chunksize=16))
    log(f"{len(out)} bilayers described in {time.time() - t0:.0f} s")
    names = list(out[0]["reference"])
    np.savez_compressed(
        FEATURES, ids=np.array([r["bilayer"] for r in recs]),
        plain=np.array([o["plain"] for o in out]), height=np.array([o["height"] for o in out]),
        cross=np.array([o["cross"] for o in out]), plane=np.array([o["plane"] for o in out]),
        reference=np.array([[o["reference"][k] for k in names] for o in out]),
        gap=np.array([o["gap"] for o in out]))
    os.makedirs(CACHE, exist_ok=True)
    with open(META, "w", encoding="utf-8") as fh:
        json.dump({"reference_columns": names, "r_max": R_MAX, "sigma": SIGMA, "taper": TAPER,
                   "z_max": Z_MAX, "z_step": Z_STEP, "z_sigma": Z_SIGMA, "grid": PLANE_GRID,
                   "plane_width": PLANE_WIDTH, "bilayers": len(out)}, fh, indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download and check bidb.db")
    ap.add_argument("--table", action="store_true", help="write examples/vdw_bilayers")
    ap.add_argument("--features", action="store_true", help="descriptors of the bilayers")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.fetch:
        fetch()
    if a.table:
        table()
    if a.features:
        features(a.jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

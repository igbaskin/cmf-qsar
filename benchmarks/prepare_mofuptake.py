#!/usr/bin/env python
"""
Prepare the methane-uptake set of metal-organic frameworks for plan item NT10.

The set is the data of Wang, Wang, Wei, Shi and Sun (Sun Yat-sen University), Zenodo record
21803305, file ``ch4_dataset.tar.gz`` (CC BY 4.0; the code that came with it is at
https://github.com/coldimal/cgcnn-mof-transfer, MIT licence). It holds 5,896 frameworks as CIF
files and one simulated methane uptake for each (``id_prop.csv``). The README of the record
describes the structures as the CoRE MOF 2019 collection. It does not give the unit of the
uptake or the pressure and temperature of the simulation, so this benchmark treats the uptake as
a number of unknown unit and reports it in that unit. The label is a simulation, not a
measurement.

The archive is 23 MB and is not ours to redistribute, so it is downloaded into
``benchmarks/cache/nt10`` (not in the repository). What this script writes into the repository is
the small table ``examples/mof_uptake/mof_uptake.csv``: the name, the uptake and the size of
each framework.

Stages
------
    python benchmarks/prepare_mofuptake.py --fetch      # download the archive, check its MD5, unpack
    python benchmarks/prepare_mofuptake.py --table      # write examples/mof_uptake
    python benchmarks/prepare_mofuptake.py --features   # the descriptors of the benchmark subset

The descriptors of a framework (the third stage; about 15 minutes with eight processes):

* composition: the number of atoms of each element, and of each framework atom type of
  :func:`cmfqsar.frameworks.atom_types`;
* geometry: mass density, largest pore diameter, the share of the cell that is free space and the
  share that a methane molecule can reach, the number of pores;
* methane in a pore: the complementarity score of one methane molecule placed in the largest pore,
  and in the tightest pore that still holds it (:mod:`cmfqsar.frameworks`, the M7 dialog);
* the periodic autocorrelation rows of the inorganic field set at three window widths
  (:mod:`cmfqsar.periodic`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tarfile
import time
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

CACHE = os.path.join(HERE, "cache", "nt10")
DATA = os.path.join(CACHE, "ch4", "ch4_dataset")
CIF_DIR = os.path.join(DATA, "cif")
ARCHIVE = "https://zenodo.org/records/21803305/files/ch4_dataset.tar.gz"
ARCHIVE_MD5 = "b5667e7e2927af2fa370033e4886c7b9"
SOURCE = "https://doi.org/10.5281/zenodo.21803305"
EXAMPLES = os.path.join(ROOT, "examples", "mof_uptake")
FEATURES = os.path.join(CACHE, "features.npz")
META = os.path.join(CACHE, "features_meta.json")

#: the size of the benchmark subset, and the seed that draws it. All 5,896 frameworks are in the
#: table; a kernel model keeps one number per pair, and the repeated folds of the runner take
#: about an hour on 2,500
SUBSET = 2500
SEED = 0
#: the window widths of the periodic rows, in angstrom, and their reach
SIGMAS = (0.25, 0.5, 1.0)
R_MAX = 10.0
TAPER = 2.0
#: a methane molecule: the radius of the probe that stands for it (half the kinetic diameter)
PROBE_RADIUS = 1.9
#: a framework with more atoms than this is left out of the subset (the periodic rows grow with
#: the square of the number of atoms)
MAX_ATOMS = 1200
GRID_SPACING = 0.7


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #

def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch() -> None:
    """Download the archive, check its MD5 and unpack it into the cache."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "ch4_dataset.tar.gz")
    if not os.path.isfile(path):
        log(f"downloading {ARCHIVE}")
        req = urllib.request.Request(ARCHIVE, headers={"User-Agent": "cmfqsar-mofuptake/0.1"})
        with urllib.request.urlopen(req) as r, open(path, "wb") as fh:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
    got = md5(path)
    if got != ARCHIVE_MD5:
        raise SystemExit(f"MD5 of {path} is {got}, not {ARCHIVE_MD5}")
    out = os.path.join(CACHE, "ch4")
    if not os.path.isdir(CIF_DIR):
        log("unpacking")
        with tarfile.open(path) as tf:
            try:
                tf.extractall(out, filter="data")
            except TypeError:                         # Python before 3.12 has no filter
                tf.extractall(out)
    log(f"{len(os.listdir(CIF_DIR))} CIF files in {CIF_DIR}")


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #

_SYMOP_KEYS = ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz")


def _number(text: str) -> float:
    return float(re.sub(r"\(.*\)", "", text))


def read_cif(path: str):
    """A framework from a CIF file whose cell is in P1, as an ``ase.Atoms``.

    A plain reader for the files of this set, about 100 times faster than ``ase.io.read``, which
    takes minutes over the whole set. It reads the cell, the fractional coordinates and the
    element of each atom, and refuses a file that lists more than one symmetry operation (the
    atoms would then be incomplete).
    """
    from ase import Atoms

    cell: Dict[str, float] = {}
    frac: List[List[float]] = []
    syms: List[str] = []
    cols: List[str] = []
    in_loop_head = False
    n_ops = 0
    for line in open(path, encoding="utf-8", errors="replace"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("_cell_"):
            parts = s.split()
            if len(parts) >= 2:
                try:
                    cell[parts[0]] = _number(parts[1])
                except ValueError:
                    pass
        elif s.startswith("loop_"):
            cols, in_loop_head = [], True
        elif s.startswith("_"):
            if in_loop_head:
                cols.append(s.split()[0])
        else:
            in_loop_head = False
            if not cols:
                continue
            if cols[0] in _SYMOP_KEYS or (len(cols) > 1 and cols[1] in _SYMOP_KEYS):
                n_ops += 1
                continue
            if "_atom_site_fract_x" not in cols:
                continue
            p = s.split()
            if len(p) < len(cols):
                continue
            d = dict(zip(cols, p))
            frac.append([_number(d[f"_atom_site_fract_{a}"]) for a in "xyz"])
            sym = d.get("_atom_site_type_symbol") or d.get("_atom_site_label", "")
            m = re.match(r"[A-Z][a-z]?", re.sub(r"^[^A-Za-z]+", "", sym))
            if m is None:
                raise ValueError(f"no element in the symbol {sym!r}")
            syms.append(m.group(0))
    if n_ops > 1:
        raise ValueError(f"{n_ops} symmetry operations; the file is not in P1")
    if not syms:
        raise ValueError("no atoms")
    keys = ("_cell_length_a", "_cell_length_b", "_cell_length_c", "_cell_angle_alpha",
            "_cell_angle_beta", "_cell_angle_gamma")
    if any(k not in cell for k in keys):
        raise ValueError("incomplete cell")
    return Atoms(syms, scaled_positions=np.array(frac), cell=[cell[k] for k in keys], pbc=True)


def family(name: str) -> str:
    """The group of a framework name: the first four letters of a CSD reference code, or the
    paper code of a file from a publication's supporting information.

    Reference codes that start alike were mostly deposited together (the same paper, the same
    topology with other metals), and the entries ``JIVSAJ`` and ``JIVSAJ01`` are the same
    compound. Holding out a group keeps near-copies on one side of a split.
    """
    base = re.sub(r"_clean$", "", name)
    if re.match(r"^[A-Z]{6}(\d\d)?$", base):
        return base[:4]
    return re.split(r"[_\-]", base)[0].lower()


def formula(atoms) -> str:
    from collections import Counter

    c = Counter(atoms.get_chemical_symbols())
    return " ".join(f"{k}{v}" for k, v in sorted(c.items()))


def labels() -> Tuple[List[str], np.ndarray]:
    """The names (without ``.cif``) and the uptakes, in the order of ``id_prop.csv``."""
    names, y = [], []
    with open(os.path.join(DATA, "id_prop.csv"), encoding="utf-8") as fh:
        for r in csv.reader(fh):
            if len(r) >= 2:
                names.append(r[0])
                y.append(float(r[1]))
    return names, np.array(y)


def cif_path(name: str) -> str:
    return os.path.join(CIF_DIR, name + ".cif")


# --------------------------------------------------------------------------- #
# The table written into the repository
# --------------------------------------------------------------------------- #

def table() -> None:
    from ase.data import atomic_masses

    names, y = labels()
    rows, failed = [], []
    for i, (n, u) in enumerate(zip(names, y)):
        try:
            a = read_cif(cif_path(n))
        except Exception as e:                        # noqa: BLE001 - recorded, not hidden
            failed.append((n, str(e)[:60]))
            continue
        vol = float(abs(np.linalg.det(np.asarray(a.cell))))
        mass = float(sum(atomic_masses[z] for z in a.numbers))
        rows.append({"name": n, "group": family(n), "uptake": f"{u:.6g}", "atoms": len(a),
                     "cell_volume": f"{vol:.1f}", "mass_density": f"{mass * 1.66054 / vol:.4f}",
                     "formula": formula(a)})
    os.makedirs(EXAMPLES, exist_ok=True)
    path = os.path.join(EXAMPLES, "mof_uptake.csv")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(EXAMPLES, "checksums.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"archive ch4_dataset.tar.gz md5 {ARCHIVE_MD5}\n")
        fh.write(f"mof_uptake.csv sha256 {hashlib.sha256(open(path, 'rb').read()).hexdigest()}\n")
    log(f"{len(rows)} frameworks written to {path}; {len(failed)} left out: {failed[:5]}")


def subset(rows: Sequence[Dict[str, str]]) -> List[str]:
    """The names of the benchmark subset: a random draw of frameworks of at most MAX_ATOMS."""
    ok = sorted(r["name"] for r in rows if int(r["atoms"]) <= MAX_ATOMS)
    rng = np.random.RandomState(SEED)
    pick = rng.permutation(len(ok))[:SUBSET]
    return [ok[i] for i in sorted(pick)]


def read_table() -> List[Dict[str, str]]:
    with open(os.path.join(EXAMPLES, "mof_uptake.csv"), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# The descriptors of one framework
# --------------------------------------------------------------------------- #

def geometry(atoms, pores) -> Dict[str, float]:
    """Density, largest pore diameter, free and reachable share of the cell, number of pores."""
    from ase.data import atomic_masses

    from cmfqsar import frameworks as FW

    cell = np.asarray(atoms.cell, float)
    vol = float(abs(np.linalg.det(cell)))
    shape = [max(int(np.ceil(np.linalg.norm(v) / GRID_SPACING)), 4) for v in cell]
    idx = np.stack(np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), -1)
    pts = (idx.reshape(-1, 3) / np.asarray(shape, float)) @ cell
    F = FW.free_distance(atoms, pts)
    mass = float(sum(atomic_masses[z] for z in atoms.numbers))
    return {"mass_density": mass * 1.66054 / vol,
            "atoms_per_volume": len(atoms) / vol,
            "free_share": float(np.mean(F > 0.0)),
            "reachable_share": float(np.mean(F >= PROBE_RADIUS)),
            "largest_pore": float(pores[0].diameter) if pores else 0.0,
            "n_pores": float(len(pores))}


def methane():
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = Chem.AddHs(Chem.MolFromSmiles("C"))
    AllChem.EmbedMolecule(m, randomSeed=1)
    return m


POCKET_NAMES = ("score", "burial", "electrostatic", "hydrophobic")


def pocket_scores(atoms, pore, fieldset, guest, types, name: str) -> List[float]:
    """The score, burial and two terms of one methane molecule placed in a pore."""
    from cmfqsar import frameworks as FW
    from cmfqsar.complementarity import complementarity
    from cmfqsar.fields import build_fields

    import run_host_pocket as HP

    pocket = FW.framework_pocket(atoms, pore.centre, radius=8.0, types=types, name=name)
    fields = FW.framework_pocket_fields(pocket, fieldset, atoms=atoms, charges="electronegativity")
    placed = HP.place(guest, pore.centre, pore.axis)
    c = complementarity(build_fields(placed, fieldset, "CH4"), fields, fieldset)
    t = c.terms
    return [float(c.score), float(c.burial), float(t.get("electrostatic", 0.0)),
            float(t.get("hydrophobic", 0.0))]


_STATE: Dict[str, object] = {}


def _state():
    """The field sets and the guest, built once in each worker process."""
    if not _STATE:
        from cmfqsar import periodic
        from cmfqsar.fields import FieldSet

        import run_host_pocket as HP

        _STATE["pocket_fs"] = FieldSet.create(physchem=HP.FIELDS, alpha=HP.ALPHA,
                                              charge_model="gasteiger", param_scheme="rdkit")
        _STATE["inorg"] = periodic.inorganic_fieldset(
            elements=[], physchem=periodic.INORGANIC_FIELDS, charge_model="electronegativity",
            alpha=1.0)
        _STATE["guest"] = methane()
    return _STATE


def describe(name: str) -> Dict[str, object]:
    """Every descriptor of one framework; a part that fails is recorded as missing."""
    warnings.filterwarnings("ignore")
    from collections import Counter

    from cmfqsar import frameworks as FW
    from cmfqsar import periodic

    st = _state()
    out: Dict[str, object] = {"name": name, "error": ""}
    atoms = read_cif(cif_path(name))
    out["elements"] = dict(Counter(atoms.get_chemical_symbols()))
    try:
        types = FW.atom_types(atoms)
        out["types"] = dict(Counter(types))
    except Exception as e:                            # noqa: BLE001
        types = None
        out["types"] = {}
        out["error"] += f"types: {str(e)[:40]}; "
    pores = []
    try:
        pores = FW.find_pores(atoms, spacing=0.6, min_radius=1.5)
    except Exception as e:                            # noqa: BLE001
        out["error"] += f"pores: {str(e)[:40]}; "
    try:
        out["geometry"] = geometry(atoms, pores)
    except Exception as e:                            # noqa: BLE001
        out["error"] += f"geometry: {str(e)[:40]}; "
    out["pocket"] = {}
    if pores and types is not None:
        for tag, pore in (("largest", pores[0]), ("tightest", pores[-1])):
            try:
                out["pocket"][tag] = pocket_scores(atoms, pore, st["pocket_fs"], st["guest"],
                                                   types, name)
            except Exception as e:                    # noqa: BLE001
                out["error"] += f"pocket {tag}: {str(e)[:40]}; "
    try:
        cf = periodic.crystal_fields(atoms, st["inorg"], name)
        rows = []
        for s in SIGMAS:
            spec = periodic.PeriodicSpec(r_max=R_MAX, step=s, sigma=s, taper=TAPER,
                                         background=True)
            rows.append(periodic.periodic_feature_matrix([cf], spec,
                                                         n_fields=cf.weights.shape[1])[0])
        out["rows"] = rows
    except Exception as e:                            # noqa: BLE001
        out["error"] += f"rows: {str(e)[:40]}; "
    return out


def features(jobs: int = 8) -> None:
    rows = read_table()
    names = subset(rows)
    log(f"{len(names)} frameworks in the subset; {jobs} processes")
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, r in enumerate(ex.map(describe, names, chunksize=4)):
            out.append(r)
            if (i + 1) % 100 == 0:
                log(f"  {i + 1} done ({time.time() - t0:.0f} s)")
    bad = [r["name"] for r in out if "rows" not in r]
    log(f"{len(out) - len(bad)} complete, {len(bad)} without periodic rows")
    n_rows = [len(r["rows"][k]) for r in out if "rows" in r for k in range(len(SIGMAS))]
    sizes = [len(next(r["rows"][k] for r in out if "rows" in r)) for k in range(len(SIGMAS))]
    F = [np.array([r["rows"][k] if "rows" in r else np.full(sizes[k], np.nan) for r in out])
         for k in range(len(SIGMAS))]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(FEATURES, names=np.array([r["name"] for r in out]),
             **{f"rows_{s:g}": f for s, f in zip(SIGMAS, F)})
    meta = [{k: v for k, v in r.items() if k != "rows"} for r in out]
    with open(META, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"sigmas": list(SIGMAS), "r_max": R_MAX, "taper": TAPER, "seed": SEED,
                   "subset": SUBSET, "max_atoms": MAX_ATOMS, "frameworks": meta}, fh)
    log(f"features written ({time.time() - t0:.0f} s)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download and unpack the archive")
    ap.add_argument("--table", action="store_true", help="write examples/mof_uptake")
    ap.add_argument("--features", action="store_true", help="descriptors of the subset")
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    if args.fetch:
        fetch()
    if args.table:
        table()
    if args.features:
        features(args.jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

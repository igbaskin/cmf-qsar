#!/usr/bin/env python
"""
Prepare the metal-cluster energies of plan item NT12 from the Quantum Cluster Database.

The Quantum Cluster Database (QCD; Manna, Hamilton, Soriano, Mueller and colleagues, Scientific
Data 10, 308, 2023, doi:10.1038/s41597-023-02200-4; https://muellergroup.jhu.edu/qcd/) holds
DFT-relaxed clusters of 55 elements with 2 to 55 atoms. Every cluster has the total energy from
one method (VASP, PBE, spin-polarised, gamma point), the energy above the lowest cluster of the
same element and size, the HOMO-LUMO gap and the magnetic moment. The structures of the
Cambridge Cluster Database are among them. The data are licensed CC BY 4.0.

The file ``data_csv.tar.gz`` is 103 MB (312 MB unpacked) and is not ours to redistribute, so it
is kept in ``benchmarks/cache/nt12`` (not in the repository). The web site refuses downloads by
scripts (the answer is a 403 page from a protection service), so the download is done by hand in
a browser; ``--fetch`` checks the file and unpacks it. What this script writes into the
repository is the small table ``examples/cluster_energies/clusters.csv`` (the energies of the
benchmark subset) and ``few.xyz`` (six clusters, for the tests).

The benchmark subset
--------------------
Six metals (Cu, Ag, Au, Ni, Pd, Pt: the six of item NT2). For every metal and every size from 3
to 55 atoms, the lowest cluster (rank 1) and nine more drawn at random from the others, with
seed 0; a system with fewer clusters keeps all of them. That is at most 10 clusters for each of
318 systems.

Stages
------
    python benchmarks/prepare_clusters.py --fetch      # check the archive, unpack it
    python benchmarks/prepare_clusters.py --table      # write examples/cluster_energies
    python benchmarks/prepare_clusters.py --features   # the descriptors of the subset

Descriptors of one cluster (third stage):

* counts: the number of atoms, the number of atoms with each number of neighbours (a neighbour is
  closer than 0.85 times the cubic lattice constant of the bulk metal, which is halfway between
  the first and the second shell of the bulk), the mean distance of an atom to its nearest atom
  divided by the bulk nearest-neighbour distance, the radius of gyration, and the asphericity of
  the cluster (zero for a sphere);
* the periodic autocorrelation rows of the inorganic field set at three window widths, with open
  boundaries (:mod:`cmfqsar.periodic`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tarfile
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

CACHE = os.path.join(HERE, "cache", "nt12")
ARCHIVE = os.path.join(CACHE, "data_csv.tar.gz")
ARCHIVE_URL = "https://muellergroup.jhu.edu/qcd/data_csv.tar.gz"
ARCHIVE_MD5 = "73c5d1174394b945a953f365757d45f9"
TABLE = os.path.join(CACHE, "csv", "data_csv", "data.csv")
SOURCE = "https://doi.org/10.1038/s41597-023-02200-4"
EXAMPLES = os.path.join(ROOT, "examples", "cluster_energies")
FEATURES = os.path.join(CACHE, "features.npz")
META = os.path.join(CACHE, "features_meta.json")

METALS = ("Cu", "Ag", "Au", "Ni", "Pd", "Pt")
MIN_ATOMS = 3
MAX_ATOMS = 55
#: the lowest cluster of a system and this many more, drawn at random
EXTRA = 9
SEED = 0
#: the window widths of the periodic rows, in angstrom, and their reach
SIGMAS = (0.25, 0.5, 1.0)
R_MAX = 10.0
TAPER = 2.0
#: a neighbour is closer than this share of the bulk lattice constant
NEIGHBOUR_SHARE = 0.85
#: clusters written to few.xyz, for the tests
FEW = ("Au/13/1", "Au/13/2", "Cu/38/1", "Pt/20/1", "Ag/7/1", "Ni/55/1")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# The archive
# --------------------------------------------------------------------------- #

def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch() -> None:
    """Check the archive that was downloaded by hand, and unpack it into the cache."""
    if not os.path.isfile(ARCHIVE):
        raise SystemExit(
            f"{ARCHIVE} is missing. The site refuses downloads by scripts. Open "
            f"{ARCHIVE_URL} in a browser (103 MB) and save the file in {CACHE}.")
    got = md5(ARCHIVE)
    if got != ARCHIVE_MD5:
        log(f"warning: MD5 of {ARCHIVE} is {got}, not {ARCHIVE_MD5}; the database may have been "
            f"updated, so the numbers may differ from the recorded ones")
    if not os.path.isfile(TABLE):
        log("unpacking")
        with tarfile.open(ARCHIVE) as tf:
            try:
                tf.extractall(os.path.join(CACHE, "csv"), filter="data")
            except TypeError:                         # Python before 3.12 has no filter
                tf.extractall(os.path.join(CACHE, "csv"))
    log(f"table: {TABLE} ({os.path.getsize(TABLE) / 1e6:.0f} MB)")


# --------------------------------------------------------------------------- #
# The table and the subset
# --------------------------------------------------------------------------- #

def read_records() -> List[Dict[str, str]]:
    """The records of the six metals with 3 to 55 atoms."""
    csv.field_size_limit(10 ** 8)
    out = []
    with open(TABLE, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["element_symbol"] in METALS and MIN_ATOMS <= int(r["n_atoms"]) <= MAX_ATOMS:
                out.append(r)
    return out


def rank_of(cluster_id: str) -> int:
    return int(cluster_id.rsplit("/", 1)[1])


def subset(records: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    """The lowest cluster of every system and up to nine more, drawn at random (seed 0)."""
    systems: Dict[tuple, List[Dict[str, str]]] = {}
    for r in records:
        systems.setdefault((r["element_symbol"], int(r["n_atoms"])), []).append(r)
    rng = np.random.RandomState(SEED)
    out = []
    for key in sorted(systems, key=lambda k: (METALS.index(k[0]), k[1])):
        rs = sorted(systems[key], key=lambda r: rank_of(r["cluster_id"]))
        rest = rs[1:]
        take = sorted(rng.permutation(len(rest))[:EXTRA]) if len(rest) > EXTRA else range(len(rest))
        out.extend([rs[0]] + [rest[i] for i in take])
    return out


def parse_xyz(text: str):
    """Symbols and positions (angstrom) from the one-line form of the table."""
    parts = text.strip().split(";")
    n = int(parts[0])
    atoms = [p.split() for p in parts[2:2 + n]]
    sym = [a[0] for a in atoms]
    pos = np.array([[float(x) for x in a[1:4]] for a in atoms])
    return sym, pos


def table() -> None:
    records = read_records()
    sub = subset(records)
    os.makedirs(EXAMPLES, exist_ok=True)
    cols = ("cluster_id", "element", "n_atoms", "rank", "energy_dft", "energy_relative",
            "homo_lumo_gap", "magnetic_moment")
    with open(os.path.join(EXAMPLES, "clusters.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for r in sub:
            w.writerow([r["cluster_id"], r["element_symbol"], r["n_atoms"],
                        rank_of(r["cluster_id"]), r["energy_dft"], r["energy_relative"],
                        r["homo_lumo_gap"], r["magnetic_moment"]])
    by_id = {r["cluster_id"]: r for r in records}
    with open(os.path.join(EXAMPLES, "few.xyz"), "w", newline="", encoding="utf-8") as fh:
        for cid in FEW:
            sym, pos = parse_xyz(by_id[cid]["structure_xyz"])
            fh.write(f"{len(sym)}\n{cid} energy_dft={by_id[cid]['energy_dft']} eV\n")
            for s, p in zip(sym, pos):
                fh.write(f"{s} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
    with open(os.path.join(EXAMPLES, "checksums.txt"), "w", newline="\n") as fh:
        fh.write(f"# source: {SOURCE}\n# archive: {ARCHIVE_URL}\n")
        fh.write(f"{os.path.getsize(ARCHIVE)} bytes, md5 {md5(ARCHIVE)}  data_csv.tar.gz\n")
    n_sys = len({(r["element_symbol"], r["n_atoms"]) for r in sub})
    log(f"{len(records)} records of the six metals; {len(sub)} in the subset, {n_sys} systems")


def read_table() -> List[Dict[str, str]]:
    """The table written by :func:`table` (it is in the repository)."""
    with open(os.path.join(EXAMPLES, "clusters.csv"), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# --------------------------------------------------------------------------- #
# Descriptors
# --------------------------------------------------------------------------- #

def bulk_lattice(element: str) -> float:
    from ase.data import atomic_numbers, reference_states
    return float(reference_states[atomic_numbers[element]]["a"])


def counts(symbol: str, pos: np.ndarray) -> Dict[str, object]:
    """The counts of one cluster: neighbours, bond length, size and shape. All of them are
    unchanged by a rotation, a shift, or a different order of the atoms."""
    from scipy.spatial.distance import cdist

    a = bulk_lattice(symbol)
    d_nn = a / np.sqrt(2.0)
    D = cdist(pos, pos)
    np.fill_diagonal(D, np.inf)
    cn = (D < NEIGHBOUR_SHARE * a).sum(axis=1)
    near = D.min(axis=1)
    c = pos - pos.mean(axis=0)
    gyr = c.T @ c / len(pos)
    ev = np.sort(np.linalg.eigvalsh(gyr))[::-1]
    total = float(ev.sum())
    return {"n": len(pos),
            "coordination": {str(k): int(v) for k, v in zip(*np.unique(cn, return_counts=True))},
            "mean_coordination": float(cn.mean()),
            "bond_ratio": float(near.mean() / d_nn),
            "gyration_ratio": float(np.sqrt(total) / (d_nn * len(pos) ** (1.0 / 3.0))),
            "asphericity": float((ev[0] - 0.5 * (ev[1] + ev[2])) / total) if total > 0 else 0.0}


def open_cluster(symbol: str, pos: np.ndarray):
    """An ASE cluster with no cell and no periodic direction."""
    from ase import Atoms
    return Atoms([symbol] * len(pos), positions=pos, cell=np.zeros((3, 3)), pbc=False)


def field_rows(atoms, name: str = "") -> List[np.ndarray]:
    """The periodic autocorrelation row of one open cluster at every window width of SIGMAS."""
    from cmfqsar import periodic

    fs = periodic.inorganic_fieldset(elements=[], physchem=periodic.INORGANIC_FIELDS,
                                     charge_model="electronegativity", alpha=1.0)
    cf = periodic.crystal_fields(atoms, fs, name)
    rows = []
    for s in SIGMAS:
        spec = periodic.PeriodicSpec(r_max=R_MAX, step=s, sigma=s, taper=TAPER, background=False)
        rows.append(periodic.periodic_feature_matrix([cf], spec, n_fields=cf.weights.shape[1])[0])
    return rows


def describe(rec: Dict[str, str]) -> Dict[str, object]:
    warnings.filterwarnings("ignore")
    sym, pos = parse_xyz(rec["structure_xyz"])
    el = rec["element_symbol"]
    out = {"id": rec["cluster_id"], "element": el, "counts": counts(el, pos)}
    try:
        out["rows"] = field_rows(open_cluster(el, pos), rec["cluster_id"])
    except Exception as exc:                                     # pragma: no cover
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def features(jobs: int = 8) -> None:
    ids = {r["cluster_id"] for r in read_table()}
    records = [r for r in read_records() if r["cluster_id"] in ids]
    log(f"{len(records)} clusters; {jobs} processes")
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, r in enumerate(ex.map(describe, records, chunksize=16)):
            out.append(r)
            if (i + 1) % 500 == 0:
                log(f"  {i + 1} done ({time.time() - t0:.0f} s)")
    bad = [r["id"] for r in out if "rows" not in r]
    log(f"{len(out) - len(bad)} complete, {len(bad)} without rows")
    sizes = [len(next(r["rows"][k] for r in out if "rows" in r)) for k in range(len(SIGMAS))]
    F = [np.array([r["rows"][k] if "rows" in r else np.full(sizes[k], np.nan) for r in out])
         for k in range(len(SIGMAS))]
    os.makedirs(CACHE, exist_ok=True)
    np.savez(FEATURES, ids=np.array([r["id"] for r in out]),
             **{f"rows_{s:g}": f for s, f in zip(SIGMAS, F)})
    meta = [{k: v for k, v in r.items() if k != "rows"} for r in out]
    with open(META, "w", encoding="utf-8", newline="\n") as fh:
        json.dump({"sigmas": list(SIGMAS), "r_max": R_MAX, "taper": TAPER, "seed": SEED,
                   "extra": EXTRA, "clusters": meta}, fh)
    log(f"features written ({time.time() - t0:.0f} s)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="check and unpack the archive")
    ap.add_argument("--table", action="store_true", help="write examples/cluster_energies")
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

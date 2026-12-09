#!/usr/bin/env python
"""
The molecule that reacts first at an electrode: reduction and oxidation potentials of the species
of the LIBE data set (plan item BT13, part (a)).

The solid electrolyte interphase (SEI) starts with the reduction of a solvent, an anion or an
additive. The cathode electrolyte interphase (CEI) starts with an oxidation. The label of this
item is the potential of that first electron transfer, computed from two free energies of the same
species.

The data are the Lithium-Ion Battery Electrolyte set (LIBE; Spotte-Smith and co-workers,
Scientific Data 2021; figshare 10.6084/m9.figshare.14226464, licence CC BY 4.0). It holds 17,190
species. Every species has a geometry, free energies at one charge, atomic charges and atomic
spin populations. The set does not publish potentials, so this script forms them.

Stage ``series``
----------------
1. Read the set from ``benchmarks/cache/libe/libe.json``.
2. Give every species a graph key: its elements and its bonds, compared by a Weisfeiler-Lehman
   hash (a hash that depends only on the connectivity of the atoms, not on their numbering).
3. Pair species that have the same graph key and charges that differ by one. The reactant is a
   closed-shell species (spin multiplicity 1). Its partner is the radical ion of the same graph:
   one more electron for a reduction, one less for an oxidation. A reduction that breaks a bond
   gives a different graph and is not a pair. It is a decomposition product, and the set holds it
   as another species.
4. The potential is the free-energy difference in volts, on the scale of Li/Li+:

       reduction    E = -(G(charge - 1) - G(charge)) - 1.4 V
       oxidation    E =  (G(charge + 1) - G(charge)) - 1.4 V

   The 1.4 V is the difference between the absolute potential of the standard hydrogen electrode
   (4.44 V) and the potential of Li/Li+ against it (-3.04 V). It is one constant. It changes no
   rank and no regression slope, and it is stated because the plan asks that the reference is
   fixed and stated.
5. Where several entries have the same graph, charge and spin multiplicity, the one of lowest free
   energy is kept.
6. Every pair is given a chemical family, so that whole families can be held out together.

Stage ``xtb``
-------------
A GFN2 xtb calculation (ALPB solvent: acetone) on the geometry of every reactant gives the orbital
energies (HOMO and LUMO) and the Fukui functions. The set has no orbital energies. Species that
xtb cannot read are listed in ``benchmarks/cache/interphase/xtb_failed.json`` and are left out.

Stage ``models``
----------------
Models of the potential, each tested on species that it has not seen: the mean, the charge
state, the orbital energy (the reference of the item), the global quantum numbers, element
counts, and four sets of fields, each alone and joined to the orbital energy and charge state.
The kernel and the ridge constant are chosen on inner folds, inside every training set. Two
designs: whole chemical families held out in turn, and whole formulae held out (isomers of one
formula stay together). The result is stored in ``results/interphase/models_<kind>.json``.

Stage ``cofield``
-----------------
Which atom does the model of the reactant name? The prediction of the model "fields + Fukui" is
split over the atoms, out of fold. The named atom is compared with the atom on which the radical
ion carries most of its spin, and with two other picks: the largest Fukui function and a random
atom. The result is stored in ``results/interphase/cofield_<kind>.json``.

Stage ``columns`` (7 December 2026, gate fixed before any number was computed)
-----------------------------------------------------------------------------
The set holds three free-energy columns for every species: ``quasi_rrho_eV`` (used above),
``shifted_rrho_eV`` and ``eV`` (the energy without the vibrational correction of the quasi-RRHO
treatment). The question is whether the finding on gate (a) depends on the column. The models of
the gate (the reference "orbital energy + charge state", "fields + Fukui" and the gate model
"fields + Fukui + spin") are fitted again to the potentials of each of the two other columns, on
the same species, with the same designs, folds and kernels.
*The finding is stable* if, in every one of the eight readings (two columns, two kinds, two
designs), (i) the difference between the reference and the gate model is within 0.02 V of its
value with the main column, and (ii) its interval excludes zero if and only if the interval of
the main column does. The rank correlation of each column with the main column must also be at
least 0.99 over all species. The result is stored in ``results/interphase/models_<kind>_<column>.json``.

Stage ``lithium`` (7 December 2026, gate fixed before any number was computed)
------------------------------------------------------------------------------
The restatement of the gate of BT4 for this item. Some reactants carry lithium. Take the
reactants with lithium whose lithium-free molecule (the same atoms and bonds without the lithium
atoms, with the charge lowered by the number of lithium atoms) is also a reactant of the same
kind, and call them the sub-series of lithium-coordinated species. Two models of the potential of
the lithium species are compared: the field model "fields + Fukui" on the lithium species, and the
same model on its free molecule. Both are fitted inside the sub-series, with whole free molecules
(by formula) held out, five folds and three repeats, the kernel and the ridge constant chosen on
inner folds. The free molecule is given the same field columns, with the Fukui function of its
own xtb run. Three other models are read for context and are not part of the gate: the mean, the
orbital energy and charge state of the lithium species, and the computed potential of the free
molecule itself (a linear regression on one number that needs the calculation of the free
molecule and its radical ion). *The gate holds* for a kind if the model on the lithium species has
the smaller error than the model on the free molecule, with a 95 % interval from resampling
whole formulae that excludes zero. It has to hold for both kinds. The result is stored in
``results/interphase/lithium_<kind>.json``.

Stage ``onsets``
----------------
The check against measured onsets. The values are in ``examples/interphase_onsets/onsets.csv``,
read by hand from ten papers; the rules of the reading are in the README of that folder and were
written before any computed potential of these species was looked at. A species is matched to the
series by the graph of its SMILES (elements and connectivity, as for the families), its charge and
the kind. Per kind, the check is read only with at least 6 matched species with a value for a
single species (a row marked "mixture" is not one). With fewer, it is *not decided*. With 6 or
more it holds if the computed order agrees with the measured order for at least 80 % of the
separated pairs: two species whose measured values differ by more than the repeatability, which
is the largest difference between two values of one species. The Spearman rank correlation is
also stored. The result is stored in ``results/interphase/onsets.json``.

Stage ``report``
----------------
Paired differences with a 95 % interval from resampling whole formulae, and the table.

Usage
-----
    python benchmarks/run_interphase.py --stage series
    python benchmarks/run_interphase.py --stage xtb
    python benchmarks/run_interphase.py --stage models --kind reduction
    python benchmarks/run_interphase.py --stage models --kind oxidation
    python benchmarks/run_interphase.py --stage cofield --kind reduction
    python benchmarks/run_interphase.py --stage cofield --kind oxidation
    python benchmarks/run_interphase.py --stage columns --kind reduction
    python benchmarks/run_interphase.py --stage columns --kind oxidation
    python benchmarks/run_interphase.py --stage lithium --kind reduction
    python benchmarks/run_interphase.py --stage lithium --kind oxidation
    python benchmarks/run_interphase.py --stage onsets
    python benchmarks/run_interphase.py --stage report
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

LIBE = os.path.join(HERE, "cache", "libe", "libe.json")
CACHE = os.path.join(HERE, "cache", "interphase")
RESULTS = os.path.join(HERE, "results", "interphase")

#: the free-energy column of the set that is used: it is stated in the table, and the two others
#: are kept as a sensitivity check
FREE_ENERGY = "quasi_rrho_eV"
OTHER_FREE_ENERGIES = ("shifted_rrho_eV", "eV")
#: absolute potential of the standard hydrogen electrode minus the potential of Li/Li+ against it
LI_REFERENCE_V = 4.44 - 3.04
#: the rounds of the Weisfeiler-Lehman hash
WL_ROUNDS = 4

#: the chemical families, in the order in which a species is given the first that fits
FAMILIES = ("phosphorus", "sulfur", "fluorinated", "carbonate", "other")


# --------------------------------------------------------------------------------------- graph key
def atom_labels(species: List[str], bonds: List[List[int]], rounds: int = WL_ROUNDS) -> List[str]:
    """One label per atom, from its element and the labels of its neighbours (Weisfeiler-Lehman).

    Two atoms that the connectivity cannot tell apart get the same label. The labels do not depend
    on the numbering of the atoms.
    """
    n = len(species)
    nbrs: List[List[int]] = [[] for _ in range(n)]
    for a, b in bonds:
        nbrs[a].append(b)
        nbrs[b].append(a)
    labels = list(species)
    for _ in range(rounds):
        labels = [hashlib.md5((labels[i] + "|" + ",".join(sorted(labels[j] for j in nbrs[i])))
                              .encode()).hexdigest()[:12] for i in range(n)]
    return labels


def graph_key(species: List[str], bonds: List[List[int]], rounds: int = WL_ROUNDS) -> str:
    """A hash of the elements and the bonds that does not depend on the numbering of the atoms.

    The key is the formula and a hash of the sorted atom labels. It is not a proof of identity,
    but a clash needs two different graphs with the same formula and the same neighbour structure
    after four rounds.
    """
    labels = atom_labels(species, bonds, rounds)
    formula = "".join(f"{e}{c}" for e, c in sorted(Counter(species).items()))
    return formula + ":" + hashlib.md5(",".join(sorted(labels)).encode()).hexdigest()[:16]


def family_of(species: List[str], bonds: List[List[int]]) -> str:
    """The chemical family of a species, for holding whole families out together.

    phosphorus   holds P (PF6- and its fragments)
    sulfur       holds S (the sulfonimide anions and their fragments)
    fluorinated  holds F and neither P nor S
    carbonate    a carbon that is bonded to three oxygen atoms (the carbonate group)
    other        the rest
    """
    present = set(species)
    if "P" in present:
        return "phosphorus"
    if "S" in present:
        return "sulfur"
    if "F" in present:
        return "fluorinated"
    n = len(species)
    nbrs: List[List[int]] = [[] for _ in range(n)]
    for a, b in bonds:
        nbrs[a].append(b)
        nbrs[b].append(a)
    for i, e in enumerate(species):
        if e == "C" and sum(1 for j in nbrs[i] if species[j] == "O") >= 3:
            return "carbonate"
    return "other"


# --------------------------------------------------------------------------------------- reading
def read_libe(path: str = LIBE) -> List[dict]:
    """The records of the set, reduced to the fields that this item reads."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    out = []
    for r in data:
        thermo = r["thermo"]
        energies = {}
        for name in (FREE_ENERGY,) + OTHER_FREE_ENERGIES:
            block = thermo.get(name)
            energies[name] = None if not block else block.get("free_energy")
        out.append({
            "id": r["molecule_id"],
            "charge": int(r["charge"]),
            "mult": int(r["spin_multiplicity"]),
            "species": list(r["species"]),
            "xyz": r["xyz"],
            "bonds": [list(map(int, b)) for b in r["bonds"]],
            "g": energies,
            "resp": (r.get("partial_charges") or {}).get("resp"),
            "mulliken": (r.get("partial_charges") or {}).get("mulliken"),
            "spin": (r.get("partial_spins") or {}).get("mulliken"),
        })
    del data
    return out


def potential(g_from: float, g_to: float, kind: str) -> float:
    """The potential in volts against Li/Li+ for one electron transferred. See the module text."""
    if kind == "reduction":
        return -(g_to - g_from) - LI_REFERENCE_V
    return (g_to - g_from) - LI_REFERENCE_V


def pairs(records: List[dict]) -> List[dict]:
    """The closed-shell species with a partner of the same graph one electron away."""
    best: Dict[Tuple[str, int, int], dict] = {}
    for r in records:
        g = r["g"].get(FREE_ENERGY)
        if g is None:
            continue
        r["key"] = graph_key(r["species"], r["bonds"])
        k = (r["key"], r["charge"], r["mult"])
        if k not in best or g < best[k]["g"][FREE_ENERGY]:
            best[k] = r
    out = []
    for (key, charge, mult), r in best.items():
        if mult != 1:
            continue
        fam = family_of(r["species"], r["bonds"])
        for kind, dq in (("reduction", -1), ("oxidation", +1)):
            partner = best.get((key, charge + dq, 2))
            if partner is None:
                continue
            row = {
                "kind": kind, "key": key, "family": fam, "charge": charge,
                "has_li": "Li" in r["species"], "id": r["id"], "partner": partner["id"],
                "formula": key.split(":")[0], "n_atoms": len(r["species"]),
                "E": potential(r["g"][FREE_ENERGY], partner["g"][FREE_ENERGY], kind),
            }
            for other in OTHER_FREE_ENERGIES:
                a, b = r["g"].get(other), partner["g"].get(other)
                row["E_" + other] = None if a is None or b is None else potential(a, b, kind)
            out.append(row)
    return out


# ---------------------------------------------------------------------------------------- stages
def series_stage() -> dict:
    os.makedirs(CACHE, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    records = read_libe()
    prs = pairs(records)
    by_id = {r["id"]: r for r in records}
    # keep the geometry and the atomic numbers of the pairs in the cache, so that later stages do
    # not read the large file again
    keep = {}
    for p in prs:
        for i in (p["id"], p["partner"]):
            if i not in keep:
                r = by_id[i]
                keep[i] = {k: r[k] for k in ("charge", "mult", "species", "xyz", "bonds",
                                             "resp", "mulliken", "spin")}
    with open(os.path.join(CACHE, "pairs.json"), "w") as fh:
        json.dump({"pairs": prs, "species": keep}, fh)
    summary = {"n_records": len(records), "n_with_energy": sum(
        1 for r in records if r["g"].get(FREE_ENERGY) is not None)}
    for kind in ("reduction", "oxidation"):
        sel = [p for p in prs if p["kind"] == kind]
        summary[kind] = {
            "n": len(sel),
            "families": dict(Counter(p["family"] for p in sel)),
            "with_li": sum(p["has_li"] for p in sel),
            "charges": dict(sorted(Counter(p["charge"] for p in sel).items())),
            "E_range": [min(p["E"] for p in sel), max(p["E"] for p in sel)] if sel else None,
            "n_atoms_max": max(p["n_atoms"] for p in sel) if sel else None,
        }
    with open(os.path.join(RESULTS, "series.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    return summary


#: the solvent of the quantum stage: the set uses a continuum of permittivity 18.5, and the nearest
#: ALPB solvent of xtb is acetone (permittivity 20.7)
XTB_SOLVENT = "acetone"
XTB_JOBS = os.path.join(CACHE, "xtb_jobs")
XTB_FILE = os.path.join(CACHE, "xtb.json")


def _write_xyz(path: str, species: List[str], xyz: List[List[float]]) -> None:
    with open(path, "w") as fh:
        fh.write(f"{len(species)}\n\n")
        for e, (x, y, z) in zip(species, xyz):
            fh.write(f"{e:2s} {x:.8f} {y:.8f} {z:.8f}\n")


def _xtb_one(args: Tuple[str, dict]) -> Tuple[str, Optional[dict], str]:
    """xtb on one reactant: the orbital energies, the charges and the Fukui functions."""
    from cmfqsar import xtb as QX
    sid, rec = args
    cfg = QX.Config(solvent=XTB_SOLVENT, fukui=True, timeout=300.0)
    job = os.path.join(XTB_JOBS, sid)
    os.makedirs(job, exist_ok=True)
    geom = os.path.join(job, "geom.xyz")
    if not os.path.isfile(geom):
        _write_xyz(geom, rec["species"], rec["xyz"])
    try:
        res = QX.run_job(job, cfg, rec["charge"], 1)
    except Exception as exc:                                     # noqa: BLE001
        return sid, None, str(exc)[:200]
    atom, mol = QX.derive_properties(res, rec["charge"], 1)
    out = {k: float(v) for k, v in mol.items()}
    out.update({k: np.asarray(v, float).tolist() for k, v in atom.items()
                if k in ("q_xtb", "fukui_plus", "fukui_minus", "dual")})
    return sid, out, ""


def xtb_stage(workers: int = 12, limit: Optional[int] = None) -> dict:
    """GFN2-xTB single points of every reactant at the geometry of the set.

    The reference of the plan is a regression on the energy of the lowest empty orbital (for a
    reduction) or the highest filled orbital (for an oxidation), and the set does not hold
    orbital energies. The same runs give the Fukui functions and the charges of the reactant,
    which are the per-atom fields of the models. The runs are resumable: a finished job is read
    again and not run again.
    """
    from concurrent.futures import ThreadPoolExecutor
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with open(os.path.join(CACHE, "pairs.json")) as fh:
        data = json.load(fh)
    ids = sorted({p["id"] for p in data["pairs"]})
    if limit:
        ids = ids[:limit]
    done: Dict[str, dict] = {}
    if os.path.isfile(XTB_FILE):
        with open(XTB_FILE) as fh:
            done = json.load(fh)
    todo = [(i, data["species"][i]) for i in ids if i not in done]
    failed: Dict[str, str] = {}
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for sid, out, err in pool.map(_xtb_one, todo):
            n += 1
            if out is None:
                failed[sid] = err
            else:
                done[sid] = out
            if n % 200 == 0:
                print(f"{n}/{len(todo)} done, {len(failed)} failed", flush=True)
                with open(XTB_FILE, "w") as fh:
                    json.dump(done, fh)
    with open(XTB_FILE, "w") as fh:
        json.dump(done, fh)
    with open(os.path.join(CACHE, "xtb_failed.json"), "w") as fh:
        json.dump(failed, fh, indent=1)
    return {"requested": len(ids), "finished": len(done), "failed": len(failed)}


# ------------------------------------------------------------------------------------- the models
ELEMENTS = ("C", "H", "O", "F", "P", "S", "N", "Li")
#: columns of the per-atom table of a species
COLUMNS = ("resp", "steric") + tuple("el_" + e for e in ELEMENTS) + ("fukui", "spin")
#: the field sets: the columns that each one carries
FIELD_SETS = {
    "fields": ("resp", "steric") + tuple("el_" + e for e in ELEMENTS),
    "fields + Fukui": ("resp", "steric") + tuple("el_" + e for e in ELEMENTS) + ("fukui",),
    "fields + spin": ("resp", "steric") + tuple("el_" + e for e in ELEMENTS) + ("spin",),
    "fields + Fukui + spin": COLUMNS,
}
#: the two grids of the distance channels (d_max, step = width of the smoothing), in angstrom
SPECS = {"fine": (8.0, 0.5), "coarse": (8.0, 1.0)}
#: the models that need no geometry
REFERENCES = ("mean", "charge state", "orbital energy", "orbital energy + charge state",
              "global quantum numbers", "element counts")
MIX = 0.5
LAMS = tuple(10.0 ** e for e in (-6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0))
FOLDS, INNER = 5, 3
GROUP_REPEATS = (0, 1, 2)
#: the orbital that decides the first step: the lowest empty one takes the electron of a
#: reduction, the highest filled one gives the electron of an oxidation
ORBITAL = {"reduction": "E_lumo", "oxidation": "E_homo"}
FUKUI = {"reduction": "fukui_plus", "oxidation": "fukui_minus"}


def _load_series() -> Tuple[List[dict], Dict[str, dict], Dict[str, dict]]:
    with open(os.path.join(CACHE, "pairs.json")) as fh:
        data = json.load(fh)
    with open(XTB_FILE) as fh:
        xtb = json.load(fh)
    return data["pairs"], data["species"], xtb


def kind_rows(kind: str) -> List[dict]:
    """The pairs of one kind that have an xtb result for the reactant."""
    prs, _, xtb = _load_series()
    return [p for p in prs if p["kind"] == kind and p["id"] in xtb]


def species_table(row: dict, species: Dict[str, dict], xtb: Dict[str, dict], kind: str
                  ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """(coordinates, per-atom columns, element symbols) of the reactant of one pair.

    ``resp`` is the RESP charge of the reactant. ``steric`` is the van der Waals well depth of the
    element. ``el_<symbol>`` is one for the atoms of that element. ``fukui`` is the Fukui
    function of xtb that belongs to the step (f+ to add an electron, f- to remove one). ``spin``
    is the Mulliken spin population of the radical ion that the step gives, which says where
    the electron went or where it was taken from. The radical ion is numbered in its own way, so
    its population is averaged over the atoms that the connectivity cannot tell apart, and every
    atom of the reactant takes the average of its class.
    """
    from cmfqsar.atomtypes import vdw_params
    r, q = species[row["id"]], species[row["partner"]]
    sym = r["species"]
    n = len(sym)
    cols = np.zeros((n, len(COLUMNS)))
    cols[:, 0] = r["resp"]
    cols[:, 1] = [vdw_params(s)[1] for s in sym]
    for k, e in enumerate(ELEMENTS):
        cols[:, 2 + k] = [1.0 if s == e else 0.0 for s in sym]
    cols[:, COLUMNS.index("fukui")] = xtb[row["id"]][FUKUI[kind]]
    lab_r = atom_labels(sym, r["bonds"])
    lab_q = atom_labels(q["species"], q["bonds"])
    sums: Dict[str, List[float]] = defaultdict(list)
    for lab, v in zip(lab_q, q["spin"]):
        sums[lab].append(v)
    mean = {lab: float(np.mean(v)) for lab, v in sums.items()}
    cols[:, COLUMNS.index("spin")] = [mean.get(lab, 0.0) for lab in lab_r]
    return np.asarray(r["xyz"], float), cols, sym


def feature_rows(kind: str, rows: List[dict]) -> Dict[str, Dict[str, np.ndarray]]:
    """The autocorrelation features of every field set on every grid: {set: {grid: matrix}}."""
    from cmfqsar.fields import MoleculeFields
    from cmfqsar import invariant as INV
    _, species, xtb = _load_series()
    tables = [species_table(r, species, xtb, kind) for r in rows]
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for name, cols in FIELD_SETS.items():
        idx = [COLUMNS.index(c) for c in cols]
        mols = [MoleculeFields(name=r["id"], coords=xyz, weights=W[:, idx],
                               radii=np.ones(len(sym)), symbols=list(sym),
                               atom_types=list(sym), bonds=np.zeros((0, 2), int),
                               charges=W[:, 0], charge_source="file")
                for r, (xyz, W, sym) in zip(rows, tables)]
        out[name] = {}
        for grid, (d_max, step) in SPECS.items():
            spec = INV.AutocorrelationSpec(d_max=d_max, step=step, sigma=step)
            out[name][grid] = INV.feature_matrix(mols, spec)
    return out


def descriptor_table(kind: str, rows: List[dict]) -> Dict[str, np.ndarray]:
    """The tables of the models without geometry."""
    _, species, xtb = _load_series()
    q = np.array([r["charge"] for r in rows], float)
    onehot = np.stack([(q == c).astype(float) for c in sorted(set(q))], axis=1)
    li = np.array([1.0 if r["has_li"] else 0.0 for r in rows])[:, None]
    orb = np.array([xtb[r["id"]][ORBITAL[kind]] for r in rows])[:, None]
    glob = np.array([[xtb[r["id"]][k] for k in ("E_homo", "E_lumo", "gap", "dipole")]
                     for r in rows])
    counts = np.array([[species[r["id"]]["species"].count(e) for e in ELEMENTS] for r in rows],
                      float)
    return {"charge state": np.hstack([onehot, li]),
            "orbital energy": orb,
            "orbital energy + charge state": np.hstack([orb, onehot, li]),
            "global quantum numbers": np.hstack([glob, onehot, li]),
            "element counts": np.hstack([counts, onehot, li])}


def build_kernels(kind: str, rows: List[dict], only: Optional[Tuple[str, ...]] = None
                  ) -> Dict[str, Dict[str, np.ndarray]]:
    """{model: {kernel name: kernel matrix}} for every model of the study, or for the models of
    ``only``."""
    import run_cellmodel as RC
    from cmfqsar import invariant as INV
    desc = descriptor_table(kind, rows)
    kernels: Dict[str, Dict[str, np.ndarray]] = {}
    n = len(rows)
    kernels["mean"] = {"constant": np.zeros((n, n))}
    for name, Z in desc.items():
        kernels[name] = RC.descriptor_kernels(Z)
    line = RC.descriptor_kernels(desc["orbital energy + charge state"])["linear"]
    feats = feature_rows(kind, rows)
    for name, grids in feats.items():
        alone, plus = {}, {}
        for grid, X in grids.items():
            cosine = INV.autocorrelation_kernel(X, n_bins=1)
            plain = RC.unit_kernel(INV.autocorrelation_kernel(X, n_bins=1, normalize=False))
            for kn, K in (("cosine", cosine), ("not normalised", plain)):
                alone[f"{grid}, {kn}"] = K
                plus[f"{grid}, {kn}"] = RC.unit_kernel(MIX * RC.unit_kernel(K)
                                                       + (1.0 - MIX) * line)
        kernels[name] = alone
        kernels[name + " + orbital energy and charge state"] = plus
    if only is not None:
        kernels = {m: k for m, k in kernels.items() if m in only}
    return kernels


def nested_ridge(kernels: Dict[str, np.ndarray], y: np.ndarray, groups: List[str], folds: int,
                 inner: int, seed: int) -> Dict[str, object]:
    """Predictions for every row from models fitted without its group, the kernel and the ridge
    chosen on inner folds of the training part. The eigen-decomposition of every inner training
    block is made once and used for every ridge, so that the grid is cheap."""
    import run_cellmodel as RC
    n = len(y)
    pred = np.full(n, np.nan)
    chosen = []
    fits = []
    for te in RC.group_parts(groups, folds, seed):
        tr = np.setdiff1d(np.arange(n), te)
        parts = [tr[p] for p in RC.group_parts([groups[i] for i in tr], inner, seed + 1)]
        best = None
        for name, K in kernels.items():
            sse = np.zeros(len(LAMS))
            cnt = 0
            for ip in parts:
                itr = np.setdiff1d(tr, ip)
                if len(itr) < 3:
                    continue
                w, V = np.linalg.eigh(K[np.ix_(itr, itr)])
                w = np.maximum(w, 0.0)
                m = float(np.mean(y[itr]))
                c = V.T @ (y[itr] - m)
                Kt = K[np.ix_(ip, itr)] @ V
                for j, lam in enumerate(LAMS):
                    p = m + Kt @ (c / (w + lam))
                    sse[j] += float(np.sum((y[ip] - p) ** 2))
                cnt += len(ip)
            if cnt == 0:
                continue
            j = int(np.argmin(sse))
            if best is None or sse[j] / cnt < best[0]:
                best = (sse[j] / cnt, name, LAMS[j])
        _, name, lam = best
        K = kernels[name]
        w, V = np.linalg.eigh(K[np.ix_(tr, tr)])
        w = np.maximum(w, 0.0)
        m = float(np.mean(y[tr]))
        c = V.T @ (y[tr] - m)
        dual = V @ (c / (w + lam))
        pred[te] = m + K[np.ix_(te, tr)] @ dual
        chosen.append({"kernel": name, "lam": float(lam), "n_test": int(len(te))})
        fits.append({"te": te, "tr": tr, "kernel": name, "lam": float(lam), "dual": dual,
                     "mean": m})
    return {"predicted": pred, "chosen": chosen, "fits": fits}


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


#: the models that the check on the other free-energy columns refits
COLUMN_MODELS = ("orbital energy + charge state", "fields + Fukui", "fields + Fukui + spin")


def models_stage(kind: str, designs: Tuple[str, ...] = ("families", "formulae"),
                 column: Optional[str] = None) -> dict:
    """The models of the study. With ``column`` (one of OTHER_FREE_ENERGIES) the label is the
    potential made from that free-energy column and only the models of COLUMN_MODELS are fitted."""
    import time
    rows = kind_rows(kind)
    if column is not None:
        rows = [r for r in rows if r.get("E_" + column) is not None]
        y = np.array([r["E_" + column] for r in rows])
    else:
        y = np.array([r["E"] for r in rows])
    fam = [r["family"] for r in rows]
    form = [r["formula"] for r in rows]
    print(f"{kind}{'' if column is None else ', ' + column}: {len(rows)} species", flush=True)
    kernels = build_kernels(kind, rows, only=None if column is None else COLUMN_MODELS)
    out: dict = {"kind": kind, "n": len(rows), "column": column or FREE_ENERGY,
                 "ids": [r["id"] for r in rows],
                 "families": fam, "formulae": form, "y": y.tolist(), "designs": {}}
    for design in designs:
        res: Dict[str, dict] = {}
        for model, ks in kernels.items():
            t0 = time.time()
            errs, preds, chosen = [], [], []
            seeds = (0,) if design == "families" else GROUP_REPEATS
            for seed in seeds:
                if design == "families":
                    fit = nested_ridge(ks, y, fam, folds=len(set(fam)), inner=len(set(fam)) - 1,
                                       seed=seed)
                else:
                    fit = nested_ridge(ks, y, form, folds=FOLDS, inner=INNER, seed=seed)
                preds.append(fit["predicted"])
                errs.append(np.abs(fit["predicted"] - y))
                chosen.extend(c["kernel"] for c in fit["chosen"])
            err = np.mean(errs, axis=0)
            pred = np.mean(preds, axis=0)
            res[model] = {"abs_errors": err.tolist(), "mae": float(err.mean()),
                          "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
                          "rank": spearman(pred, y),
                          "kernels_chosen": {k: chosen.count(k) for k in sorted(set(chosen))}}
            print(f"  {design:<9} {model:<52} MAE {err.mean():.3f} V  rank "
                  f"{res[model]['rank']:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        out["designs"][design] = res
    name = f"models_{kind}.json" if column is None else f"models_{kind}_{column}.json"
    with open(os.path.join(RESULTS, name), "w") as fh:
        json.dump(out, fh)
    return out


# ------------------------------------------------------------------------------------ the co-field
#: the model whose atom shares are read: the one that needs only the reactant. The spin population
#: of the radical ion is the target of this test, so it cannot be an input.
COFIELD_MODEL = "fields + Fukui"
COFIELD_SEEDS = (0, 1, 2)
#: a spin population within this of the largest one counts as the largest
TIE = 1e-9


def fold_to_heavy(values, symbols: List[str], bonds) -> Tuple[np.ndarray, np.ndarray]:
    """(indices of the heavy atoms, their numbers), each hydrogen atom added to the heavy atom
    that it is bonded to. A hydrogen atom bonded to no heavy atom is left out."""
    v = np.asarray(values, float).copy()
    neighbours: Dict[int, List[int]] = defaultdict(list)
    for a, b in bonds:
        neighbours[a].append(b)
        neighbours[b].append(a)
    for i, s in enumerate(symbols):
        if s == "H":
            owners = [j for j in neighbours[i] if symbols[j] != "H"]
            if owners:
                v[owners[0]] += v[i]
    heavy = np.array([i for i, s in enumerate(symbols) if s != "H"], int)
    return heavy, v[heavy]


def naming_scores(named: int, spin: np.ndarray) -> Tuple[float, float]:
    """(spin population on the named heavy atom, 1.0 if it is the atom with the most spin)."""
    best = float(np.max(spin))
    return float(spin[named]), float(spin[named] >= best - TIE)


def split_fit(fit: dict, meta: Dict[str, dict], mols: list) -> Dict[int, np.ndarray]:
    """The prediction of one outer fold, split over the atoms of every held-out species.

    The model is a linear kernel on the autocorrelation channels, so the prediction is a dot
    product of one vector with the channels of the species, and a channel is a sum over pairs of
    atoms (cmfqsar.invariant.atom_contributions). The numbers of a species add up to its
    prediction minus the mean of the training labels.
    """
    from cmfqsar import invariant as INV
    m = meta[fit["kernel"]]
    c = INV.channel_coefficients(m["X"][fit["tr"]], m["scale"], fit["dual"] / m["unit"],
                                 normalize=m["normalize"])
    return {int(i): INV.atom_contributions(mols[i], c, scale=m["scale"], spec=m["spec"],
                                           normalize=m["normalize"]) for i in fit["te"]}


def cofield_kernels(kind: str, rows: List[dict]):
    """(kernels, meta, molecules) of the model that is read. The kernels are those that
    build_kernels gives this model alone, and meta keeps what is needed to split them."""
    from cmfqsar.fields import MoleculeFields
    from cmfqsar import invariant as INV
    import run_cellmodel as RC
    _, species, xtb = _load_series()
    tables = [species_table(r, species, xtb, kind) for r in rows]
    idx = [COLUMNS.index(c) for c in FIELD_SETS[COFIELD_MODEL]]
    mols = [MoleculeFields(name=r["id"], coords=xyz, weights=W[:, idx], radii=np.ones(len(sym)),
                           symbols=list(sym), atom_types=list(sym),
                           bonds=np.zeros((0, 2), int), charges=W[:, 0], charge_source="file")
            for r, (xyz, W, sym) in zip(rows, tables)]
    kernels: Dict[str, np.ndarray] = {}
    meta: Dict[str, dict] = {}
    for grid, (d_max, step) in SPECS.items():
        spec = INV.AutocorrelationSpec(d_max=d_max, step=step, sigma=step)
        X = INV.feature_matrix(mols, spec)
        scale = INV.channel_scale(X, 1)
        raw = INV.autocorrelation_kernel(X, n_bins=1, normalize=False)
        unit = float(np.mean(np.diag(raw)))
        kernels[f"{grid}, cosine"] = INV.autocorrelation_kernel(X, n_bins=1)
        meta[f"{grid}, cosine"] = {"X": X, "scale": scale, "spec": spec, "normalize": True,
                                   "unit": 1.0}
        kernels[f"{grid}, not normalised"] = RC.unit_kernel(raw)
        meta[f"{grid}, not normalised"] = {"X": X, "scale": scale, "spec": spec,
                                           "normalize": False, "unit": unit if unit > 0 else 1.0}
    return kernels, meta, mols, tables


def cofield_stage(kind: str) -> dict:
    """Which atom does the model name, and does the radical ion keep its spin there?

    For every species, out of fold, the prediction is split over the atoms and the hydrogen atoms
    are added to their heavy neighbour. The named atom is the one with the largest absolute share
    (the reading was fixed before the numbers were seen). The reference atom is the one on which
    the radical ion carries most of its spin: where the electron went in a reduction, where the
    hole is in an oxidation. Two other picks are scored the same way: the heavy atom with the
    largest Fukui function of the reactant, and a random heavy atom (its expected score, exactly).
    A third pick, the atom with the largest share in the direction that makes the step easier,
    is recorded and not used for the gate.
    """
    rows = kind_rows(kind)
    _, species, _ = _load_series()
    y = np.array([r["E"] for r in rows])
    fam = [r["family"] for r in rows]
    form = [r["formula"] for r in rows]
    n = len(rows)
    kernels, meta, mols, tables = cofield_kernels(kind, rows)
    sign = 1.0 if kind == "reduction" else -1.0
    ref = []
    for r, (_, W, sym) in zip(rows, tables):
        bonds = species[r["id"]]["bonds"]
        heavy, spin = fold_to_heavy(W[:, COLUMNS.index("spin")], sym, bonds)
        _, fuk = fold_to_heavy(W[:, COLUMNS.index("fukui")], sym, bonds)
        ref.append({"heavy": heavy, "spin": spin, "fukui": fuk, "symbols": sym, "bonds": bonds})
    out: dict = {"kind": kind, "n": n, "ids": [r["id"] for r in rows], "formulae": form,
                 "families": fam, "model": COFIELD_MODEL, "designs": {}}
    random_spin = np.array([float(np.mean(d["spin"])) if len(d["spin"]) else 0.0 for d in ref])
    random_hit = np.array([float(np.mean(d["spin"] >= np.max(d["spin"]) - TIE))
                           if len(d["spin"]) else 0.0 for d in ref])
    oracle_spin = np.array([float(np.max(d["spin"])) if len(d["spin"]) else 0.0 for d in ref])
    names = ("model_spin", "model_hit", "fukui_spin", "fukui_hit", "direction_spin",
             "direction_hit")
    for design, seeds in (("formulae", COFIELD_SEEDS), ("families", (0,))):
        total = {k: np.zeros(n) for k in names}
        max_gap = 0.0
        pairs_seen: Counter = Counter()
        for seed in seeds:
            if design == "families":
                fit = nested_ridge(kernels, y, fam, folds=len(set(fam)),
                                   inner=len(set(fam)) - 1, seed=seed)
            else:
                fit = nested_ridge(kernels, y, form, folds=FOLDS, inner=INNER, seed=seed)
            for f in fit["fits"]:
                for i, contrib in split_fit(f, meta, mols).items():
                    max_gap = max(max_gap, abs(f["mean"] + float(contrib.sum())
                                               - float(fit["predicted"][i])))
                    d = ref[i]
                    if not len(d["heavy"]):
                        continue
                    _, share = fold_to_heavy(contrib, d["symbols"], d["bonds"])
                    pick = {"model": int(np.argmax(np.abs(share))),
                            "fukui": int(np.argmax(d["fukui"])),
                            "direction": int(np.argmax(sign * share))}
                    for key, atom in pick.items():
                        s, h = naming_scores(atom, d["spin"])
                        total[key + "_spin"][i] += s
                        total[key + "_hit"][i] += h
                    if seed == seeds[0]:
                        truth = d["symbols"][int(d["heavy"][int(np.argmax(d["spin"]))])]
                        named = d["symbols"][int(d["heavy"][pick["model"]])]
                        pairs_seen[(truth, named)] += 1
        res = {k: (v / len(seeds)).tolist() for k, v in total.items()}
        res.update({"random_spin": random_spin.tolist(), "random_hit": random_hit.tolist(),
                    "oracle_spin": oracle_spin.tolist(), "max_gap": max_gap,
                    "seeds": list(seeds),
                    "element_pairs": [[t, nm, c] for (t, nm), c in pairs_seen.most_common()]})
        out["designs"][design] = res
        print(f"  {kind} {design}: largest gap between the split and the prediction "
              f"{max_gap:.2e}; spin on the named atom {np.mean(res['model_spin']):.3f}, Fukui "
              f"{np.mean(res['fukui_spin']):.3f}, random {random_spin.mean():.3f}, best "
              f"{oracle_spin.mean():.3f}", flush=True)
    with open(os.path.join(RESULTS, f"cofield_{kind}.json"), "w") as fh:
        json.dump(out, fh)
    return out


# ------------------------------------------------------------------- the lithium-coordinated species
def strip_lithium(sp: dict) -> Tuple[List[str], List[List[int]], int]:
    """(elements, bonds, number of lithium atoms) of a species without its lithium atoms."""
    keep = [i for i, e in enumerate(sp["species"]) if e != "Li"]
    new = {old: k for k, old in enumerate(keep)}
    bonds = [[new[a], new[b]] for a, b in sp["bonds"] if a in new and b in new]
    return [sp["species"][i] for i in keep], bonds, len(sp["species"]) - len(keep)


def lithium_pairs(kind: str) -> List[Tuple[dict, dict]]:
    """(reactant with lithium, its free molecule) for every reactant with lithium whose molecule
    without the lithium atoms, at the charge lowered by their number, is also a reactant."""
    _, species, _ = _load_series()
    rows = kind_rows(kind)
    free = {(r["key"], r["charge"]): r for r in rows if not r["has_li"]}
    out = []
    for r in rows:
        if not r["has_li"]:
            continue
        el, bonds, n_li = strip_lithium(species[r["id"]])
        if not el:
            continue
        m = free.get((graph_key(el, bonds), r["charge"] - n_li))
        if m is not None:
            out.append((r, m))
    return out


LITHIUM_MODELS = (
    "mean",
    "orbital energy and charge state, lithium species",
    "orbital energy and charge state, free molecule",
    "fields + Fukui, lithium species",
    "fields + Fukui, free molecule",
    "computed potential of the free molecule",
)
#: (name, reference model, model that is tested); the first is the gate. A positive difference
#: means that the tested model has the smaller error.
LITHIUM_COMPARISONS = (
    ("gate: the fields of the lithium species against the fields of the free molecule",
     "fields + Fukui, free molecule", "fields + Fukui, lithium species"),
    ("the fields of the lithium species against their orbital energy",
     "orbital energy and charge state, lithium species", "fields + Fukui, lithium species"),
    ("the fields of the lithium species against the computed potential of the free molecule",
     "computed potential of the free molecule", "fields + Fukui, lithium species"),
    ("the orbital energy of the lithium species against that of the free molecule",
     "orbital energy and charge state, free molecule",
     "orbital energy and charge state, lithium species"),
    ("the fields of the lithium species against the mean", "mean", "fields + Fukui, lithium species"),
)


def lithium_stage(kind: str) -> dict:
    """The sub-series of lithium-coordinated species: the model on the species against the same
    model on its free molecule (see the module text)."""
    import time
    import run_cellmodel as RC
    prs = lithium_pairs(kind)
    crows = [c for c, _ in prs]
    frows = [f for _, f in prs]
    y = np.array([c["E"] for c in crows])
    y_free = np.array([f["E"] for f in frows])
    groups = [f["formula"] for f in frows]
    print(f"{kind}: {len(prs)} lithium species, {len(set(groups))} free molecules (formulae)",
          flush=True)
    wanted = ("mean", "orbital energy + charge state", "fields + Fukui")
    ck = build_kernels(kind, crows, only=wanted)
    fk = build_kernels(kind, frows, only=wanted)
    kernels = {
        LITHIUM_MODELS[0]: ck["mean"],
        LITHIUM_MODELS[1]: ck["orbital energy + charge state"],
        LITHIUM_MODELS[2]: fk["orbital energy + charge state"],
        LITHIUM_MODELS[3]: ck["fields + Fukui"],
        LITHIUM_MODELS[4]: fk["fields + Fukui"],
        LITHIUM_MODELS[5]: RC.descriptor_kernels(y_free[:, None]),
    }
    res: Dict[str, dict] = {}
    for model, ks in kernels.items():
        t0 = time.time()
        errs, preds = [], []
        for seed in GROUP_REPEATS:
            fit = nested_ridge(ks, y, groups, folds=FOLDS, inner=INNER, seed=seed)
            preds.append(fit["predicted"])
            errs.append(np.abs(fit["predicted"] - y))
        err = np.mean(errs, axis=0)
        pred = np.mean(preds, axis=0)
        res[model] = {"abs_errors": err.tolist(), "mae": float(err.mean()),
                      "rank": spearman(pred, y)}
        print(f"  {model:<52} MAE {err.mean():.3f} V  rank {res[model]['rank']:.3f}  "
              f"({time.time() - t0:.0f} s)", flush=True)
    out = {"kind": kind, "n": len(prs), "ids": [c["id"] for c in crows],
           "free_ids": [f["id"] for f in frows], "formulae": groups,
           "complex_formulae": [c["formula"] for c in crows],
           "families": [c["family"] for c in crows], "y": y.tolist(), "y_free": y_free.tolist(),
           "models": res}
    with open(os.path.join(RESULTS, f"lithium_{kind}.json"), "w") as fh:
        json.dump(out, fh)
    return out


# ------------------------------------------------------------------------------------- the report
#: the comparisons that are read: (name, reference model, model that is tested). The first is the
#: one of the gate. A positive difference means that the tested model has the smaller error.
GATE_REFERENCE = "orbital energy + charge state"
GATE_MODEL = "fields + Fukui + spin"
COMPARISONS = (
    ("gate: the fields against the orbital energy", GATE_REFERENCE, GATE_MODEL),
    ("the fields from the reactant alone against the orbital energy", GATE_REFERENCE,
     "fields + Fukui"),
    ("the fields against the global quantum numbers", "global quantum numbers", GATE_MODEL),
    ("the fields added to the orbital energy", GATE_REFERENCE,
     GATE_MODEL + " + orbital energy and charge state"),
    ("the spin population added to the fields", "fields", "fields + spin"),
    ("the Fukui function added to the fields", "fields", "fields + Fukui"),
    ("the fields against the element counts", "element counts", "fields"),
)


def read_models(kind: str) -> dict:
    with open(os.path.join(RESULTS, f"models_{kind}.json")) as fh:
        return json.load(fh)


def comparisons(data: dict, design: str, draws: int = 2000) -> List[dict]:
    import run_labelmodel as RL
    res = data["designs"][design]
    out = []
    for name, ref, model in COMPARISONS:
        iv = RL.paired_group_interval(res[ref]["abs_errors"], res[model]["abs_errors"],
                                      data["formulae"], seed=0, draws=draws)
        out.append({"name": name, "reference": ref, "model": model, **iv})
    return out


def by_family(data: dict, design: str, models: Tuple[str, ...]) -> Dict[str, Dict[str, float]]:
    res = data["designs"][design]
    fam = np.array(data["families"])
    return {f: {m: float(np.mean(np.array(res[m]["abs_errors"])[fam == f])) for m in models}
            for f in sorted(set(fam))}


#: the comparisons of the co-field test: (name, tested pick, reference pick, quantity). A positive
#: difference means that the tested pick has the larger value.
COFIELD_COMPARISONS = (
    ("gate: the co-field against a random heavy atom", "model", "random", "spin"),
    ("the co-field against a random heavy atom", "model", "random", "hit"),
    ("the co-field against the largest Fukui function", "model", "fukui", "spin"),
    ("the co-field against the largest Fukui function", "model", "fukui", "hit"),
    ("the largest Fukui function against a random heavy atom", "fukui", "random", "spin"),
    ("the largest Fukui function against a random heavy atom", "fukui", "random", "hit"),
    ("the atom of largest share in the easier direction against a random heavy atom",
     "direction", "random", "spin"),
    # read after the numbers above were seen: exploratory, not part of the gate
    ("exploratory: the atom of largest share in the easier direction against the largest "
     "Fukui function", "direction", "fukui", "spin"),
    ("exploratory: the atom of largest share in the easier direction against the largest "
     "Fukui function", "direction", "fukui", "hit"),
)


def read_cofield(kind: str) -> Optional[dict]:
    path = os.path.join(RESULTS, f"cofield_{kind}.json")
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def cofield_comparisons(data: dict, design: str, draws: int = 2000) -> List[dict]:
    import run_labelmodel as RL
    res = data["designs"][design]
    out = []
    for name, test, ref, what in COFIELD_COMPARISONS:
        iv = RL.paired_group_interval(res[f"{test}_{what}"], res[f"{ref}_{what}"],
                                      data["formulae"], seed=0, draws=draws)
        out.append({"name": name, "quantity": what, "tested": test, "reference": ref, **iv})
    return out


def read_lithium(kind: str) -> Optional[dict]:
    path = os.path.join(RESULTS, f"lithium_{kind}.json")
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def lithium_comparisons(data: dict, draws: int = 2000) -> List[dict]:
    """The comparisons of the sub-series; whole free molecules (by formula) are resampled."""
    import run_labelmodel as RL
    out = []
    for name, ref, model in LITHIUM_COMPARISONS:
        iv = RL.paired_group_interval(data["models"][ref]["abs_errors"],
                                      data["models"][model]["abs_errors"], data["formulae"],
                                      seed=0, draws=draws)
        out.append({"name": name, "reference": ref, "model": model, **iv})
    return out


#: the largest change of the gate difference that the finding allows, in volts, and the smallest
#: rank correlation between the labels of two free-energy columns
COLUMN_TOLERANCE_V = 0.02
COLUMN_MIN_RANK = 0.99


def read_column_models(kind: str, column: str) -> Optional[dict]:
    path = os.path.join(RESULTS, f"models_{kind}_{column}.json")
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def columns_report(kind: str, rep_kind: dict) -> dict:
    """For each other free-energy column: the rank correlation of its potentials with the main
    ones and the gate difference (reference minus gate model) in both designs, next to that of
    the main column."""
    prs, _, xtb = _load_series()
    rows = [p for p in prs if p["kind"] == kind and p["id"] in xtb]
    out: Dict[str, dict] = {}
    for column in OTHER_FREE_ENERGIES:
        data = read_column_models(kind, column)
        if data is None:
            continue
        ok = [p for p in rows if p.get("E_" + column) is not None]
        entry = {"n": data["n"],
                 "rank_with_main": spearman(np.array([p["E"] for p in ok]),
                                            np.array([p["E_" + column] for p in ok])),
                 "sd_of_difference_V": float(np.std([p["E_" + column] - p["E"] for p in ok])),
                 "designs": {}}
        for design in data["designs"]:
            import run_labelmodel as RL
            res = data["designs"][design]
            iv = RL.paired_group_interval(res[GATE_REFERENCE]["abs_errors"],
                                          res[GATE_MODEL]["abs_errors"], data["formulae"],
                                          seed=0, draws=2000)
            entry["designs"][design] = {
                "reference_mae": res[GATE_REFERENCE]["mae"], "model_mae": res[GATE_MODEL]["mae"],
                "fields_fukui_mae": res["fields + Fukui"]["mae"], **iv,
                "main": {k: rep_kind[design]["comparisons"][0][k]
                         for k in ("mean", "low", "high", "excludes_zero")}}
        out[column] = entry
    return out


def columns_stable(rep: dict) -> Optional[bool]:
    """The verdict on the check of the other free-energy columns; None if a reading is missing."""
    readings = 0
    stable = True
    for kind in ("reduction", "oxidation"):
        cols = rep.get(kind, {}).get("columns", {})
        for column in OTHER_FREE_ENERGIES:
            if column not in cols:
                return None
            if cols[column]["rank_with_main"] < COLUMN_MIN_RANK:
                stable = False
            for design in ("families", "formulae"):
                d = cols[column]["designs"].get(design)
                if d is None:
                    return None
                readings += 1
                if abs(d["mean"] - d["main"]["mean"]) >= COLUMN_TOLERANCE_V:
                    stable = False
                if bool(d["excludes_zero"]) != bool(d["main"]["excludes_zero"]):
                    stable = False
    return stable if readings == 8 else None


# ---------------------------------------------------------------------------- measured onsets
ONSETS_FILE = os.path.join(ROOT, "examples", "interphase_onsets", "onsets.csv")
ONSET_MIN_SPECIES = 6
ONSET_AGREEMENT = 0.80


def read_onsets(path: str = ONSETS_FILE) -> List[dict]:
    """The rows of the file of measured values, with the numbers read as numbers."""
    import csv
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["low_V"], r["high_V"] = float(r["low_V"]), float(r["high_V"])
        r["charge"] = int(r["charge"])
        r["mid_V"] = 0.5 * (r["low_V"] + r["high_V"])
        r["mixture"] = r["note"].strip().lower().startswith("mixture")
    return rows


def smiles_key(smiles: str) -> str:
    """The graph key of a molecule given as SMILES: the same key that the series uses."""
    from rdkit import Chem
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    return graph_key([a.GetSymbol() for a in mol.GetAtoms()],
                     [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()])


def onset_species(rows: List[dict]) -> Dict[Tuple[str, str], dict]:
    """One entry per kind and species: the values of the rows that are for a single species."""
    out: Dict[Tuple[str, str], dict] = {}
    for r in rows:
        e = out.setdefault((r["kind"], r["species"]), {
            "kind": r["kind"], "species": r["species"], "charge": r["charge"],
            "smiles": r.get("smiles", ""), "single": [], "mixture": []})
        e["mixture" if r["mixture"] else "single"].append(r["mid_V"])
    for e in out.values():
        e["measured"] = float(np.median(e["single"])) if e["single"] else None
    return out


def onset_repeatability(rows: List[dict]) -> Optional[float]:
    """The largest difference between two single-species values of one species, in volts."""
    by: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    for r in rows:
        if not r["mixture"]:
            by[(r["kind"], r["species"])].append(r["mid_V"])
    diffs = [max(v) - min(v) for v in by.values() if len(v) >= 2]
    return max(diffs) if diffs else None


def onset_agreement(measured: np.ndarray, computed: np.ndarray, repeat: float) -> Tuple[int, float]:
    """The number of separated pairs and the share of them whose computed order is the same."""
    n = k = 0
    for i in range(len(measured)):
        for j in range(i + 1, len(measured)):
            d = measured[i] - measured[j]
            if abs(d) <= repeat:
                continue
            n += 1
            k += int(d * (computed[i] - computed[j]) > 0)
    return n, (k / n if n else float("nan"))


def onset_read(matched: List[dict], repeat: Optional[float]) -> dict:
    """The reading of one kind from its matched species. See the stage text."""
    out = {"n_matched": len(matched), "n_single": sum(1 for m in matched if m["measured"] is not None)}
    single = [m for m in matched if m["measured"] is not None]
    out["decided"] = bool(len(single) >= ONSET_MIN_SPECIES and repeat is not None)
    if len(single) >= 3:
        meas = np.array([m["measured"] for m in single])
        comp = np.array([m["computed"] for m in single])
        out["rank"] = spearman(meas, comp)
        if repeat is not None:
            n, share = onset_agreement(meas, comp, repeat)
            out["separated_pairs"], out["agreement"] = n, share
    out["holds"] = (bool(out.get("agreement", 0.0) >= ONSET_AGREEMENT) if out["decided"] else None)
    return out


def onsets_stage() -> dict:
    rows = read_onsets()
    keyed = {}
    import csv
    with open(ONSETS_FILE, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            keyed[(r["kind"], r["species"])] = r.get("smiles", "")
    species = onset_species(rows)
    with open(os.path.join(CACHE, "pairs.json")) as fh:
        prs = json.load(fh)["pairs"]
    repeat = onset_repeatability(rows)
    out: dict = {"repeatability_V": repeat, "min_species": ONSET_MIN_SPECIES,
                 "agreement": ONSET_AGREEMENT, "kinds": {}}
    for kind in ("reduction", "oxidation"):
        matched, unmatched = [], []
        for (k, name), e in species.items():
            if k != kind:
                continue
            smi = keyed[(k, name)]
            key = smiles_key(smi) if smi else None
            cand = [p for p in prs if p["kind"] == kind and p["key"] == key
                    and p["charge"] == e["charge"] and not p["has_li"]] if key else []
            if cand:
                e = dict(e, computed=float(cand[0]["E"]), formula=cand[0]["formula"])
                matched.append(e)
            else:
                unmatched.append({"species": name, "measured": e["measured"],
                                  "values_mixture": e["mixture"]})
        res = onset_read(matched, repeat)
        res["species"] = [{"species": m["species"], "measured": m["measured"],
                           "mixture_values": m["mixture"], "computed": m["computed"]}
                          for m in matched]
        res["unmatched"] = unmatched
        out["kinds"][kind] = res
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "onsets.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def report_stage() -> dict:
    out = {}
    for kind in ("reduction", "oxidation"):
        if not os.path.isfile(os.path.join(RESULTS, f"models_{kind}.json")):
            continue
        data = read_models(kind)
        out[kind] = {d: {"comparisons": comparisons(data, d),
                         "gate_holds": None} for d in data["designs"]}
        for d, v in out[kind].items():
            gate = v["comparisons"][0]
            v["gate_holds"] = bool(gate["low"] > 0)
        co = read_cofield(kind)
        if co is not None:
            out[kind]["cofield"] = {d: {"comparisons": cofield_comparisons(co, d)}
                                    for d in co["designs"]}
            for v in out[kind]["cofield"].values():
                v["gate_holds"] = bool(v["comparisons"][0]["low"] > 0)
        li = read_lithium(kind)
        if li is not None:
            comps = lithium_comparisons(li)
            out[kind]["lithium"] = {"comparisons": comps,
                                    "gate_holds": bool(comps[0]["low"] > 0)}
        cols = columns_report(kind, out[kind])
        if cols:
            out[kind]["columns"] = cols
    stable = columns_stable(out)
    if stable is not None:
        out["columns_stable"] = stable
    with open(os.path.join(RESULTS, "report.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def _v(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}"


def cofield_lines(kind: str, rep: dict) -> List[str]:
    """The part of the table that says which atom the co-field names."""
    co = read_cofield(kind)
    if co is None or "cofield" not in rep.get(kind, {}):
        return []
    lines = [f"### {kind.capitalize()}: the atom that the model names", "",
             f"The model is '{co['model']}', which needs only the reactant. Out of fold, its "
             "prediction is split over the atoms (the hydrogen atoms are added to their heavy "
             "neighbour). The named atom is the one with the largest absolute share. The atom of "
             "reference is the one on which the radical ion carries most of its spin. The "
             "spin populations of all heavy atoms add up to about one.", ""]
    for d, title in (("formulae", "whole formulae held out, three repeats"),
                     ("families", "whole families held out")):
        if d not in co["designs"]:
            continue
        r = co["designs"][d]
        mean = lambda key: float(np.mean(r[key]))
        lines += [f"Design: {title}. Largest difference between the split and the prediction: "
                  f"{r['max_gap']:.1e} V.", "",
                  "| Pick of the atom | Mean spin population on the picked atom | Share of "
                  "species where the picked atom has the most spin |", "|---|---:|---:|"]
        for label, key in (("co-field: largest absolute share", "model"),
                           ("largest Fukui function of the reactant", "fukui"),
                           ("largest share in the direction that makes the step easier",
                            "direction"),
                           ("random heavy atom (expected value)", "random"),
                           ("the atom with the most spin (best possible)", "oracle")):
            hit = "" if key == "oracle" else _v(mean(key + "_hit"))
            lines.append(f"| {label} | {_v(mean(key + '_spin'))} | {hit or '1.000'} |")
        lines += ["", "Differences. A positive difference means that the first pick has the "
                  "larger value. The interval is 95 %, from resampling whole formulae.", "",
                  "| Comparison | Quantity | Difference | Interval | Interval excludes zero |",
                  "|---|---|---:|---|---|"]
        for c in rep[kind]["cofield"][d]["comparisons"]:
            q = ("spin population on the picked atom" if c["quantity"] == "spin"
                 else "share of species with the picked atom at the most spin")
            lines.append(f"| {c['name']} | {q} | {_v(c['mean'])} | {_v(c['low'])} to "
                         f"{_v(c['high'])} | {'yes' if c['excludes_zero'] else 'no'} |")
        lines.append("")
        if d == "formulae":
            top = r["element_pairs"][:8]
            lines += ["Element of the atom with the most spin and element of the atom that the "
                      "co-field names (one repeat), the eight most common pairs.", "",
                      "| Atom with the most spin | Atom named by the co-field | Species |",
                      "|---|---|---:|"]
            lines += [f"| {t} | {nm} | {c} |" for t, nm, c in top]
            lines.append("")
    return lines


def lithium_lines(kind: str, rep: dict) -> List[str]:
    """The part of the table on the sub-series of lithium-coordinated species."""
    li = read_lithium(kind)
    if li is None or "lithium" not in rep.get(kind, {}):
        return []
    n_free = len(set(li["formulae"]))
    lines = [f"### {kind.capitalize()}: lithium-coordinated species against their free molecule",
             "",
             f"The sub-series has {li['n']} reactants with lithium. Each has a free molecule "
             f"(the same atoms and bonds without the lithium atoms) that is also a reactant. "
             f"There are {n_free} different free molecules (formulae). Whole free molecules are "
             "held out together, five folds, three repeats. Error of the potential in volts.", "",
             "| Model | Error in V | Rank correlation |", "|---|---:|---:|"]
    for m in LITHIUM_MODELS:
        lines.append(f"| {m} | {_v(li['models'][m]['mae'])} | {_v(li['models'][m]['rank'])} |")
    lines += ["", "Differences. A positive difference means that the tested model has the smaller "
              "error. The interval is 95 %, from resampling whole free molecules.", "",
              "| Comparison | Reference model | Tested model | Difference, V | Interval, V | "
              "Interval excludes zero |", "|---|---|---|---:|---|---|"]
    for c in rep[kind]["lithium"]["comparisons"]:
        lines.append(f"| {c['name']} | {c['reference']} | {c['model']} | {_v(c['mean'])} | "
                     f"{_v(c['low'])} to {_v(c['high'])} | "
                     f"{'yes' if c['excludes_zero'] else 'no'} |")
    lines.append("")
    return lines


def column_lines(rep: dict) -> List[str]:
    """The part of the table on the two other free-energy columns."""
    lines = []
    for kind in ("reduction", "oxidation"):
        cols = rep.get(kind, {}).get("columns")
        if not cols:
            continue
        if not lines:
            lines += ["## Does the finding depend on the free-energy column?", "",
                      f"The set holds three free-energy columns. The main one is "
                      f"{FREE_ENERGY}. The potentials were formed again from each of the two "
                      "others, and the models of the gate were fitted again. The difference is "
                      "the error of 'orbital energy + charge state' minus the error of 'fields + "
                      "Fukui + spin'. A positive difference means that the fields are better. "
                      f"The finding is stable if, in every reading, the difference is within "
                      f"{COLUMN_TOLERANCE_V:.2f} V of that of the main column, its interval "
                      "excludes zero exactly when the interval of the main column does, and the "
                      f"rank correlation between the potentials of two columns is at least "
                      f"{COLUMN_MIN_RANK:.2f}.", "",
                      "| Kind | Free-energy column | Design | Rank correlation with the main "
                      "column | Standard deviation of the change of the potential, V | "
                      "Difference, V | Interval, V | Interval excludes zero |",
                      "|---|---|---|---:|---:|---:|---|---|"]
        for column in OTHER_FREE_ENERGIES:
            e = cols.get(column)
            if e is None:
                continue
            for design, d in e["designs"].items():
                m = d["main"]
                lines.append(
                    f"| {kind} | {column} | {design} held out | {_v(e['rank_with_main'], 4)} | "
                    f"{_v(e['sd_of_difference_V'])} | {_v(d['mean'])} | {_v(d['low'])} to "
                    f"{_v(d['high'])} | {'yes' if d['excludes_zero'] else 'no'} |")
                lines.append(
                    f"| {kind} | {FREE_ENERGY} (main) | {design} held out | 1.0000 | 0.000 | "
                    f"{_v(m['mean'])} | {_v(m['low'])} to {_v(m['high'])} | "
                    f"{'yes' if m['excludes_zero'] else 'no'} |")
    if lines:
        verdict = rep.get("columns_stable")
        lines += ["", "The finding is stable: " + {True: "yes", False: "no",
                                                      None: "not decided (a reading is missing)"
                                                      }[verdict], ""]
    return lines


def onset_lines() -> List[str]:
    """The section of the table on the check against measured onsets."""
    path = os.path.join(RESULTS, "onsets.json")
    if not os.path.isfile(path):
        return []
    with open(path) as fh:
        rep = json.load(fh)
    rp = rep["repeatability_V"]
    with open(os.path.join(os.path.dirname(ONSETS_FILE), "sources.csv"), encoding="utf-8") as fh:
        n_papers = sum(1 for line in fh if line.strip()) - 1
    out = ["## The check against measured onsets", "",
           f"The values were read by hand from {n_papers} papers, with rules that were written "
           "before any computed potential of these species was looked at (the README of "
           "`examples/interphase_onsets`). The values of three of the papers and of two tables "
           "of a fourth were added on 9 December 2026, after the computed potentials had been "
           "seen; the rules were not changed. A species is matched to the series by the graph of "
           "its molecule, its charge and the kind. The check is read only with at least "
           f"{rep['min_species']} matched species that have a value for a single species. The "
           "repeatability is the largest difference between two values of one species: "
           + (f"{_v(rp, 1)} V." if rp is not None else "not available."), ""]
    for kind in ("reduction", "oxidation"):
        k = rep["kinds"][kind]
        out += [f"**{kind.capitalize()}.** {k['n_matched']} species are matched, {k['n_single']} "
                "with a value for a single species. "
                + ("The check is not decided." if not k["decided"] else
                   f"The computed order agrees with the measured order for {_v(k['agreement'], 2)} "
                   f"of {k['separated_pairs']} separated pairs, and the check "
                   + ("holds." if k["holds"] else "does not hold.")), "",
                "| Species | Measured, V against Li/Li+ | Computed with this program, V | "
                "Value for a single species |", "|---|---:|---:|---|"]
        for m in k["species"]:
            if m["measured"] is not None:
                meas, single = _v(m["measured"], 2), "yes"
            else:
                meas, single = f"{_v(m['mixture_values'][0], 2)} (mixture)", "no"
            out.append(f"| {m['species']} | {meas} | {_v(m['computed'], 2)} | {single} |")
        out += ["", "Measured species without a member in the series: "
                + (", ".join(u["species"] for u in k["unmatched"]) or "none") + ".", ""]
    return out


def write_table() -> str:
    """The table of results in plain words."""
    rep = report_stage()
    lines = ["# Part (a) of item BT13: the first electron transfer of the electrolyte species", ""]
    for kind in ("reduction", "oxidation"):
        if kind not in rep:
            continue
        data = read_models(kind)
        lines += [f"## {kind.capitalize()}: {data['n']} species", "",
                  "Mean absolute error of the potential in volts, on species that the model has "
                  "not seen. In the design 'whole families held out' every chemical family is "
                  "left out in turn. In the design 'whole formulae held out' the isomers of one "
                  "formula are left out together, five folds, three repeats.", "",
                  "| Model | Whole families held out, error in V | Whole formulae held out, "
                  "error in V | Rank correlation, formulae |", "|---|---:|---:|---:|"]
        fam, frm = data["designs"]["families"], data["designs"]["formulae"]
        for m in fam:
            lines.append(f"| {m} | {_v(fam[m]['mae'])} | {_v(frm[m]['mae'])} | "
                         f"{_v(frm[m]['rank'])} |")
        lines.append("")
        for d, title in (("families", "whole families held out"),
                         ("formulae", "whole formulae held out")):
            lines += [f"Differences, {title}. A positive difference means that the tested model "
                      "has the smaller error. The interval is 95 %, from resampling whole "
                      "formulae.", "",
                      "| Comparison | Reference model | Tested model | Difference, V | "
                      "Interval, V | Interval excludes zero |", "|---|---|---|---:|---|---|"]
            for c in rep[kind][d]["comparisons"]:
                lines.append(f"| {c['name']} | {c['reference']} | {c['model']} | {_v(c['mean'])} "
                             f"| {_v(c['low'])} to {_v(c['high'])} | "
                             f"{'yes' if c['excludes_zero'] else 'no'} |")
            lines.append("")
        fams = by_family(data, "families", (GATE_REFERENCE, GATE_MODEL))
        lines += ["Error of the gate model and of its reference in every family held out, in V.", "",
                  "| Family held out | Orbital energy and charge state | Fields, Fukui and spin |",
                  "|---|---:|---:|"]
        for f, v in fams.items():
            lines.append(f"| {f} | {_v(v[GATE_REFERENCE])} | {_v(v[GATE_MODEL])} |")
        lines.append("")
        lines += cofield_lines(kind, rep)
        lines += lithium_lines(kind, rep)
    lines += column_lines(rep)
    lines += onset_lines()
    path = os.path.join(RESULTS, "table.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", default="series",
                    choices=["series", "xtb", "models", "cofield", "columns", "lithium",
                             "onsets", "report"])
    ap.add_argument("--kind", default="reduction", choices=["reduction", "oxidation"])
    ap.add_argument("--designs", default="families,formulae")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args(argv)
    if args.stage == "series":
        print(json.dumps(series_stage(), indent=1))
    elif args.stage == "xtb":
        print(json.dumps(xtb_stage(args.workers, args.limit), indent=1))
    elif args.stage == "models":
        models_stage(args.kind, tuple(args.designs.split(",")))
    elif args.stage == "cofield":
        cofield_stage(args.kind)
    elif args.stage == "columns":
        for column in OTHER_FREE_ENERGIES:
            models_stage(args.kind, tuple(args.designs.split(",")), column=column)
    elif args.stage == "lithium":
        lithium_stage(args.kind)
    elif args.stage == "onsets":
        print(json.dumps(onsets_stage(), indent=1))
    elif args.stage == "report":
        print(write_table())


if __name__ == "__main__":
    main()

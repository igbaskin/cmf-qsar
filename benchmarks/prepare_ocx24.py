#!/usr/bin/env python
"""
Data for plan item EC9: curves of electrocatalysts against the current density (Open Catalyst
Experiments 2024, OCx24).

The set
-------
Abed et al. (arXiv:2411.11783, CC BY 4.0) made 441 gas diffusion electrodes from mixtures of
two or three metals and measured the reduction of carbon dioxide (CO2R) in a zero-gap cell at five
current densities: 50, 100, 150, 200 and 300 mA per cm2. For every electrode and every current
density the files give the full-cell voltage and the Faradaic efficiency of each product (the
share of the charge that went to that product). X-ray diffraction (XRD) fits the film to known
crystal phases with weights. The files are in the repository ``facebookresearch/fairchem`` (folder
``packages/fairchem-applications/fairchem-applications-ocx/.../ocx/data``).

What a curve is here
--------------------
The potential of a catalyst is not controlled in this experiment: the current is. So the axis of
the curve is the current density, and the voltage is one of the things measured. The plan item
speaks of turnover frequency against overpotential; no public set with that target and with
structures was found (see ``docs/development_plan.md``, item EC9).

Selection rules (fixed before any score)
-----------------------------------------
1. A sample is kept if it is in the clean file for the reaction CO2R, with all five current
   densities and no missing value of the voltage or of the efficiencies of H2, CO and C2H4.
2. The XRD record of the sample exists, and the best fit (the first solution) has a weighted
   profile R-factor (Rwp) below 40, the limit that the authors use for a matched sample.
3. Every phase of that solution with a weight of at least 0.05 has a crystal structure that can be
   fetched. The weights of the kept phases are scaled to sum to 1. A sample with a missing
   structure is left out and counted.

Stages
------
``--fetch``      download the tables and the structures (retries; a database that does not answer
                 is reported, and the stage can be run again)
``--table``      write ``examples/ocx24_curves/`` (curves, phases, structures)
``--features``   describe the phases (periodic autocorrelation of item M1) into
                 ``benchmarks/cache/ec9``

Usage
-----
    python benchmarks/prepare_ocx24.py --fetch --table --features
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(HERE, "cache", "ec9")
EXAMPLE = os.path.join(ROOT, "examples", "ocx24_curves")
STRUCTURES = os.path.join(CACHE, "structures.json")
FEATURES = os.path.join(CACHE, "features.npz")
META = os.path.join(CACHE, "features.json")

RAW = ("https://raw.githubusercontent.com/facebookresearch/fairchem/main/packages/"
       "fairchem-applications/fairchem-applications-ocx/src/fairchem/applications/ocx/data/"
       "experimental_data/")
FILES = ("ExpDataDump_241113_clean.csv", "XRDDataDump-241113.csv", "XRFDataDump-241113.csv")

CURRENTS = (50.0, 100.0, 150.0, 200.0, 300.0)
PRODUCTS = ("fe_h2", "fe_co", "fe_c2h4")
RWP_MAX = 40.0
WEIGHT_MIN = 0.05
RETRIES = 2

MP = "https://optimade.materialsproject.org/v1/structures"
ALEXANDRIA = "https://alexandria.icams.rub.de/pbe/v1/structures"
OQMD = "https://oqmd.org/optimade/structures"
COD = "https://www.crystallography.net/cod/optimade/v1/structures"
FIELDS = "lattice_vectors,cartesian_site_positions,species_at_sites,chemical_formula_reduced"

# the descriptor of a phase (as in items M1 and M16)
R_MAX, SIGMA, TAPER = 8.0, 0.5, 2.0


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def get(url: str, timeout: int = 25) -> Optional[bytes]:
    for k in range(RETRIES):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "cmfqsar-data-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(5 * (k + 1))
    return None


def md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


# --------------------------------------------------------------------------- #
# Fetch
# --------------------------------------------------------------------------- #

def fetch_tables() -> None:
    os.makedirs(CACHE, exist_ok=True)
    for name in FILES:
        path = os.path.join(CACHE, name)
        if os.path.exists(path):
            continue
        data = get(RAW + name)
        if data is None:
            raise SystemExit(f"could not download {name}")
        with open(path, "wb") as fh:
            fh.write(data)
        log(f"{name}: {len(data)} bytes")


def read_csv(name: str) -> List[Dict[str, str]]:
    with open(os.path.join(CACHE, name), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def parse_list(text: str) -> list:
    try:
        v = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return []
    return v if isinstance(v, list) else []


def phase_of(entry_id: str) -> tuple:
    """The database and the identifier inside it, from an OCx24 identifier such as ``mp-81``."""
    head, _, tail = entry_id.partition("-")
    return head, tail


def optimade(base: str, ident: str) -> Optional[dict]:
    q = urllib.parse.urlencode({"filter": f'id="{ident}"', "response_fields": FIELDS,
                                "page_limit": 1})
    raw = get(f"{base}?{q}")
    if raw is None:
        return None
    try:
        data = json.loads(raw)["data"]
    except (ValueError, KeyError):
        return None
    if not data:
        return {}
    a = data[0]["attributes"]
    return {"cell": a["lattice_vectors"], "positions": a["cartesian_site_positions"],
            "symbols": a["species_at_sites"], "formula": a.get("chemical_formula_reduced", "")}


def fetch_one(entry_id: str) -> Optional[dict]:
    db, ident = phase_of(entry_id)
    if db == "mp":
        return optimade(MP, entry_id)
    if db == "dcgat":
        return optimade(ALEXANDRIA, ident)
    if db == "oqmd":
        return optimade(OQMD, ident)
    if db == "cod":
        return optimade(COD, ident)
    return None


def wanted_phases() -> List[str]:
    """Identifiers of the phases of the first solution of every XRD record that passes rule 2."""
    out = []
    for rec in read_csv("XRDDataDump-241113.csv"):
        sol, rwp = parse_list(rec["allsolutions_cifids"]), parse_list(rec["allsolutions_rwp"])
        wts = parse_list(rec["allsolutions_weights"])
        if not sol or not rwp or rwp[0] >= RWP_MAX:
            continue
        for ident, w in zip(sol[0], wts[0] if wts else [1.0] * len(sol[0])):
            if w >= WEIGHT_MIN:
                out.append(ident)
    return sorted(set(out))


def fetch_structures() -> None:
    have = json.load(open(STRUCTURES, encoding="utf-8")) if os.path.exists(STRUCTURES) else {}
    todo = [i for i in wanted_phases() if i not in have or not have[i]]
    log(f"{len(have) - sum(1 for v in have.values() if not v)} structures kept, "
        f"{len(todo)} to fetch")
    missing = []
    failures: Dict[str, int] = {}
    for k, ident in enumerate(todo):
        db = phase_of(ident)[0]
        if failures.get(db, 0) >= 3:           # a database that does not answer: skip the rest
            have.setdefault(ident, {})
            missing.append(ident)
            continue
        rec = fetch_one(ident)
        if rec is None:
            failures[db] = failures.get(db, 0) + 1
        else:
            failures[db] = 0
        have[ident] = rec or {}
        if not rec:
            missing.append(ident)
        if k % 20 == 19:
            with open(STRUCTURES, "w", encoding="utf-8") as fh:
                json.dump(have, fh)
    with open(STRUCTURES, "w", encoding="utf-8") as fh:
        json.dump(have, fh)
    by = {}
    for i in missing:
        by.setdefault(phase_of(i)[0], []).append(i)
    log("not found: " + (", ".join(f"{db} {len(v)}" for db, v in sorted(by.items())) or "none"))


# --------------------------------------------------------------------------- #
# Table
# --------------------------------------------------------------------------- #

def curves() -> Dict[str, dict]:
    """Rule 1: the samples with a full curve."""
    rows: Dict[str, dict] = {}
    for r in read_csv("ExpDataDump_241113_clean.csv"):
        if r["reaction"] != "CO2R":
            continue
        s = rows.setdefault(r["sample id"], {"composition": r["composition"], "source": r["source"],
                                             "batch": r["batch number"], "rep": r["rep"],
                                             "points": {}})
        try:
            vals = [float(r["voltage"])] + [float(r[p]) for p in PRODUCTS]
        except ValueError:
            continue
        if all(np.isfinite(vals)):
            s["points"][float(r["current density"])] = vals
    return {k: v for k, v in rows.items() if set(v["points"]) == set(CURRENTS)}


def solutions(structs: Dict[str, dict]) -> Dict[str, dict]:
    """Rules 2 and 3: the kept phases of every sample."""
    out = {}
    xrf = {r["sample id"]: r["xrf comp"] for r in read_csv("XRDDataDump-241113.csv")}
    for rec in read_csv("XRDDataDump-241113.csv"):
        sol, rwp = parse_list(rec["allsolutions_cifids"]), parse_list(rec["allsolutions_rwp"])
        wts = parse_list(rec["allsolutions_weights"])
        if not sol or not rwp or rwp[0] >= RWP_MAX or not wts:
            continue
        phases = [(i, w) for i, w in zip(sol[0], wts[0]) if w >= WEIGHT_MIN]
        if not phases:
            continue
        out[rec["sample id"]] = {"phases": phases, "rwp": rwp[0], "xrf": xrf[rec["sample id"]],
                                 "complete": all(structs.get(i) for i, _ in phases)}
    return out


def table() -> None:
    structs = json.load(open(STRUCTURES, encoding="utf-8"))
    cur, sol = curves(), solutions(structs)
    kept = [s for s in sorted(cur) if s in sol and sol[s]["complete"]]
    log(f"{len(cur)} samples with a full curve; {sum(1 for s in cur if s in sol)} with an XRD fit "
        f"below {RWP_MAX:g}; {len(kept)} with every phase fetched")
    os.makedirs(EXAMPLE, exist_ok=True)
    used = sorted({i for s in kept for i, _ in sol[s]["phases"]})
    with open(os.path.join(EXAMPLE, "curves.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "composition", "xrf_composition", "source", "batch", "replicate",
                    "current_density", "voltage", "fe_h2", "fe_co", "fe_c2h4", "rwp"])
        for s in kept:
            for j in CURRENTS:
                v = cur[s]["points"][j]
                w.writerow([s, cur[s]["composition"], sol[s]["xrf"], cur[s]["source"],
                            cur[s]["batch"], cur[s]["rep"], j] + [f"{x:.6g}" for x in v]
                           + [sol[s]["rwp"]])
    with open(os.path.join(EXAMPLE, "phases.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["sample", "phase", "weight"])
        for s in kept:
            tot = sum(wt for _, wt in sol[s]["phases"])
            for i, wt in sol[s]["phases"]:
                w.writerow([s, i, f"{wt / tot:.4f}"])
    from ase import Atoms
    from ase.io import write
    atoms = []
    for i in used:
        d = structs[i]
        a = Atoms(symbols=d["symbols"], positions=d["positions"], cell=d["cell"], pbc=True)
        a.info["uid"] = i
        a.info["formula"] = d.get("formula", "")
        atoms.append(a)
    write(os.path.join(EXAMPLE, "structures.extxyz"), atoms, format="extxyz")
    log(f"{len(kept)} samples, {len(used)} phases written to {EXAMPLE}")


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #

def describe(atoms) -> np.ndarray:
    import warnings
    warnings.filterwarnings("ignore")
    from cmfqsar import periodic
    fs = periodic.inorganic_fieldset(elements=[], physchem=periodic.INORGANIC_FIELDS,
                                     charge_model="electronegativity", alpha=1.0)
    spec = periodic.PeriodicSpec(r_max=R_MAX, step=1.0, sigma=SIGMA, taper=TAPER)
    cf = periodic.crystal_fields(atoms, fs, atoms.info["uid"])
    return periodic.periodic_autocorrelation(cf, spec)


def features(jobs: int = 8) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from ase.io import read
    atoms = read(os.path.join(EXAMPLE, "structures.extxyz"), index=":")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        rows = list(ex.map(describe, atoms, chunksize=4))
    log(f"{len(rows)} phases described in {time.time() - t0:.0f} s")
    np.savez_compressed(FEATURES, ids=np.array([a.info["uid"] for a in atoms]),
                        rows=np.array(rows))
    with open(META, "w", encoding="utf-8") as fh:
        json.dump({"r_max": R_MAX, "sigma": SIGMA, "taper": TAPER, "phases": len(rows)}, fh)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--features", action="store_true")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    if a.fetch:
        fetch_tables()
        fetch_structures()
    if a.table:
        table()
    if a.features:
        features(a.jobs)
    return 0


if __name__ == "__main__":
    sys.exit(main())

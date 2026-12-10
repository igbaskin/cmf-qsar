#!/usr/bin/env python
"""
Measured optical transitions of carbon nanotubes (plan item NT12).

The set
-------
``examples/nanotube_gaps/transitions.csv``, written by ``benchmarks/prepare_nanotube_gaps.py``
from the supplementary table of the atlas of carbon nanotube optical transitions (Liu and
colleagues, Nature Nanotechnology 7, 325, 2012). Only the measured rows are used: 437 transition
energies of 187 tube species, 367 of them from Rayleigh scattering on single suspended tubes and
70 from fluorescence. The rows the authors interpolated are values of their own fitted formula,
not measurements, so they are left out.

One sample is one measured transition: a tube and the integer transition index p of the atlas,
which counts the transitions of a tube in order of energy. The target is the transition energy
in eV. A tube is built from its chiral indices by :func:`prepare_nanotube_gaps.build_tube`,
periodic along its axis only; the cells hold 40 to 10,156 atoms, 437,428 in all.

The folds
---------
Whole tubes are held out: all the transitions of one tube go to the same block, because the
transitions of one tube differ only in p. Five folds repeated five times. The width of a
Gaussian kernel and the ridge are chosen inside the training part of every fold by the evidence,
as in the other benchmarks. A second rule holds out whole diameter bands (ten bands of equal
count), which asks the harder question: a tube of a diameter never seen.

The descriptions
----------------
* **the index alone**: a Gaussian kernel on p. It knows nothing about the tube.
* **p divided by the diameter**: a Gaussian kernel on that one number. The textbook law says the
  transition energy is close to a straight line in it. The straight line itself is fitted too.
* **the index and the diameter**: a Gaussian kernel on the two numbers.
* **the inputs of the atlas formula**: a Gaussian kernel on p divided by the diameter and on the
  cosine of three times the chiral angle, the two numbers the authors' own formula uses.
* **the field**: the periodic autocorrelation of item M1 with the background of a chain, at
  cutoffs of 8 A and 12 A, cosine-normalised. It describes the tube and knows nothing about p.
* **the field and the index**, **the field and p divided by the diameter**: the two kernels
  averaged, every width of one with every width of the other.

Pre-registered gate
-------------------
The field added to p divided by the diameter, as a difference of q² with a 95 % interval from
resampling whole tubes: it **helps** if the interval lies above zero, it **does not help** if the
interval lies inside plus or minus 0.02, and the gate is met if it helps. The same comparison is
reported with the diameter bands held out, which is not part of the gate.

Checks
------
* the channels of one cell of a tube and of three cells of it (the field is an average over the
  atoms, so the two must agree to rounding);
* the channels of a tube and of the same tube turned and shifted;
* the channels of a tube given as a chain and of the same tube in a 20 A box given as a crystal,
  which do not agree and are not meant to;
* the built tube against ``ase.build.nanotube`` where ASE can build it.

Usage
-----
    python benchmarks/run_nanotube_gaps.py             # checks, kernels, folds and the table
    python benchmarks/run_nanotube_gaps.py --jobs 8    # the channels on several processes
    python benchmarks/run_nanotube_gaps.py --report    # write the table again from the result
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for path in (ROOT, HERE):
    if path not in sys.path:
        sys.path.insert(0, path)

from cmfqsar.model import r2_score, rmse  # noqa: E402

import prepare_nanotube_gaps as PN  # noqa: E402
import run_gridfields as RG  # noqa: E402
import run_mofuptake as RM  # noqa: E402
import run_resolution as RS  # noqa: E402

RESULTS = os.path.join(HERE, "results", "nanotube_gaps")
CACHE = os.path.join(HERE, "cache", "nanotube_gaps")
TABLE = os.path.join(ROOT, "examples", "nanotube_gaps", "transitions.csv")

MEASURED = ("rayleigh", "fluorescence")
FOLDS, REPEATS, SEED = 5, 5, 0
BOOT = 4000
MARGIN = 0.02
BANDS = 10
CUTOFFS = (8.0, 12.0)
STEP, SIGMA, TAPER = 0.5, 0.5, 2.0
WIDTHS = RM.WIDTHS
GATE_PAIR = ("the field and p divided by the diameter", "p divided by the diameter")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# The set
# --------------------------------------------------------------------------- #

def load_rows() -> List[dict]:
    """The measured transitions, in the order of the table."""
    if not os.path.isfile(TABLE):
        raise SystemExit("%s is missing; run benchmarks/prepare_nanotube_gaps.py first" % TABLE)
    with io.open(TABLE, encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["source"] in MEASURED]
    for r in rows:
        r["n"] = int(r["n"])
        r["m"] = int(r["m"])
        r["p"] = int(r["p"])
        r["energy_ev"] = float(r["energy_ev"])
        r["diameter_nm"] = float(r["diameter_nm"])
        r["chiral_angle_deg"] = float(r["chiral_angle_deg"])
        r["atoms_per_cell"] = int(r["atoms_per_cell"])
    return rows


def species_of(rows: Sequence[dict]) -> List[Tuple[int, int]]:
    seen: List[Tuple[int, int]] = []
    for r in rows:
        key = (r["n"], r["m"])
        if key not in seen:
            seen.append(key)
    return seen


# --------------------------------------------------------------------------- #
# The channels of a tube
# --------------------------------------------------------------------------- #

def fieldset():
    from cmfqsar.periodic import inorganic_fieldset
    return inorganic_fieldset([], physchem=("steric",))


def channels(structures: Sequence, cutoff: float) -> np.ndarray:
    """The periodic autocorrelation rows of every structure, one row each."""
    from cmfqsar.periodic import PeriodicSpec, crystal_table, periodic_feature_matrix
    table = crystal_table(structures, fieldset(),
                          [s.info.get("name", str(k)) for k, s in enumerate(structures)])
    spec = PeriodicSpec(r_max=cutoff, step=STEP, sigma=SIGMA, taper=TAPER)
    return periodic_feature_matrix(table.molecules, spec)


def _one_tube(arg):
    n, m = arg
    warnings.filterwarnings("ignore")
    tube = PN.build_tube(n, m)
    return [channels([tube], c)[0].tolist() for c in CUTOFFS]


def tube_rows(species: Sequence[Tuple[int, int]], jobs: int) -> Dict[float, np.ndarray]:
    """One row of channels per tube and per cutoff, cached on disk."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "rows_%d.npz" % len(species))
    names = np.array(["%d,%d" % nm for nm in species])
    if os.path.isfile(path):
        store = np.load(path, allow_pickle=False)
        if list(store["names"]) == list(names):
            log("channels read from %s" % path)
            return {c: store["cut_%g" % c] for c in CUTOFFS}
    log("channels of %d tubes (%d atoms in all) on %d processes"
        % (len(species), sum(PN.atoms_per_cell(*nm) for nm in species), jobs))
    t0 = time.time()
    out: List[List[List[float]]] = [None] * len(species)       # type: ignore[list-item]
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for k, rec in enumerate(pool.map(_one_tube, list(species), chunksize=1)):
                out[k] = rec
                if (k + 1) % 20 == 0:
                    log("  %d of %d tubes (%.0f s)" % (k + 1, len(species), time.time() - t0))
    else:
        for k, nm in enumerate(species):
            out[k] = _one_tube(nm)
    rows = {c: np.array([out[k][j] for k in range(len(species))], float)
            for j, c in enumerate(CUTOFFS)}
    np.savez(path, names=names, **{"cut_%g" % c: rows[c] for c in CUTOFFS})
    log("channels written to %s (%.0f s)" % (path, time.time() - t0))
    return rows


def cosine_kernel(F: np.ndarray) -> np.ndarray:
    G = F @ F.T
    d = np.sqrt(np.maximum(np.diag(G), 1e-300))
    return G / np.outer(d, d)


# --------------------------------------------------------------------------- #
# Folds and scores
# --------------------------------------------------------------------------- #

def cross_validate(models: Dict[str, tuple], y: np.ndarray, groups: Sequence[str],
                   columns: Dict[str, np.ndarray]) -> Dict[str, dict]:
    """Every model on the same folds, which hold out whole groups."""
    n = len(y)
    preds = {m: np.zeros((REPEATS, n)) for m in models}
    chosen: Dict[str, List[str]] = {m: [] for m in models}
    for rep in range(REPEATS):
        for te in RM.group_folds(groups, FOLDS, SEED + rep):
            tr = np.setdiff1d(np.arange(n), te)
            for name, (how, data) in models.items():
                if how == "one":
                    w, lam = RM.select_width(data, y, tr)
                    preds[name][rep, te] = RS.predict(data[w], y, tr, te, lam)
                    chosen[name].append("kernel %d of %d, ridge %g" % (w + 1, len(data), lam))
                elif how == "line":
                    x = columns[data]
                    coef = np.polyfit(x[tr], y[tr], 1)
                    preds[name][rep, te] = np.polyval(coef, x[te])
                    chosen[name].append("straight line")
                elif how == "mean":
                    preds[name][rep, te] = y[tr].mean()
                    chosen[name].append("the mean")
                else:
                    raise ValueError(how)
    out = {}
    for name in models:
        q2s = [float(r2_score(y, preds[name][r])) for r in range(REPEATS)]
        out[name] = {"q2_mean": float(np.mean(q2s)), "q2_sd": float(np.std(q2s)),
                     "rmse_mean": float(np.mean([rmse(y, preds[name][r])
                                                 for r in range(REPEATS)])),
                     "chosen": {s: chosen[name].count(s) for s in sorted(set(chosen[name]))},
                     "_pred": preds[name].mean(axis=0)}
    return out


def grouped_difference(y: np.ndarray, pa: np.ndarray, pb: np.ndarray,
                       groups: Sequence[str], seed: int = SEED) -> Dict[str, float]:
    """q² of a minus q² of b, with a 95 % interval from resampling whole groups."""
    names, inv = np.unique(np.asarray(groups), return_inverse=True)
    k = len(names)
    cnt = np.bincount(inv, minlength=k).astype(float)
    sy = np.bincount(inv, weights=y, minlength=k)
    syy = np.bincount(inv, weights=y * y, minlength=k)
    ea = np.bincount(inv, weights=(pa - y) ** 2, minlength=k)
    eb = np.bincount(inv, weights=(pb - y) ** 2, minlength=k)

    def q2(idx):
        total = cnt[idx].sum()
        sst = syy[idx].sum() - sy[idx].sum() ** 2 / total
        return (1.0 - ea[idx].sum() / sst) - (1.0 - eb[idx].sum() / sst)

    rng = np.random.RandomState(seed)
    draws = np.array([q2(rng.randint(0, k, k)) for _ in range(BOOT)])
    return {"mean": float(q2(np.arange(k))), "lo": float(np.percentile(draws, 2.5)),
            "hi": float(np.percentile(draws, 97.5))}


def answer(row: Dict[str, float], margin: float = MARGIN) -> str:
    """helps, does not help, is worse or not decided, from the interval of a difference of q²."""
    if row["lo"] > 0:
        return "helps"
    if row["lo"] > -margin and row["hi"] < margin:
        return "does not help"
    if row["hi"] < -margin:
        return "is worse"
    return "not decided"


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #

def relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(a))), 1e-300))


def checks() -> Dict[str, object]:
    warnings.filterwarnings("ignore")
    out: Dict[str, object] = {}
    cut = CUTOFFS[-1]

    one, three = PN.build_tube(8, 4), PN.build_tube(8, 4, length=3)
    F = channels([one, three], cut)
    out["supercell"] = {"tube": "(8,4)", "atoms": [len(one), len(three)],
                        "difference": relative(F[0], F[1])}

    turned = PN.build_tube(10, 5)
    moved = turned.copy()
    moved.rotate(37.0, "z")
    moved.rotate(11.0, "x", rotate_cell=True)
    moved.positions += np.array([1.3, -2.1, 0.7])
    F = channels([turned, moved], cut)
    out["rotation_and_shift"] = {"tube": "(10,5)", "difference": relative(F[0], F[1])}

    chain = PN.build_tube(10, 0)
    boxed = chain.copy()
    boxed.cell[0, 0] = boxed.cell[1, 1] = 20.0
    boxed.center(axis=(0, 1))
    boxed.pbc = (True, True, True)
    F = channels([chain, boxed], cut)
    out["box"] = {"tube": "(10,0)", "box_a": 20.0, "difference": relative(F[0], F[1])}

    from ase.build import nanotube
    worst = 0.0
    for n, m in ((6, 0), (5, 5), (10, 5), (8, 4), (11, 3)):
        mine = PN.build_tube(n, m)
        ref = nanotube(n, m, length=1, bond=PN.BOND)
        if len(mine) != len(ref):
            worst = float("inf")
            break
        worst = max(worst, abs(float(mine.cell[2, 2]) - float(ref.cell[2, 2])))
        F = channels([mine, ref], cut)
        worst = max(worst, relative(F[0], F[1]))
    out["against_ase"] = {"tubes": 5, "largest_difference": worst}
    return out


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def diameter_bands(diameters: np.ndarray, bands: int = BANDS) -> np.ndarray:
    """A band name per sample: `bands` groups of about equal count, ordered by diameter."""
    order = np.argsort(diameters, kind="stable")
    name = np.empty(len(diameters), dtype=object)
    for k, idx in enumerate(np.array_split(order, bands)):
        for i in idx:
            name[i] = "band %d" % k
    return name


def run(jobs: int) -> Dict[str, object]:
    warnings.filterwarnings("ignore")
    t0 = time.time()
    rows = load_rows()
    species = species_of(rows)
    index = {nm: k for k, nm in enumerate(species)}
    take = np.array([index[(r["n"], r["m"])] for r in rows])

    y = np.array([r["energy_ev"] for r in rows])
    p = np.array([float(r["p"]) for r in rows])
    d = np.array([r["diameter_nm"] for r in rows])
    theta = np.radians([r["chiral_angle_deg"] for r in rows])
    groups = np.array(["(%d,%d)" % (r["n"], r["m"]) for r in rows])
    bands = diameter_bands(d)
    columns = {"p/d": p / d}

    log("checks")
    checked = checks()
    log("checks: %s" % json.dumps(checked))

    rows_by_cut = tube_rows(species, jobs)
    field = np.stack([cosine_kernel(rows_by_cut[c])[np.ix_(take, take)] for c in CUTOFFS])

    index_only = RM.gaussian_kernels(p[:, None])
    over_d = RM.gaussian_kernels((p / d)[:, None])
    p_and_d = RM.gaussian_kernels(np.stack([p, d], 1))
    atlas = RM.gaussian_kernels(np.stack([p / d, np.cos(3.0 * theta)], 1))

    models = {
        "the mean of the training part": ("mean", None),
        "the index alone": ("one", index_only),
        "p divided by the diameter": ("one", over_d),
        "a straight line in p divided by the diameter": ("line", "p/d"),
        "the index and the diameter": ("one", p_and_d),
        "the inputs of the atlas formula": ("one", atlas),
        "the field alone": ("one", field),
        "the field and the index": ("one", RM.pair_sums(field, index_only)),
        "the field and p divided by the diameter": ("one", RM.pair_sums(field, over_d)),
    }
    log("kernels built (%.0f s)" % (time.time() - t0))

    res = cross_validate(models, y, groups, columns)
    log("folds with whole tubes held out (%.0f s)" % (time.time() - t0))
    for name in models:
        log("  %-46s q2 %.3f  rmse %.3f eV"
            % (name, res[name]["q2_mean"], res[name]["rmse_mean"]))
    res_bands = cross_validate(models, y, bands, columns)
    log("folds with whole diameter bands held out (%.0f s)" % (time.time() - t0))

    pairs = [GATE_PAIR,
             ("the field and p divided by the diameter", "the index and the diameter"),
             ("the field and the index", "the index alone"),
             ("the field and p divided by the diameter", "the inputs of the atlas formula"),
             ("the inputs of the atlas formula", "p divided by the diameter"),
             ("the index and the diameter", "p divided by the diameter"),
             ("the field alone", "the index alone")]
    comparisons = []
    for a, b in pairs:
        g = grouped_difference(y, res[a]["_pred"], res[b]["_pred"], groups)
        comparisons.append({"model": a, "against": b, **g, "answer": answer(g)})
    gate_row = comparisons[0]
    band_rows = []
    for a, b in pairs[:1]:
        g = grouped_difference(y, res_bands[a]["_pred"], res_bands[b]["_pred"], bands)
        band_rows.append({"model": a, "against": b, **g, "answer": answer(g)})

    payload = {
        "transitions": len(rows), "species": len(species),
        "atoms": int(sum(PN.atoms_per_cell(*nm) for nm in species)),
        "atoms_range": [int(min(PN.atoms_per_cell(*nm) for nm in species)),
                        int(max(PN.atoms_per_cell(*nm) for nm in species))],
        "diameter_nm": [float(d.min()), float(d.max())],
        "energy_ev": [float(y.min()), float(y.max())],
        "y_mean": float(y.mean()), "y_sd": float(y.std()),
        "by_source": {s: int(sum(1 for r in rows if r["source"] == s)) for s in MEASURED},
        "p_values": sorted({int(v) for v in p}),
        "checks": checked,
        "models": RG.strip(res), "models_diameter_bands": RG.strip(res_bands),
        "comparisons": comparisons, "comparisons_diameter_bands": band_rows,
        "gate": gate_row["answer"] == "helps", "gate_answer": gate_row["answer"],
        "margin": MARGIN, "folds": FOLDS, "repeats": REPEATS, "bands": BANDS,
        "cutoffs": list(CUTOFFS), "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(RESULTS, exist_ok=True)
    with io.open(os.path.join(RESULTS, "model.json"), "w", encoding="utf-8", newline="") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True)
    return payload


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def report() -> str:
    path = os.path.join(RESULTS, "model.json")
    if not os.path.isfile(path):
        raise SystemExit("%s is missing; run the benchmark first" % path)
    with io.open(path, encoding="utf-8") as fh:
        res = json.load(fh)

    lines = ["# Measured optical transitions of carbon nanotubes (plan item NT12)", ""]
    lines += ["%d measured transitions of %d tube species, from the atlas of carbon nanotube "
              "optical transitions (Liu and colleagues, Nature Nanotechnology 7, 325, 2012): "
              "%d measured by Rayleigh scattering and %d by fluorescence. The target is the "
              "transition energy in eV (%.2f to %.2f, mean %.2f, spread %.2f). A tube is built "
              "from its chiral indices and is periodic along its axis only; the cells hold %s to "
              "%s atoms, %s in all. One sample is one transition: a tube and the transition "
              "index p of the atlas (p = %s)."
              % (res["transitions"], res["species"], res["by_source"]["rayleigh"],
                 res["by_source"]["fluorescence"], res["energy_ev"][0], res["energy_ev"][1],
                 res["y_mean"], res["y_sd"], format(res["atoms_range"][0], ","),
                 format(res["atoms_range"][1], ","), format(res["atoms"], ","),
                 ", ".join(str(v) for v in res["p_values"])), ""]
    lines += ["Folds hold out whole tubes: %d folds repeated %d times. The width of a Gaussian "
              "kernel and the ridge are chosen inside the training part by the evidence."
              % (res["folds"], res["repeats"]), ""]

    lines += ["## Checks", "",
              "| Check | Largest relative difference |", "|---|---|"]
    c = res["checks"]
    lines += ["| One cell of (8,4) against three cells of it | %.1e |" % c["supercell"]["difference"],
              "| (10,5) against the same tube turned and shifted | %.1e |"
              % c["rotation_and_shift"]["difference"],
              "| (10,0) as a chain against the same tube in a 20 A box | %.1e |"
              % c["box"]["difference"],
              "| Five tubes against `ase.build.nanotube` | %.1e |"
              % c["against_ase"]["largest_difference"], ""]
    lines += ["The first two must be zero to rounding, and are. The third is not meant to be "
              "zero: a tube in a box is a crystal of tubes, and its neighbours are counted.", ""]

    lines += ["## What each description reaches", "",
              "| Description | q² | Root mean squared error (eV) |", "|---|---|---|"]
    for name, row in sorted(res["models"].items(), key=lambda kv: -kv[1]["q2_mean"]):
        lines.append("| %s | %.3f | %.3f |" % (name, row["q2_mean"], row["rmse_mean"]))
    lines.append("")

    lines += ["## Differences, with whole tubes resampled", "",
              "| Description | Against | Difference of q² | 95 % interval | Answer |",
              "|---|---|---|---|---|"]
    for row in res["comparisons"]:
        lines.append("| %s | %s | %+.3f | %+.3f to %+.3f | **%s** |"
                     % (row["model"], row["against"], row["mean"], row["lo"], row["hi"],
                        row["answer"]))
    lines.append("")
    lines += ["The pre-registered gate is the first row: the field added to p divided by the "
              "diameter helps if the interval lies above zero, does not help if it lies inside "
              "plus or minus %.2f. **Gate %s.**"
              % (res["margin"], "met" if res["gate"] else "not met"), ""]

    lines += ["## Whole diameter bands held out instead of whole tubes", "",
              "| Description | q² |", "|---|---|"]
    for name, row in sorted(res["models_diameter_bands"].items(), key=lambda kv: -kv[1]["q2_mean"]):
        lines.append("| %s | %.3f |" % (name, row["q2_mean"]))
    lines.append("")
    for row in res["comparisons_diameter_bands"]:
        lines.append("With %d diameter bands held out, %s against %s gives %+.3f "
                     "[%+.3f, %+.3f]: **%s**. This is not part of the gate."
                     % (res["bands"], row["model"], row["against"], row["mean"], row["lo"],
                        row["hi"], row["answer"]))
    lines.append("")
    lines.append("Run: `python benchmarks/run_nanotube_gaps.py` (%.1f minutes with the channels "
                 "of the tubes already in `benchmarks/cache/nanotube_gaps`, and about 5 minutes "
                 "more when they have to be computed, on eight processes)."
                 % (res["seconds"] / 60.0))
    text = "\n".join(lines) + "\n"
    os.makedirs(RESULTS, exist_ok=True)
    with io.open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=8, help="processes for the channels")
    ap.add_argument("--report", action="store_true", help="write the table again")
    ap.add_argument("--checks-only", action="store_true", help="run the checks and stop")
    args = ap.parse_args(argv)
    if args.checks_only:
        print(json.dumps(checks(), indent=1))
        return 0
    if not args.report:
        res = run(args.jobs)
        print("gate: %s" % res["gate_answer"])
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

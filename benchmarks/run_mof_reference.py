#!/usr/bin/env python
"""
Methane uptake of metal-organic frameworks: the cheap references and the window widths
(the companion of tutorial 34).

`run_mofuptake.py` (plan item NT10) found that six geometry numbers reach q² 0.937 and that
periodic fields add +0.010 to them. This script asks three questions that the tutorial needs
before it can state that result.

1. **How much does a cheap reference reach?** The mean of the training block, a linear
   regression on the mass density alone, a linear regression on the six geometry numbers, and
   the Gaussian kernel on the mass density alone. If a straight line on the density already
   reaches most of 0.937, the kernel on the geometry is not the reference to beat; the line is.
2. **Is the field gain an artefact of the grid of window widths?** In `run_mofuptake.py` the
   fields alone chose the narrowest window (0.25 A) in all 15 folds, and the geometry with
   fields chose the widest window (1 A) in all 15 folds. Both choices lie on an edge of the
   grid. Here the grid has six windows, 0.125, 0.25, 0.5, 1, 2 and 4 A; the rows at 0.125, 2
   and 4 A are computed by `--rows` with the code of `prepare_mofuptake.describe`.
3. **Does the field add more than the composition does?** The geometry with periodic fields
   against the geometry with element fractions.

The folds, the evidence-based choice of the width and the ridge, and the paired bootstrap are
those of `run_mofuptake.py`: five folds repeated three times, each fold holds out whole families.

One process of `--rows` needs up to 1.7 GB on the largest frameworks (1,200 atoms), so the
default is four processes, about 7 GB in all.

Outputs
-------
* `benchmarks/results/mof_reference/reference.json` and `table.md` -- the models and the
  differences;
* `benchmarks/results/mof_reference/heldout.csv` -- the held-out prediction of every
  framework by every model (mean of the three repeats), which the tutorial plots;
* `examples/mof_uptake/geometry.csv` -- the six geometry numbers of the frameworks of the
  subset, so that the tutorial can fit the cheap references on Google Colab without the
  structure files.

Usage
-----
    python benchmarks/run_mof_reference.py --rows      # field rows at 0.125, 2 and 4 A, ~20 min
    python benchmarks/run_mof_reference.py             # the models, about 25 minutes
    python benchmarks/run_mof_reference.py --report    # rebuild the table from the stored result
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar.model import r2_score, rmse  # noqa: E402

import prepare_mofuptake as PM  # noqa: E402
import run_gridfields as RG  # noqa: E402
import run_mofuptake as MU  # noqa: E402

RESULTS = os.path.join(HERE, "results", "mof_reference")
EXTRA_ROWS = os.path.join(PM.CACHE, "rows_extra.npz")
GEOMETRY_CSV = os.path.join(ROOT, "examples", "mof_uptake", "geometry.csv")
#: the window widths added to the three of `prepare_mofuptake.SIGMAS`
EXTRA_SIGMAS = (0.125, 2.0, 4.0)
ALL_SIGMAS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
#: the models whose held-out predictions go to heldout.csv (a name that .gitignore does not hide)
SAVED = ("mean of the training block", "mass density, linear regression",
         "six geometry numbers, linear regression", "geometry",
         "geometry with periodic fields, three windows",
         "geometry with periodic fields, six windows", "geometry with element fractions")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# The field rows at the added windows
# --------------------------------------------------------------------------- #

_STATE: Dict[str, object] = {}


def _rows_of(name: str):
    """The periodic field rows of one framework at the windows of EXTRA_SIGMAS."""
    warnings.filterwarnings("ignore")
    from cmfqsar import periodic

    if not _STATE:
        _STATE["inorg"] = periodic.inorganic_fieldset(
            elements=[], physchem=periodic.INORGANIC_FIELDS, charge_model="electronegativity",
            alpha=1.0)
    try:
        atoms = PM.read_cif(PM.cif_path(name))
        cf = periodic.crystal_fields(atoms, _STATE["inorg"], name)
        rows = []
        for s in EXTRA_SIGMAS:
            spec = periodic.PeriodicSpec(r_max=PM.R_MAX, step=s, sigma=s, taper=PM.TAPER,
                                         background=True)
            rows.append(periodic.periodic_feature_matrix([cf], spec,
                                                         n_fields=cf.weights.shape[1])[0])
        return name, rows
    except Exception:                                 # noqa: BLE001
        return name, None


def extra_rows(jobs: int = 4) -> None:
    """Compute the rows at EXTRA_SIGMAS for every framework of features.npz, in its order."""
    names = [str(n) for n in np.load(PM.FEATURES)["names"]]
    log(f"{len(names)} frameworks; {jobs} processes")
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for i, r in enumerate(ex.map(_rows_of, names, chunksize=4)):
            out.append(r)
            if (i + 1) % 250 == 0:
                log(f"  {i + 1} done ({time.time() - t0:.0f} s)")
    sizes = [len(next(r[1][k] for r in out if r[1] is not None))
             for k in range(len(EXTRA_SIGMAS))]
    F = [np.array([r[1][k] if r[1] is not None else np.full(sizes[k], np.nan) for r in out])
         for k in range(len(EXTRA_SIGMAS))]
    np.savez(EXTRA_ROWS, names=np.array(names),
             **{f"rows_{s:g}": f for s, f in zip(EXTRA_SIGMAS, F)})
    log(f"rows written, {sum(r[1] is None for r in out)} failed ({time.time() - t0:.0f} s)")


# --------------------------------------------------------------------------- #
# Linear regression with the folds of run_mofuptake
# --------------------------------------------------------------------------- #

def linear_cv(X: Optional[np.ndarray], y: np.ndarray, groups) -> dict:
    """Ordinary least squares with an intercept, on the family folds; X None is the mean."""
    n = len(y)
    preds = np.zeros((MU.REPEATS, n))
    for rep in range(MU.REPEATS):
        for te in MU.group_folds(groups, MU.FOLDS, MU.SEED + rep):
            tr = np.setdiff1d(np.arange(n), te)
            if X is None:
                preds[rep, te] = y[tr].mean()
                continue
            A = np.column_stack([np.ones(len(tr)), X[tr]])
            coef = np.linalg.lstsq(A, y[tr], rcond=None)[0]
            preds[rep, te] = np.column_stack([np.ones(len(te)), X[te]]) @ coef
    r2s = [float(r2_score(y, preds[r])) for r in range(MU.REPEATS)]
    return {"q2_mean": float(np.mean(r2s)), "q2_sd": float(np.std(r2s)),
            "rmse_mean": float(np.mean([rmse(y, preds[r]) for r in range(MU.REPEATS)])),
            "chosen": {"no setting": MU.FOLDS * MU.REPEATS}, "_pred": preds.mean(axis=0)}


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #

def load_all():
    """run_mofuptake.load with the rows of the added windows, in the same order."""
    names, meta, rows, y, groups, dropped = MU.load()
    z = np.load(EXTRA_ROWS)
    order = {str(n): i for i, n in enumerate(z["names"])}
    idx = np.array([order[n] for n in names])
    for s in EXTRA_SIGMAS:
        rows[s] = z[f"rows_{s:g}"][idx]
    ok = np.all([np.all(np.isfinite(rows[s]), axis=1) for s in EXTRA_SIGMAS], axis=0)
    if not ok.all():
        raise RuntimeError(f"{int((~ok).sum())} frameworks have no rows at an added window")
    rows = {s: rows[s] for s in ALL_SIGMAS}
    return names, meta, rows, y, groups, dropped


def geometry_matrix(meta) -> np.ndarray:
    geo = np.array([[m["geometry"][c] for c in MU.GEOMETRY_COLUMNS] for m in meta], float)
    geo[:, MU.GEOMETRY_COLUMNS.index("n_pores")] = np.log1p(
        geo[:, MU.GEOMETRY_COLUMNS.index("n_pores")])
    return geo


def write_geometry(names, meta, y, groups) -> None:
    """The six geometry numbers of the subset, for the tutorial."""
    with open(GEOMETRY_CSV, "w", encoding="utf-8", newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["name", "group", "uptake", *MU.GEOMETRY_COLUMNS])
        for n, m, v, g in zip(names, meta, y, groups):
            w.writerow([n, g, f"{v:.6g}",
                        *[f"{m['geometry'][c]:.6g}" for c in MU.GEOMETRY_COLUMNS]])


def run() -> Dict[str, object]:
    from cmfqsar import periodic

    t0 = time.time()
    names, meta, rows, y, groups, dropped = load_all()
    log(f"{len(names)} frameworks, {len(set(groups))} families")
    write_geometry(names, meta, y, groups)
    geo = geometry_matrix(meta)
    density = geo[:, [MU.GEOMETRY_COLUMNS.index("mass_density")]]
    el_X, _ = MU.shares([m["elements"] for m in meta])
    inorg = periodic.inorganic_fieldset(elements=[], physchem=periodic.INORGANIC_FIELDS,
                                        charge_model="electronegativity", alpha=1.0)
    n_fields = len(inorg.specs)
    Kg = MU.gaussian_kernels(geo)
    Kf = MU.periodic_kernels(rows, n_fields)          # one kernel per window of ALL_SIGMAS
    three = [ALL_SIGMAS.index(s) for s in PM.SIGMAS]
    Ke = MU.gaussian_kernels(el_X)
    K = {"mass density alone": MU.gaussian_kernels(density),
         "geometry": Kg,
         "periodic fields, three windows": Kf[three],
         "periodic fields, six windows": Kf,
         "geometry with periodic fields, three windows": MU.pair_sums(Kg, Kf[three]),
         "geometry with periodic fields, six windows": MU.pair_sums(Kg, Kf),
         "geometry with element fractions": MU.pair_sums(Kg, Ke)}
    wl = [f"width {w:g}" for w in MU.WIDTHS]
    s3 = [f"window {s:g} A" for s in PM.SIGMAS]
    s6 = [f"window {s:g} A" for s in ALL_SIGMAS]
    labels = {"mass density alone": wl, "geometry": wl,
              "periodic fields, three windows": s3, "periodic fields, six windows": s6,
              "geometry with periodic fields, three windows":
              [f"{a}, {b}" for a in wl for b in s3],
              "geometry with periodic fields, six windows": [f"{a}, {b}" for a in wl for b in s6],
              "geometry with element fractions": [f"{a}, {b}" for a in wl for b in wl]}
    log(f"kernels built ({time.time() - t0:.0f} s)")
    res = {"mean of the training block": linear_cv(None, y, groups),
           "mass density, linear regression": linear_cv(density, y, groups),
           "six geometry numbers, linear regression": linear_cv(geo, y, groups)}
    res.update(MU.cross_validate({k: ("one", v) for k, v in K.items()}, y, labels, groups))
    log(f"cross-validation ({time.time() - t0:.0f} s)")
    pairs = [("geometry", "six geometry numbers, linear regression"),
             ("six geometry numbers, linear regression", "mass density, linear regression"),
             ("geometry with periodic fields, six windows", "geometry"),
             ("geometry with periodic fields, six windows",
              "geometry with periodic fields, three windows"),
             ("periodic fields, six windows", "periodic fields, three windows"),
             ("geometry with periodic fields, six windows", "geometry with element fractions")]
    cmp_rows = RG.compare(res, y, pairs)
    payload = {"frameworks": len(names), "families": len(set(groups)),
               "left_out_missing": dropped, "windows": list(ALL_SIGMAS),
               "models": RG.strip(res), "comparisons": cmp_rows,
               "folds": MU.FOLDS, "repeats": MU.REPEATS,
               "seconds": round(time.time() - t0, 1)}
    RG.jdump(payload, os.path.join(RESULTS, "reference.json"))
    with open(os.path.join(RESULTS, "heldout.csv"), "w", encoding="utf-8",
              newline="\n") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["name", *SAVED])
        for i, n in enumerate(names):
            w.writerow([n, *[f"{res[m]['_pred'][i]:.5g}" for m in SAVED]])
    for m, r in res.items():
        log(f"  {m:48s} q2 {r['q2_mean']:+.3f}  RMSE {r['rmse_mean']:.3f}  {r['chosen']}")
    for r in cmp_rows:
        log(f"  {r['model']} - {r['against']}: {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]")
    return payload


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def report(path: Optional[str] = None) -> str:
    p = os.path.join(RESULTS, "reference.json")
    lines = ["# Methane uptake of metal-organic frameworks: cheap references and window widths "
             "(tutorial 34)", ""]
    if os.path.isfile(p):
        d = RG.jload(p)
        lines += [f"{d['frameworks']} frameworks of the subset of `run_mofuptake.py` "
                  f"({d['families']} families). Five folds repeated three times; every fold "
                  "holds out whole families. A kernel model chooses its width and its ridge by "
                  "the evidence on the training block. The field windows are "
                  + ", ".join(f"{s:g}" for s in d["windows"]) + " A.", "",
                  "| Model | q², mean of 3 repeats | Root mean squared error | "
                  "Settings chosen (folds) |", "|---|---:|---:|---|"]
        for name, r in sorted(d["models"].items(), key=lambda kv: kv[1]["q2_mean"]):
            ch = ", ".join(f"{k} ({v})" for k, v in r["chosen"].items())
            lines.append(f"| {name} | {r['q2_mean']:+.3f} | {r['rmse_mean']:.3f} | {ch} |")
        lines += ["", "## Differences", "",
                  "| Model | Against | Difference in q² (95 % interval) |", "|---|---|---|"]
        for r in d["comparisons"]:
            lines.append(f"| {r['model']} | {r['against']} | {r['mean']:+.3f} "
                         f"[{r['lo']:+.3f}, {r['hi']:+.3f}] |")
        lines.append("")
    text = "\n".join(lines)
    path = path or os.path.join(RESULTS, "table.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", action="store_true",
                    help="compute the field rows at the added windows (about 20 minutes)")
    ap.add_argument("--jobs", type=int, default=4,
                    help="processes for --rows; each can need 1.7 GB")
    ap.add_argument("--report", action="store_true", help="only rebuild the table")
    args = ap.parse_args(argv)
    if args.rows:
        extra_rows(args.jobs)
        return 0
    if not args.report:
        run()
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

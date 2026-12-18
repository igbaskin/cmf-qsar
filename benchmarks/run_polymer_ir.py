#!/usr/bin/env python
"""
A measured spectrum and a measured property for the same materials (plan item SP1, half b).

The data
--------
The Bath polymer set (Al, Jafari, Martinez-Hernandez, Leese and Castro-Dominguez, Zenodo
16024594, CC BY 4.0): 860 measured FTIR spectra of 131 polymers, the glass transition
temperature (Tg, in K) of every polymer, and the SMILES of its monomer.  The Tg values look like
table values for the polymer and not like values measured on the scanned specimens (the
record does not say).  The file is not part of the repository: put the zip, as downloaded, into
`benchmarks/cache/bath_polymer_ir/download/` and run `prepare_polymer_ir.py`.

What is tested
--------------
Plan item SP1 (b) asks for a fit on measured curves only.  Its gate: the item is a result when
the structural kernel with the spectral block beats the structural kernel alone by more than
the interval, or, where no atomic structure is available, when the spectrum alone reaches the
composition descriptor on the same folds.  A monomer SMILES is a structure, and the
composition descriptor is the count of every element in the monomer.  Both parts are read.

The unit is the polymer.  Its spectrum is the mean of its spectra (each interpolated to one
grid first).  Whole polymers are held out: 5 folds, 20 repeats.  The target is Tg.

READING RULE AND EXPECTATIONS (written before the first run)
------------------------------------------------------------
Data.  Spectra are cut to 4000-650 cm-1, interpolated to steps of 4 cm-1 and each divided by its
largest value.  A polymer is kept when it has a Tg, a monomer SMILES that RDKit reads, and at
least one spectrum.  The first Tg column of the table is used.

Descriptions (every one a kernel, chosen inside the training part by 4-fold cross-validation):
  * spectrum: the spectrum broadened by a Gaussian of 8, 16, 32 or 64 cm-1, as it is or as its
    slope (the slope does not see a constant baseline), in the cosine form;
  * fingerprint: the Tanimoto kernel of the Morgan fingerprint of the monomer (radius 2,
    2048 bits);
  * composition: a Gaussian kernel of the standardised element counts of the monomer, with
    three widths;
  * spectrum and fingerprint together: ``w * spectrum + (1 - w) * fingerprint`` with w in
    0.25, 0.5 and 0.75 (the spectrum kernel is the one chosen inside from the grid above).
Model: kernel ridge regression, the ridge chosen inside.  Reference without a description:
the mean of the training Tg.

The error is the mean absolute error (MAE) of a polymer, averaged over the 20 repeats.  A
difference is the mean over the polymers of the difference in MAE, with a 95 % bootstrap
interval over the polymers.
  * "reaches": the spectrum alone minus the composition descriptor has an interval whose upper
    end is not below 0 and a mean not above +3 K; "beats": the upper end is below 0.
  * "adds": the spectrum with the fingerprint minus the fingerprint alone has an upper end
    below 0.
The gate is met when the spectrum alone "reaches" or "beats" the composition descriptor, or
when the spectrum with the fingerprint "adds".

Expectations (written down now; the run decides):
  1. The spectrum alone is below the mean of the training part by at least 15 %.
  2. The spectrum alone and the fingerprint are equal within the interval.
  3. The composition descriptor is worse than the fingerprint.
  4. The spectrum with the fingerprint does not add (the interval holds 0): 130 polymers
     cannot show a small gain.
  5. With the spectra as units and random folds (the same polymer on both sides of a split),
     the error of the spectrum is at least 30 % below that with whole polymers held out: the
     leak of the identity.

Usage
-----
    python benchmarks/prepare_polymer_ir.py       # once: extracts the files from the zip
    python benchmarks/run_polymer_ir.py           # the benchmark, then the table
    python benchmarks/run_polymer_ir.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import spectrum as SP            # noqa: E402
import prepare_polymer_ir as PREP             # noqa: E402
import run_fluorescence as RF                 # noqa: E402

RESULTS = os.path.join(HERE, "results", "polymer_ir")
GRID = (650.0, 4000.0, 4.0)                   # cm-1: from, to, step
WIDTHS = (8.0, 16.0, 32.0, 64.0)
FORMS = ("plain", "slope")
GAMMAS = (0.5, 1.0, 2.0)                      # of the composition kernel, times 1 / (2 d)
MIX = (0.25, 0.5, 0.75)
FOLDS = 5
INNER = 4
REPEATS = 20
SEED = 20261218


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Descriptions
# --------------------------------------------------------------------------- #
def _cosine(F: np.ndarray) -> np.ndarray:
    return SP.spectrum_kernel(F)


def spectrum_pool(rows: np.ndarray) -> Dict[str, np.ndarray]:
    """The spectrum kernels for every width and form (cosine form)."""
    step = GRID[2]
    out = {}
    for w in WIDTHS:
        F = SP.smoothed(rows, step, w)
        out[f"spectrum {w:g} plain"] = _cosine(F)
        out[f"spectrum {w:g} slope"] = _cosine(np.gradient(F, step, axis=1))
    return out


def fingerprint_kernel(smiles: List[str]) -> np.ndarray:
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in smiles]
    return np.array([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])


def element_counts(smiles: List[str]) -> np.ndarray:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mols = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in smiles]
    elements = sorted({a.GetSymbol() for m in mols for a in m.GetAtoms()})
    C = np.array([[sum(a.GetSymbol() == e for a in m.GetAtoms()) for e in elements]
                  for m in mols], float)
    return C


def composition_pool(C: np.ndarray) -> Dict[str, np.ndarray]:
    sd = C.std(axis=0)
    Z = (C - C.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(axis=2)
    return {f"composition {g:g}": np.exp(-d2 * g / (2.0 * Z.shape[1])) for g in GAMMAS}


# --------------------------------------------------------------------------- #
# The test
# --------------------------------------------------------------------------- #
def folds_random(n: int, k: int, rng) -> List[np.ndarray]:
    return [np.sort(f) for f in np.array_split(rng.permutation(n), k)]


def predictions(pools: Dict[str, Dict[str, np.ndarray]], y: np.ndarray, repeats: int,
                groups: np.ndarray = None, n_units: int = None) -> Dict[str, np.ndarray]:
    """The prediction of every method for every unit and repeat: {method: (repeats, n)}.

    `groups` (one polymer for every spectrum) keeps the spectra of a polymer on one side of a
    split; without it every unit is its own group."""
    n = len(y)
    rng = np.random.default_rng(SEED)
    out = {m: np.full((repeats, n), np.nan) for m in list(pools) + ["mean"]}
    for rep in range(repeats):
        if groups is None:
            folds = folds_random(n, FOLDS, rng)
        else:
            folds = RF.folds_by_group(groups, FOLDS, rng)
        for te in folds:
            tr = np.setdiff1d(np.arange(n), te)
            out["mean"][rep, te] = y[tr].mean()
            if groups is None:
                inner = folds_random(len(tr), INNER, rng)
            else:
                inner = RF.folds_by_group(groups[tr], INNER, rng)
            for method, pool in pools.items():
                name, k = RF.chosen_regression(pool, y, tr, inner, "ridge")
                P = RF.regression_path(pool[name], y, tr, te, "ridge")
                out[method][rep, te] = P[k]
    return out


def interval(a: np.ndarray, b: np.ndarray, seed: int = SEED) -> dict:
    """Mean of a - b over the polymers, with a 95 % bootstrap interval."""
    d = a - b
    rng = np.random.default_rng(seed)
    draws = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(axis=1)
    return {"mean": float(d.mean()), "low": float(np.percentile(draws, 2.5)),
            "high": float(np.percentile(draws, 97.5))}


def run(results: str = RESULTS, repeats: int = REPEATS) -> dict:
    t0 = time.time()
    d = PREP.load()
    y = d["tg"]
    n = len(y)
    log(f"  {n} polymers, {d['spectra_per_polymer'].sum()} spectra, "
        f"{time.time() - t0:.0f} s")
    spec = spectrum_pool(d["mean_spectra"])
    fp = fingerprint_kernel(d["smiles"])
    comp = composition_pool(element_counts(d["smiles"]))
    mixed = {f"{name} + fingerprint {w:g}": w * K + (1.0 - w) * fp
             for name, K in spec.items() for w in MIX}
    pools = {"spectrum": spec, "fingerprint": {"fingerprint": fp}, "composition": comp,
             "spectrum and fingerprint": mixed}
    pred = predictions(pools, y, repeats)
    mae_by_polymer = {m: np.abs(p - y[None, :]).mean(axis=0) for m, p in pred.items()}
    out = {"polymers": n, "spectra": int(d["spectra_per_polymer"].sum()),
           "tg_sd": float(y.std()), "repeats": repeats,
           "mae": {m: float(v.mean()) for m, v in mae_by_polymer.items()},
           "rmse": {m: float(np.sqrt(np.mean((p - y[None, :]) ** 2))) for m, p in pred.items()}}
    pairs = {"spectrum_minus_mean": ("spectrum", "mean"),
             "spectrum_minus_fingerprint": ("spectrum", "fingerprint"),
             "spectrum_minus_composition": ("spectrum", "composition"),
             "composition_minus_fingerprint": ("composition", "fingerprint"),
             "spectrum_with_fingerprint_minus_fingerprint": ("spectrum and fingerprint",
                                                            "fingerprint"),
             "fingerprint_minus_mean": ("fingerprint", "mean")}
    out["differences"] = {k: interval(mae_by_polymer[a], mae_by_polymer[b])
                          for k, (a, b) in pairs.items()}
    log(f"  whole polymers held out done, {time.time() - t0:.0f} s")

    # the leak: spectra as units, the same polymer on both sides of a split, and the same
    # spectra with whole polymers held out
    rows = d["all_spectra"]
    ys = d["tg"][d["polymer_of_spectrum"]]
    spool = {"spectrum": spectrum_pool(rows)}
    leak = predictions(spool, ys, max(repeats // 2, 1))
    held = predictions(spool, ys, max(repeats // 2, 1), groups=d["polymer_of_spectrum"])
    out["leak"] = {"random_folds_mae": float(np.abs(leak["spectrum"] - ys).mean()),
                   "whole_polymers_mae": float(np.abs(held["spectrum"] - ys).mean()),
                   "spectra": int(len(ys))}
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "polymer_ir.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def verdicts(o: dict) -> dict:
    dif = o["differences"]
    sc = dif["spectrum_minus_composition"]
    reach = "beats" if sc["high"] < 0 else "reaches" if (sc["high"] >= 0 and sc["mean"] <= 3.0) \
        else "does not reach"
    add = dif["spectrum_with_fingerprint_minus_fingerprint"]["high"] < 0
    return {"spectrum_vs_composition": reach, "adds": bool(add),
            "gate_met": reach in ("beats", "reaches") or bool(add)}


def _iv(v: dict) -> str:
    return f"{v['mean']:+.1f} K [{v['low']:+.1f}, {v['high']:+.1f}]"


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "polymer_ir.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    v = verdicts(o)
    L = ["# Polymers: infrared spectrum and glass transition temperature (SP1, half b)", "",
         f"{o['polymers']} polymers with {o['spectra']} measured spectra; the standard deviation "
         f"of Tg is {o['tg_sd']:.1f} K. Whole polymers are held out ({FOLDS} folds, "
         f"{o['repeats']} repeats). Errors in K.", "",
         "## Error of every description", "",
         "| Description | Mean absolute error (K) | Root mean square error (K) |",
         "|---|---|---|"]
    for m in ("mean", "spectrum", "fingerprint", "composition", "spectrum and fingerprint"):
        L.append(f"| {m if m != 'mean' else 'mean of the training part'} | "
                 f"{o['mae'][m]:.1f} | {o['rmse'][m]:.1f} |")
    L += ["", "## Differences in the mean absolute error (first minus second, 95 % interval over the polymers)",
          "", "| Comparison | Difference |", "|---|---|"]
    names = {"spectrum_minus_mean": "spectrum minus mean of the training part",
             "fingerprint_minus_mean": "fingerprint minus mean of the training part",
             "spectrum_minus_fingerprint": "spectrum minus fingerprint",
             "spectrum_minus_composition": "spectrum minus composition (element counts)",
             "composition_minus_fingerprint": "composition minus fingerprint",
             "spectrum_with_fingerprint_minus_fingerprint":
                 "spectrum with fingerprint minus fingerprint"}
    for k, label in names.items():
        L.append(f"| {label} | {_iv(o['differences'][k])} |")
    lk = o["leak"]
    L += ["", "## The same polymer on both sides of a split", "",
          f"With the {lk['spectra']} spectra as units, the mean absolute error of the spectrum is "
          f"{lk['random_folds_mae']:.1f} K with random folds and {lk['whole_polymers_mae']:.1f} K "
          "with whole polymers held out.", "",
          "## The gate", "",
          f"The spectrum alone against the composition descriptor: {v['spectrum_vs_composition']}. "
          f"The spectrum with the fingerprint {'adds' if v['adds'] else 'does not add'} to the "
          f"fingerprint. The gate is {'met' if v['gate_met'] else 'not met'}.", "",
          f"Run time {o['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    a = ap.parse_args(argv)
    if not a.report:
        run(repeats=a.repeats)
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

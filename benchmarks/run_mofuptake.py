#!/usr/bin/env python
"""
Methane uptake of metal-organic frameworks: the M7 framework tools on a gas-uptake set
(plan item NT10).

`cmfqsar/frameworks.py` reads a framework from CIF with its periodic images, finds its pores,
cuts a finite pocket around one and scores a guest in it (item M7); `cmfqsar/periodic.py` gives
the periodic field autocorrelation (item M4). Item M7 showed the tools on a zeolite and a
cyclodextrin. This item measures them on a property of a large set of frameworks: the
simulated methane uptake of 5,896 frameworks (`examples/mof_uptake`, made by
`prepare_mofuptake.py`). The uptake is the label of a published set whose record gives no unit
and no pressure or temperature, so it is used as a number of unknown unit. It is a simulation,
not a measurement.

The subset
----------
A kernel model keeps one number per pair of frameworks, and the evidence-based choice of the
width and the ridge repeats the factorisation of the kernel for every setting and fold, so the
benchmark takes a random subset of 2,500 frameworks (seed 0) of at most 1,200 atoms per cell. The
choice of the subset is fixed in `prepare_mofuptake.py`.

The folds
---------
Frameworks come in families: many entries share a reference code stem (the same paper, the same
topology with another metal), and some are the same compound twice. A random split would put a
near-copy of every test framework into the training set. The folds therefore hold out whole
families (`prepare_mofuptake.family`: the first four letters of a reference code, or the code of
the paper). Five folds, repeated three times with new random assignments of the families. A
check with random folds for three models is reported beside it, to show what the families
change.

The descriptions
----------------
* **geometry** -- six numbers that need no field: mass density, atoms per volume, the share of
  the cell that is free space, the share a methane-sized probe can reach, the diameter of the
  largest pore, and the number of pores. This is what a gas-uptake study starts with, and the
  reference every other description must add to.
* **element fractions** and **framework atom types** -- the share of each element, and of each
  type of :func:`cmfqsar.frameworks.atom_types` (element and number of bonded neighbours),
  among the atoms of the cell; those present in at least 25 frameworks.
* **periodic fields** -- the periodic autocorrelation of the inorganic field set (electrostatic
  from electronegativity differences, steric, electronegativity), per unit volume, at three
  window widths (0.25, 0.5 and 1 A).
* **methane in the pores** -- the M7 complementarity score of one methane molecule in the
  largest pore and in the tightest pore that still holds it: score, burial, electrostatic term
  and hydrophobic term of each.

A description of numbers is a Gaussian kernel on its standardised columns, at four widths. Each
model chooses the width and the ridge by the evidence on its training block; a combination
averages the kernels of its parts, every pair of widths one candidate.

The gate, fixed before the first run
------------------------------------
The question is whether a description built from the structure's atoms adds anything to the
geometry that a gas-uptake study starts with. Two differences of cross-validated q² against the
geometry alone, each with a 95 % interval from a paired bootstrap over the frameworks:

1. **periodic fields added to the geometry** (geometry with periodic fields, minus geometry);
2. **methane in the pores added to the geometry** (geometry with methane in the pores, minus
   geometry).

Each is answered in one of three ways: **helps** where the interval lies wholly above zero;
**does not help** where it lies wholly inside plus or minus 0.02 (two hundredths of a unit of
q²); **not decided** otherwise. The item is met where at least one of the two helps. If neither
does, the result is reported as it is and the periodic fields and the methane score stay research
tools for this kind of label. Reported but not part of the gate: every description alone, the
fields against the element fractions, the fields against the geometry, and everything together.

Usage
-----
    python benchmarks/run_mofuptake.py            # the kernels, the folds and the table
    python benchmarks/run_mofuptake.py --report   # rebuild the table from the stored result
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import periodic  # noqa: E402
from cmfqsar.invariant import autocorrelation_kernel, channel_scale  # noqa: E402
from cmfqsar.model import r2_score, rmse  # noqa: E402

import prepare_mofuptake as PM  # noqa: E402
import run_gridfields as RG  # noqa: E402
import run_resolution as RS  # noqa: E402

RESULTS = os.path.join(HERE, "results", "mofuptake")
FOLDS, REPEATS, SEED = 5, 3, 0
#: the widths of the Gaussian kernels on standardised columns (distance per column, in units of
#: one standard deviation)
WIDTHS = (0.5, 1.0, 2.0, 4.0)
#: an element or a framework atom type counts when it is present in this many frameworks
MIN_PRESENT = 25
#: the margin inside which a difference counts as "does not help"
MARGIN = 0.02
GEOMETRY_COLUMNS = ("mass_density", "atoms_per_volume", "free_share", "reachable_share",
                    "largest_pore", "n_pores")
POCKET_SITES = ("largest", "tightest")


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# --------------------------------------------------------------------------- #
# Folds
# --------------------------------------------------------------------------- #

def group_folds(groups: Sequence[str], k: int, seed: int) -> List[np.ndarray]:
    """`k` test blocks that keep every group whole, with about equal numbers of samples.

    The groups are put in a random order and each goes to the block that has the fewest
    samples so far, so a large group does not unbalance the blocks by more than its own size.
    """
    groups = np.asarray(groups)
    names = np.unique(groups)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(names))
    members = {g: np.flatnonzero(groups == g) for g in names}
    blocks: List[List[int]] = [[] for _ in range(k)]
    for g in names[order]:
        j = min(range(k), key=lambda i: len(blocks[i]))
        blocks[j].extend(members[g].tolist())
    return [np.sort(np.array(b, dtype=int)) for b in blocks]


def evidence_surface(K: np.ndarray, y: np.ndarray, lams: Sequence[float]) -> np.ndarray:
    """The log evidence of `K` at every ridge of `lams`, from one eigendecomposition.

    The same number as :func:`cmfqsar.evidence.log_evidence` (constant mean fitted, amplitude
    profiled out) -- the test file compares the two -- but one factorisation serves every ridge,
    so a search over ten ridges costs about as much as one Cholesky factor does. An eigenvalue
    below zero from rounding is set to zero.
    """
    import math

    from scipy.linalg import eigh

    n = len(y)
    s, U = eigh(0.5 * (K + K.T), driver="evd")
    s = np.maximum(s, 0.0)
    a = U.T @ np.ones(n)
    b = U.T @ np.asarray(y, float)
    out = np.empty(len(lams))
    for i, lam in enumerate(lams):
        d = s + float(lam)
        denom = float(np.sum(a * a / d))
        mean = float(np.sum(a * b / d)) / denom
        c = b - mean * a
        quad = float(np.sum(c * c / d))
        dof = n - 1
        if denom <= 0 or not np.isfinite(quad) or quad <= 0:
            out[i] = -np.inf
            continue
        out[i] = (-0.5 * dof * (math.log(quad / dof) + 1.0) - 0.5 * float(np.sum(np.log(d)))
                  - 0.5 * math.log(denom) - 0.5 * dof * math.log(2.0 * math.pi))
    return out


def select_width(stack: np.ndarray, y: np.ndarray, tr: np.ndarray):
    """The kernel of the stack and the ridge with the highest evidence on the training block.

    The choice of :func:`run_gridfields.select_width`, from :func:`evidence_surface`.
    """
    best = None
    for w in range(stack.shape[0]):
        e = evidence_surface(stack[w][np.ix_(tr, tr)], y[tr], RG.LAMS)
        j = int(np.argmax(e))
        if np.isfinite(e[j]) and (best is None or e[j] > best[0]):
            best = (float(e[j]), w, float(RG.LAMS[j]))
    return best[1], best[2]


def select_ridge(K: np.ndarray, y: np.ndarray, tr: np.ndarray) -> float:
    return select_width(K[None], y, tr)[1]


def cross_validate(models: Dict[str, tuple], y: np.ndarray, labels: Dict[str, Sequence[str]],
                   groups: Optional[Sequence[str]] = None) -> Dict[str, dict]:
    """As :func:`run_gridfields.cross_validate`, with folds that hold out whole groups.

    Without `groups` the folds are random, as in the other benchmarks.
    """
    import run_wavelet as RW

    n = len(y)
    preds = {m: np.zeros((REPEATS, n)) for m in models}
    chosen: Dict[str, List[str]] = {m: [] for m in models}
    for rep in range(REPEATS):
        blocks = (group_folds(groups, FOLDS, SEED + rep) if groups is not None
                  else RW.folds(n, FOLDS, SEED + rep))
        for te in blocks:
            tr = np.setdiff1d(np.arange(n), te)
            for m, (how, data) in models.items():
                if how == "one":
                    w, lam = select_width(data, y, tr)
                    K = data[w]
                    chosen[m].append(f"{labels[m][w]}, ridge {lam:g}")
                else:
                    K = data
                    lam = select_ridge(K, y, tr)
                    chosen[m].append(f"ridge {lam:g}")
                preds[m][rep, te] = RS.predict(K, y, tr, te, lam)
    out = {}
    for m in models:
        r2s = [float(r2_score(y, preds[m][r])) for r in range(REPEATS)]
        settings = {s: chosen[m].count(s) for s in sorted(set(chosen[m]))}
        out[m] = {"q2_mean": float(np.mean(r2s)), "q2_sd": float(np.std(r2s)),
                  "rmse_mean": float(np.mean([rmse(y, preds[m][r]) for r in range(REPEATS)])),
                  "chosen": settings, "_pred": preds[m].mean(axis=0)}
    return out


# --------------------------------------------------------------------------- #
# Descriptions
# --------------------------------------------------------------------------- #

def standardise(X: np.ndarray) -> np.ndarray:
    """Columns with mean zero and unit spread; a missing value becomes the mean (zero)."""
    X = np.asarray(X, float)
    mean = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    Z = (X - mean) / np.maximum(sd, 1e-12)
    return np.where(np.isfinite(Z), Z, 0.0)


def gaussian_kernels(X: np.ndarray, widths: Sequence[float] = WIDTHS) -> np.ndarray:
    """One Gaussian kernel per width on the standardised columns of X."""
    Z = standardise(X)
    d2 = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2) / Z.shape[1]
    return np.stack([np.exp(-d2 / (2.0 * w * w)) for w in widths])


def shares(counts: Sequence[Dict[str, float]], minimum: int = MIN_PRESENT):
    """The share of each key among the atoms of the cell, for keys present in `minimum` samples.

    Returns the matrix and the keys. A key that is rare is left out, so that a column is not
    mostly zero; its atoms still count in the total.
    """
    seen: Dict[str, int] = {}
    for c in counts:
        for k in c:
            seen[k] = seen.get(k, 0) + 1
    keys = sorted(k for k, v in seen.items() if v >= minimum)
    total = np.array([max(sum(c.values()), 1) for c in counts], float)
    X = np.array([[c.get(k, 0) / t for k in keys] for c, t in zip(counts, total)])
    return X, keys


def periodic_kernels(rows: Dict[float, np.ndarray], n_fields: int) -> np.ndarray:
    """The periodic autocorrelation kernel at each window width, as `run_molcrystals` builds it."""
    out = []
    for s, F in rows.items():
        spec = periodic.PeriodicSpec(r_max=PM.R_MAX, step=s, sigma=s, taper=PM.TAPER,
                                     background=True)
        blocks = periodic.periodic_block_sizes(spec, n_fields)
        sc = channel_scale(F, spec.n_bins, blocks=blocks)
        out.append(autocorrelation_kernel(F, scale=sc, n_bins=spec.n_bins, blocks=blocks))
    return np.stack(out)


def pair_sums(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Every kernel of a with every kernel of b, the two averaged."""
    return np.stack([0.5 * (x + z) for x in a for z in b])


def pocket_columns(meta: Sequence[dict]) -> np.ndarray:
    """The pocket numbers of every framework; NaN where a pore or a score is missing."""
    rows = []
    for m in meta:
        row: List[float] = []
        for site in POCKET_SITES:
            v = m.get("pocket", {}).get(site)
            row += list(v) if v else [np.nan] * len(PM.POCKET_NAMES)
        rows.append(row)
    return np.array(rows, float)


def load():
    """The frameworks with every descriptor, as arrays in one order."""
    z = np.load(PM.FEATURES)
    with open(PM.META, encoding="utf-8") as fh:
        info = json.load(fh)
    names = [str(n) for n in z["names"]]
    meta = info["frameworks"]
    table = {r["name"]: r for r in PM.read_table()}
    rows = {s: z[f"rows_{s:g}"] for s in info["sigmas"]}
    ok = np.ones(len(names), bool)
    for F in rows.values():
        ok &= np.all(np.isfinite(F), axis=1)
    ok &= np.array(["geometry" in m for m in meta])
    keep = np.flatnonzero(ok)
    names = [names[i] for i in keep]
    meta = [meta[i] for i in keep]
    rows = {s: F[keep] for s, F in rows.items()}
    y = np.array([float(table[n]["uptake"]) for n in names])
    groups = [PM.family(n) for n in names]
    return names, meta, rows, y, groups, int(len(ok) - len(keep))


def run() -> Dict[str, object]:
    t0 = time.time()
    names, meta, rows, y, groups, dropped = load()
    log(f"{len(names)} frameworks ({dropped} left out for a missing descriptor), "
        f"{len(set(groups))} families")
    geo = np.array([[m["geometry"][c] for c in GEOMETRY_COLUMNS] for m in meta], float)
    geo[:, GEOMETRY_COLUMNS.index("n_pores")] = np.log1p(geo[:, GEOMETRY_COLUMNS.index("n_pores")])
    el_X, el_keys = shares([m["elements"] for m in meta])
    ty_X, ty_keys = shares([m["types"] for m in meta])
    inorg = periodic.inorganic_fieldset(elements=[], physchem=periodic.INORGANIC_FIELDS,
                                        charge_model="electronegativity", alpha=1.0)
    n_fields = len(inorg.specs)
    pk = pocket_columns(meta)
    K = {"geometry": gaussian_kernels(geo),
         "element fractions": gaussian_kernels(el_X),
         "framework atom types": gaussian_kernels(ty_X),
         "periodic fields": periodic_kernels(rows, n_fields),
         "methane in the pores": gaussian_kernels(pk)}
    K["geometry with periodic fields"] = pair_sums(K["geometry"], K["periodic fields"])
    K["geometry with methane in the pores"] = pair_sums(K["geometry"], K["methane in the pores"])
    K["geometry with element fractions"] = pair_sums(K["geometry"], K["element fractions"])
    # everything together: the four number kernels at one width each, and the fields at the
    # window width whose index is the same (the widest width reuses the middle window)
    window = [0, 1, 2, 1]
    K["geometry with fields, methane and elements"] = np.stack(
        [(K["geometry"][w] + K["periodic fields"][window[w]] + K["methane in the pores"][w]
          + K["element fractions"][w]) / 4.0 for w in range(len(WIDTHS))])
    sig = [f"width {s:g} A" for s in rows]
    wl = [f"width {w:g}" for w in WIDTHS]
    labels = {"geometry": wl, "element fractions": wl, "framework atom types": wl,
              "methane in the pores": wl, "periodic fields": sig,
              "geometry with periodic fields": [f"{a}, {b}" for a in wl for b in sig],
              "geometry with methane in the pores": [f"{a}, {b}" for a in wl for b in wl],
              "geometry with element fractions": [f"{a}, {b}" for a in wl for b in wl],
              "geometry with fields, methane and elements":
              ["widths 0.5/0.25 A", "widths 1/0.5 A", "widths 2/1 A", "widths 4/0.5 A"]}
    models = {k: ("one", v) for k, v in K.items()}
    log(f"kernels built ({time.time() - t0:.0f} s)")
    res = cross_validate(models, y, labels, groups)
    log(f"cross-validation, families held out ({time.time() - t0:.0f} s)")
    rand_models = {k: models[k] for k in ("geometry", "periodic fields",
                                          "geometry with periodic fields")}
    res_rand = cross_validate(rand_models, y, labels, None)
    log(f"cross-validation, random folds ({time.time() - t0:.0f} s)")
    pairs = [("geometry with periodic fields", "geometry"),
             ("geometry with methane in the pores", "geometry"),
             ("periodic fields", "geometry"),
             ("periodic fields", "element fractions"),
             ("geometry with element fractions", "geometry"),
             ("geometry with fields, methane and elements", "geometry with element fractions")]
    cmp_rows = RG.compare(res, y, pairs)
    for r in cmp_rows:
        r["answer"] = answer(r)
    pairs_rand = [("geometry with periodic fields", "geometry")]
    cmp_rand = RG.compare(res_rand, y, pairs_rand)
    gate = [r["answer"] == "helps" for r in cmp_rows[:2]]
    payload = {"frameworks": len(names), "families": len(set(groups)),
               "left_out_missing": dropped, "target": "simulated methane uptake, unit not given",
               "y_mean": float(y.mean()), "y_sd": float(y.std()), "y_min": float(y.min()),
               "y_max": float(y.max()), "n_elements": len(el_keys), "n_types": len(ty_keys),
               "elements": el_keys, "types": ty_keys,
               "geometry_columns": list(GEOMETRY_COLUMNS),
               "models": RG.strip(res), "random_folds": RG.strip(res_rand),
               "comparisons": cmp_rows, "comparisons_random_folds": cmp_rand,
               "gate_parts": gate, "gate": bool(any(gate)), "margin": MARGIN,
               "folds": FOLDS, "repeats": REPEATS, "seconds": round(time.time() - t0, 1)}
    RG.jdump(payload, os.path.join(RESULTS, "mofuptake.json"))
    for m, r in res.items():
        log(f"  {m:44s} q2 {r['q2_mean']:+.3f}  RMSE {r['rmse_mean']:.3f}")
    for r in cmp_rows:
        log(f"  {r['model']} - {r['against']}: {r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] "
            f"{r['answer']}")
    return payload


def answer(row: dict, margin: float = MARGIN) -> str:
    """helps, does not help or not decided, from the interval of a difference of q²."""
    if row["lo"] > 0:
        return "helps"
    if row["lo"] > -margin and row["hi"] < margin:
        return "does not help"
    return "not decided"


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def _iv(r: dict) -> str:
    return f"{r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def report(path: Optional[str] = None) -> str:
    p = os.path.join(RESULTS, "mofuptake.json")
    lines = ["# Methane uptake of metal-organic frameworks (plan item NT10)", ""]
    if os.path.isfile(p):
        d = RG.jload(p)
        lines += [f"{d['frameworks']} frameworks of `examples/mof_uptake` (a random subset; "
                  f"{d['families']} families). Label: simulated methane uptake, unit not given "
                  f"in the data record; mean {d['y_mean']:.2f}, spread {d['y_sd']:.2f}, range "
                  f"{d['y_min']:.2f} to {d['y_max']:.2f}. Five folds repeated three times; "
                  "every fold holds out whole families of frameworks. The width and the ridge "
                  "are chosen by the evidence on the training block.", "",
                  "| Description | q², mean of 3 repeats | Root mean squared error | "
                  "Settings chosen (folds) |", "|---|---:|---:|---|"]
        for name, r in d["models"].items():
            ch = ", ".join(f"{k} ({v})" for k, v in r["chosen"].items())
            lines.append(f"| {name} | {r['q2_mean']:+.3f} | {r['rmse_mean']:.3f} | {ch} |")
        lines += ["", "## The gate", "",
                  "| Question | Difference in q² (95 % interval) | Answer |", "|---|---|---|"]
        gate_names = ["Periodic fields added to the geometry",
                      "Methane in the pores added to the geometry"]
        for r, nm in zip(d["comparisons"][:2], gate_names):
            lines.append(f"| {nm} | {_iv(r)} | **{r['answer']}** |")
        lines += ["", "Rule: helps where the interval lies wholly above zero; does not help "
                  f"where it lies wholly inside +/-{d['margin']:g}; not decided otherwise. "
                  f"Gate (at least one of the two helps): **{'met' if d['gate'] else 'not met'}**.",
                  "", "## Other comparisons (not part of the gate)", "",
                  "| Comparison | Difference in q² (95 % interval) |", "|---|---|"]
        for r in d["comparisons"][2:]:
            lines.append(f"| {r['model']} minus {r['against']} | {_iv(r)} |")
        lines += ["", "## Random folds instead of family folds", "",
                  "| Description | q² with families held out | q² with random folds |",
                  "|---|---:|---:|"]
        for name, r in d["random_folds"].items():
            lines.append(f"| {name} | {d['models'][name]['q2_mean']:+.3f} | "
                         f"{r['q2_mean']:+.3f} |")
        for r in d["comparisons_random_folds"]:
            lines += ["", f"{r['model']} minus {r['against']} with random folds: {_iv(r)}."]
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
    ap.add_argument("--report", action="store_true", help="only rebuild the table")
    args = ap.parse_args(argv)
    if not args.report:
        run()
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Plan item BT11, a free pilot: does a thermodynamic factor show in the boxes that item BT9 stored?

Item BT11 needs the thermodynamic factor of the salt, that is how far the salt is from an ideal
solution. The plan takes it from the Kirkwood-Buff integrals of the simulated boxes and warns
that this needs boxes several times larger than those of BT5 and long runs. Before that cost is
paid, this pilot asks whether the boxes of item BT9 already show a usable signal. They hold the
centre of every molecule once per picosecond for 4 ns (``centres.npz``) and nothing else, and
each has 1,000 solvent molecules.

The route is the number fluctuation. The molecules in a cube that is smaller than the box are
counted in every frame. The covariance of the counts of two species, divided by the volume of the
cube, is the same quantity as the Kirkwood-Buff matrix of the species, and a ratio of such
quantities gives the factor without any radial distribution function.

The definition, with the units of the cell model
------------------------------------------------
Let the solvents be 1 to k and let the salt be one species with the number N_s = (N_+ + N_-)/2
and the density rho_s, which is the concentration of the salt. Let B be the covariance of the
counts of these species in the cube divided by its volume. In the grand canonical ensemble,
d rho_i = (B_ij / kT) d mu_j. At constant pressure the Gibbs-Duhem relation is
rho_s d mu_s + sum_j rho_j d mu_j = 0, with mu_s = mu_+ + mu_-. The solvents keep their
number ratios, so d rho_j = rho_j eps for one eps. These equations are linear in the unknowns
d mu_s, d mu_j and eps. The factor is

    Gamma = d ln(a_+ a_-)^(1/2) / d ln rho_s = rho_s d mu_s / (2 kT d rho_s),

which is 1 for an ideal solution and 1/2 if every cation is bound to one anion (then the pairs
are the neutral species). The molality, the weight ratio and the number ratio of the solvents
differ a little in what they keep fixed; this pilot keeps the number ratio.

What the pilot does not do
--------------------------
The cube is open and the box is closed, so the fluctuations in a cube that is a large share of
the box are too small by a factor near one minus that share. The pilot reports the cubes of
one quarter, one third and one half of the side and does not correct them. Molecules are points
at their centres, so the solvent structure is coarse. The run is 4 ns, so the counts of the
ions, of which there are 9 to 70 pairs, are correlated over long times. The measured factor
is that of Landesfeind and Gasteiger (J. Electrochem. Soc. 166, A3079, 2019): equation 5 of the
paper defines it as 1 + d ln f / d ln c, with f the mean molar activity coefficient, so it is
the same quantity. The authors call their data for EC:EMC 3:7 at 0.1 mol/L erroneous, so the
measured function is not a reference at that concentration.

The closed box, corrected (11 December 2026; the rule was fixed before any corrected number was
computed)
------------------------------------------------------------------------------------------
The pilot of 21 November 2026 left the closed box uncorrected, and the plan says that this
correction comes before any large box is started. The correction is that of the spatial block
analysis (Sevilla and Cortes-Huerto, arXiv:2110.14536, Eq. 14, which restates Cortes-Huerto,
Kremer and Potestio, J. Chem. Phys. 145, 141103, 2016). A box of fixed volume V0 holds a fixed
number of molecules. A cube of volume V inside it, of side share*L0 with share = (V/V0)^(1/3),
then has the covariance matrix B(V) of its counts, divided by V, with the form

    B(V) = (1 - share^3) B_inf + C / (share L0).

B_inf is the matrix of an open system, which is what the definition above needs. The first term
is the effect of the closed box. The second term is the effect of the surface of the cube: the
molecules near the surface are correlated with molecules outside. C is a matrix that is not
known. For every element of the matrix, B_inf and C are the two coefficients of a linear
regression on the cubes of a window of shares, and the factor is then read from B_inf with the
same equations as before. The form holds only where the cube is larger than the range of the
correlations of the liquid. The paper estimates that a share of about 0.3 is the largest that
can be used, and the correlation length of an electrolyte is of the order of 1 nm, which is
about 0.18 of the side of the boxes of item BT9 (5.7 nm). So the window is narrow, and this
reading asks first whether the boxes of item BT9 are large enough for it.

* **The two windows.** Window A has the shares 0.200, 0.225, 0.250, 0.275 and 0.300. Window B
  has 0.20, 0.25, 0.30, 0.35, 0.40, 0.45 and 0.50. Window A is the one that the paper
  recommends, and window B shows how much the answer depends on the choice. Both are fixed
  here and neither is changed after the numbers are seen.
* **What is read.** The 12 boxes of the concentration series (six concentrations, two starts
  each, 4 ns), for the four concentrations of 1.1 mol/L or more: 1.13, 1.48, 1.98 and 2.97
  mol/L. At 0.1 mol/L the authors of the measured function call their own data erroneous,
  and the gap of the pilot is largest from 1.1 mol/L. The ratio of the simulated to
  the measured factor is formed for each box with window A, and the two starts of a
  concentration are combined by the geometric mean.
* **Is the method readable on these boxes?** It is if both of the following hold. (i) The
  geometric mean over the 12 boxes of the ratio of the factor from window B to that from
  window A lies between 0.8 and 1.25. (ii) The scatter of one start (the root mean square of
  the difference of the logarithms of the two starts, divided by the square root of 2, over
  the six concentrations) is at most 0.25 in the logarithm of the factor.
* **Does the corrected factor reach the measured level?** It does if the geometric mean of the
  four concentration ratios of window A lies between 1/1.4 and 1.4. The factor of 1.4 is the
  uncertainty of one label of item BT9 (one standard deviation).
* **What the three outcomes mean.** (a) Readable and the level reached: the closed box was a
  main cause of the low factor, and the corrected factor is usable as a label; the next step
  is the 62 formulations. (b) Readable and the level not reached: the closed box is not the
  cause. The force field with the charges of the ions multiplied by 0.7 does not give the
  measured factor, so the item ends for this force field and the large boxes are not
  started. (c) Not readable: the boxes of item BT9 are too small for this route, and the large
  boxes are the only way on. They are not started either, and their cost is stated.
* **Two exact checks, which must pass before any number is read.** Points placed at random in a
  closed box have no correlations, so the corrected factor is 1 within 5 %. Ions placed in
  pairs 3 angstrom apart in a large box give 1/2 once the cube is larger than the pair, and
  the corrected value must be closer to 1/2 than the uncorrected value of the cube of one
  quarter, or equal to it within the scatter.
* **Described and not judged:** the rank correlation of the corrected factor with the measured
  one; the corrected factor of the two 20 ns boxes (1.13 and 2.97 mol/L); of the boxes with
  other charge factors; and of the 62 formulations. These numbers do not change the outcome.

Stages
------
    python benchmarks/run_kbpilot.py --stage series    # the six concentrations, two starts each
    python benchmarks/run_kbpilot.py --stage all62     # the 62 formulations
    python benchmarks/run_kbpilot.py --stage charges   # the older boxes with other charge factors
    python benchmarks/run_kbpilot.py --stage closed    # the series and the 20 ns boxes, corrected
    python benchmarks/run_kbpilot.py --stage closed_other   # the boxes with other charge factors
    python benchmarks/run_kbpilot.py --stage closed62       # the 62 formulations, corrected
    python benchmarks/run_kbpilot.py --stage report    # the table
    python benchmarks/run_kbpilot.py                   # all of them
"""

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

import run_diffusion as RD                                                   # noqa: E402

RESULTS = os.path.join(HERE, "results", "kbpilot")

#: the cubes, as shares of the side of the box
CUBES = (0.25, 1.0 / 3.0, 0.5)
#: every STRIDE-th frame is used (the frames are one picosecond apart)
STRIDE = 5
#: random cubes per frame
ORIGINS = 40
BLOCKS = 8
SEED = 0
CATION, ANION = "LI", "ANI"


# ------------------------------------------------------------------------------------ the data


def load_box(path: str):
    """The wrapped centres (frames, molecules, 3), the species name of every molecule and the
    side of the box, in angstrom."""
    with np.load(path) as z:
        centres = np.asarray(z["centres"], float)
        names = [str(n) for n in z["names"]]
        side = float(z["side"])
    return np.mod(centres, side), names, side


def species_of(names: Sequence[str]):
    """The index of the species of every molecule and the species names: the cation, the anion,
    then the solvents in sorted order."""
    solvents = sorted({n for n in names if n not in (CATION, ANION)})
    order = [CATION, ANION] + solvents
    index = {n: i for i, n in enumerate(order)}
    return np.array([index[n] for n in names]), order


def cube_counts(centres: np.ndarray, species: np.ndarray, n_species: int, side: float,
                share: float, origins: int = ORIGINS, stride: int = STRIDE,
                seed: int = SEED) -> np.ndarray:
    """The numbers of every species in random cubes of side `share` times the box, for every
    `stride`-th frame. Shape (frames, origins, species). The cubes wrap around the box."""
    rng = np.random.default_rng(seed)
    frames = centres[::stride]
    onehot = np.zeros((len(species), n_species))
    onehot[np.arange(len(species)), species] = 1.0
    ell = share * side
    out = np.zeros((len(frames), origins, n_species))
    for f, x in enumerate(frames):
        o = rng.uniform(0.0, side, (origins, 3))
        d = np.mod(x[None, :, :] - o[:, None, :], side)
        inside = np.all(d < ell, axis=2).astype(float)
        out[f] = inside @ onehot
    return out


# ---------------------------------------------------------------------------------- the factor


def thermodynamic_factor(counts: np.ndarray, volume: float) -> float:
    """The factor Gamma from the counts of the species in cubes of the given volume.

    `counts` has shape (samples, species) with the cation first, the anion second and the
    solvents after them. See the docstring of this file for the definition.
    """
    counts = np.asarray(counts, float)
    n_s = 0.5 * (counts[:, 0] + counts[:, 1])
    z = np.column_stack([n_s, counts[:, 2:]])
    rho = z.mean(axis=0) / volume
    B = np.atleast_2d(np.cov(z, rowvar=False, bias=True)) / volume
    return thermodynamic_factor_from_matrix(B, rho)


def thermodynamic_factor_from_matrix(B: np.ndarray, rho: np.ndarray) -> float:
    """The factor Gamma from the matrix B of the covariances of the counts divided by the
    volume, and the densities `rho`: the salt first (the number of salt units) and then the
    solvents."""
    B = np.atleast_2d(np.asarray(B, float))
    rho = np.asarray(rho, float)
    k = len(rho) - 1
    # unknowns: d mu_s, d mu_1 .. d mu_k (in kT), eps; the right side fixes d rho_s = 1
    A = np.zeros((k + 2, k + 2))
    b = np.zeros(k + 2)
    A[0, :k + 1] = B[0]
    b[0] = 1.0
    for j in range(k):
        A[1 + j, :k + 1] = B[1 + j]
        A[1 + j, k + 1] = -rho[1 + j]
    A[k + 1, :k + 1] = rho
    x = np.linalg.solve(A, b)
    return float(0.5 * rho[0] * x[0])


def block_error(counts: np.ndarray, volume: float, blocks: int = BLOCKS) -> Dict[str, float]:
    """The factor of the whole run and its standard error from `blocks` blocks of frames.

    `counts` has shape (frames, origins, species).
    """
    whole = thermodynamic_factor(counts.reshape(-1, counts.shape[-1]), volume)
    parts = np.array_split(np.arange(counts.shape[0]), blocks)
    vals = [thermodynamic_factor(counts[p].reshape(-1, counts.shape[-1]), volume)
            for p in parts]
    return {"gamma": whole,
            "se": float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1
            else float("nan")}


def box_factors(path: str, shares: Sequence[float] = CUBES) -> Dict[str, object]:
    centres, names, side = load_box(path)
    species, order = species_of(names)
    out = {"side": side, "species": order, "n": [int(np.sum(species == i))
                                                  for i in range(len(order))],
           "cubes": {}}
    for share in shares:
        counts = cube_counts(centres, species, len(order), side, share)
        out["cubes"][f"{share:.3f}"] = block_error(counts, (share * side) ** 3)
    return out


# ---------------------------------------------------------------- the closed box, corrected

#: the shares of the side of the box in the two windows of the corrected reading (see the
#: docstring of this file; both were fixed before any corrected number was computed)
WINDOW_A = (0.200, 0.225, 0.250, 0.275, 0.300)
WINDOW_B = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50)
#: the uncertainty of one label of item BT9 (one standard deviation), as a factor
LABEL_FACTOR = 1.4
#: the bounds of the reading
WINDOW_AGREE = (0.8, 1.25)
START_SCATTER_MAX = 0.25
#: the concentrations (mol/L) at which the level is judged
LEVEL_FROM = 1.0


def _salt_and_solvents(counts: np.ndarray) -> np.ndarray:
    """The columns that the factor uses: the number of salt units (the mean of the cation and
    the anion) and then the solvents."""
    counts = np.asarray(counts, float)
    return np.column_stack([0.5 * (counts[..., 0] + counts[..., 1]).reshape(-1)]
                           + [counts[..., j].reshape(-1) for j in range(2, counts.shape[-1])])


def count_matrix(counts: np.ndarray, volume: float) -> np.ndarray:
    """The covariance of the counts of the salt and the solvents in cubes of the given volume,
    divided by that volume. `counts` has shape (frames, origins, species)."""
    z = _salt_and_solvents(counts)
    return np.atleast_2d(np.cov(z, rowvar=False, bias=True)) / volume


def open_matrix(shares: Sequence[float], matrices: Sequence[np.ndarray], side: float
                ) -> np.ndarray:
    """The matrix of the open system from the matrices of cubes of several sizes.

    Every element follows B(share) = (1 - share^3) B_inf + C / (share side), and B_inf and C are
    found by least squares over the shares.
    """
    shares = np.asarray(shares, float)
    design = np.column_stack([1.0 - shares ** 3, 1.0 / (shares * side)])
    stack = np.array([np.asarray(m, float).ravel() for m in matrices])
    coef, *_ = np.linalg.lstsq(design, stack, rcond=None)
    size = np.asarray(matrices[0]).shape[0]
    b_inf = coef[0].reshape(size, size)
    return 0.5 * (b_inf + b_inf.T)


def closed_factor(counts_by_share: Dict[float, np.ndarray], window: Sequence[float],
                  side: float, rho: np.ndarray) -> float:
    """The corrected factor of one stretch of frames for one window of shares. `rho` holds the
    densities of the salt and the solvents in the whole box."""
    mats = [count_matrix(counts_by_share[s], (s * side) ** 3) for s in window]
    return thermodynamic_factor_from_matrix(open_matrix(window, mats, side), rho)


def closed_box_factors(centres: np.ndarray, names: Sequence[str], side: float,
                       windows: Dict[str, Sequence[float]] = None,
                       blocks: int = BLOCKS) -> Dict[str, object]:
    """The corrected factor of one box for each window, and its standard error over blocks of
    frames. The counts of every share are taken once."""
    windows = windows or {"A": WINDOW_A, "B": WINDOW_B}
    species, order = species_of(names)
    shares = sorted({s for w in windows.values() for s in w})
    counts = {s: cube_counts(centres, species, len(order), side, s) for s in shares}
    n = np.array([np.sum(species == i) for i in range(len(order))], float)
    rho = np.concatenate([[0.5 * (n[0] + n[1])], n[2:]]) / side ** 3
    parts = np.array_split(np.arange(next(iter(counts.values())).shape[0]), blocks)
    out: Dict[str, object] = {"side": side, "species": order, "n": [int(v) for v in n]}
    for key, window in windows.items():
        whole = closed_factor(counts, window, side, rho)
        vals = [closed_factor({s: counts[s][p] for s in window}, window, side, rho)
                for p in parts]
        out[key] = {"gamma": whole,
                    "se": float(np.std(vals, ddof=1) / np.sqrt(len(vals)))}
    return out


def closed_box_stage(names: Sequence[str]) -> Dict[str, object]:
    """The corrected factors of the named runs of item BT9 (the series, the 20 ns boxes or any
    other run that has stored centres)."""
    out: Dict[str, object] = {"boxes": {}}
    for name in names:
        path = os.path.join(RD.run_dir(name), "centres.npz")
        if not os.path.isfile(path):
            continue
        t0 = time.time()
        centres, box_names, side = load_box(path)
        res = closed_box_factors(centres, box_names, side)
        res["run"] = name
        run_file = os.path.join(RD.RESULTS, f"run_{name}.json")
        run: Dict[str, object] = {}
        if os.path.isfile(run_file):
            with open(run_file, encoding="utf-8") as fh:
                run = json.load(fh)
        res["molarity"] = float(run["molarity"]) if "molarity" in run else None
        if "measured" in run and "thermodynamic_factor" in run["measured"]:
            res["measured_factor"] = float(run["measured"]["thermodynamic_factor"])
        out["boxes"][name] = res
        print(f"  {name}: A {res['A']['gamma']:.2f} +/- {res['A']['se']:.2f}, "
              f"B {res['B']['gamma']:.2f} +/- {res['B']['se']:.2f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    return out


def closed_reading(boxes: Dict[str, dict]) -> Dict[str, object]:
    """The reading of the rule in the docstring of this file, from the corrected factors of the
    boxes of the series (the runs of RD.CONCENTRATION_RUNS)."""
    series = [boxes[n] for names in RD.CONCENTRATION_RUNS.values() for n in names if n in boxes]
    if not series:
        return {}
    window_ratio = [b["B"]["gamma"] / b["A"]["gamma"] for b in series]
    by_conc: Dict[str, List[dict]] = {}
    for key, names in RD.CONCENTRATION_RUNS.items():
        got = [boxes[n] for n in names if n in boxes]
        if got:
            by_conc[key] = got
    diffs = []
    for got in by_conc.values():
        if len(got) == 2:
            diffs.append(np.log(got[0]["A"]["gamma"]) - np.log(got[1]["A"]["gamma"]))
    scatter = float(np.sqrt(np.mean(np.square(diffs)) / 2.0)) if diffs else float("nan")
    ratios = {}
    for key, got in by_conc.items():
        mol = float(np.mean([g["molarity"] for g in got]))
        if mol < LEVEL_FROM:
            continue
        r = [g["A"]["gamma"] / g["measured_factor"] for g in got]
        ratios[key] = {"molarity": mol, "ratio": float(np.exp(np.mean(np.log(r)))),
                       "measured": float(got[0]["measured_factor"])}
    level = (float(np.exp(np.mean(np.log([v["ratio"] for v in ratios.values()]))))
             if ratios else float("nan"))
    mean_window = float(np.exp(np.mean(np.log(window_ratio))))
    readable = (WINDOW_AGREE[0] <= mean_window <= WINDOW_AGREE[1]
                and scatter <= START_SCATTER_MAX)
    reached = (1.0 / LABEL_FACTOR) <= level <= LABEL_FACTOR
    if not readable:
        outcome = "c"
    else:
        outcome = "a" if reached else "b"
    meas = [b["measured_factor"] for b in series]
    return {"window_ratio": mean_window, "window_ratio_each": window_ratio,
            "scatter": scatter, "ratios": ratios, "level": level,
            "readable": bool(readable), "level_reached": bool(reached), "outcome": outcome,
            "spearman_a": float(_spearman(meas, [b["A"]["gamma"] for b in series])),
            "spearman_b": float(_spearman(meas, [b["B"]["gamma"] for b in series]))}


# ---------------------------------------------------------------------------------- the stages


def series_stage() -> Dict[str, object]:
    out: Dict[str, object] = {"boxes": {}}
    for key, names in RD.CONCENTRATION_RUNS.items():
        for name in names:
            path = os.path.join(RD.run_dir(name), "centres.npz")
            if not os.path.isfile(path):
                continue
            t0 = time.time()
            res = box_factors(path)
            with open(os.path.join(RD.RESULTS, f"run_{name}.json"), encoding="utf-8") as fh:
                run = json.load(fh)
            res["run"] = name
            res["molarity"] = float(run["molarity"])
            res["measured_factor"] = float(run["measured"]["thermodynamic_factor"])
            out["boxes"][name] = res
            print(f"  {name}: " + ", ".join(f"{k} {v['gamma']:.2f}"
                                             for k, v in res["cubes"].items())
                  + f" (measured {res['measured_factor']:.2f}, {time.time() - t0:.0f} s)",
                  flush=True)
    return out


def all62_stage() -> Dict[str, object]:
    out: Dict[str, object] = {"boxes": {}}
    for fid, names in RD.ALL_FORMULATION_RUNS.items():
        for name in names:
            path = os.path.join(RD.run_dir(name), "centres.npz")
            if not os.path.isfile(path):
                print(f"  {name}: no stored centres", flush=True)
                continue
            res = box_factors(path)
            res["id"] = fid
            res["run"] = name
            out["boxes"][name] = res
            print(f"  {name}: " + ", ".join(f"{k} {v['gamma']:.2f}"
                                             for k, v in res["cubes"].items()), flush=True)
    return out


def charges_stage() -> Dict[str, object]:
    """The older boxes of item BT9 at the reference electrolyte: factors of 1, 0.8 and 0.7 on the
    charges of the ions, and several sizes and starts at 0.8."""
    out: Dict[str, object] = {"boxes": {}}
    for name, run in RD.RUNS.items():
        if name.startswith(("form_", "conc_")) or "settings" not in run:
            continue
        path = os.path.join(RD.run_dir(name), "centres.npz")
        if not os.path.isfile(path):
            continue
        res = box_factors(path)
        res["run"] = name
        res["ion_charge_scale"] = float(run["settings"].get("ion_charge_scale", 1.0))
        res["n_solvent"] = int(run["settings"].get("n_solvent", 250))
        out["boxes"][name] = res
        print(f"  {name}: scale {res['ion_charge_scale']:g}, {res['n_solvent']} solvent molecules: "
              + ", ".join(f"{k} {v['gamma']:.2f}" for k, v in res["cubes"].items()), flush=True)
    return out


def closed_stage() -> Dict[str, object]:
    """The corrected factor of the 12 boxes of the series and the two boxes of 20 ns."""
    names = [n for pair in RD.CONCENTRATION_RUNS.values() for n in pair]
    names += list(RD.LONG_RUNS.values())
    out = closed_box_stage(names)
    series = {n: b for n, b in out["boxes"].items() if n in names[:-len(RD.LONG_RUNS)]}
    out["reading"] = closed_reading(series)
    return out


def closed_other_stage() -> Dict[str, object]:
    """The corrected factor of the older boxes with other charge factors. Described and not
    judged."""
    charges = [n for n, run in RD.RUNS.items()
               if not n.startswith(("form_", "conc_", "long_", "temp_", "tn_"))
               and "settings" in run]
    out = closed_box_stage(charges)
    for n, b in out["boxes"].items():
        b["ion_charge_scale"] = float(RD.RUNS[n]["settings"].get("ion_charge_scale", 1.0))
        b["n_solvent"] = int(RD.RUNS[n]["settings"].get("n_solvent", 250))
    return out


def closed62_stage() -> Dict[str, object]:
    """The corrected factor of the 62 formulations (one box each, and two for the reference).
    Described and not judged."""
    forms = [n for names in RD.ALL_FORMULATION_RUNS.values() for n in names]
    out = closed_box_stage(forms)
    for fid, names in RD.ALL_FORMULATION_RUNS.items():
        for n in names:
            if n in out["boxes"]:
                out["boxes"][n]["id"] = fid
    return out


def save(name: str, payload: Dict[str, object], base: str = RESULTS) -> None:
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)


def _read(base: str, name: str) -> Dict[str, object]:
    with open(os.path.join(base, f"{name}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def _spearman(a, b):
    return RD.spearman(a, b)


def closed_lines(results: str) -> List[str]:
    """The section of the table on the corrected factor, from the stored stages."""
    path = os.path.join(results, "closed.json")
    if not os.path.isfile(path):
        return []
    closed = _read(results, "closed")
    series = _read(results, "series")["boxes"]
    reading = closed["reading"]
    out: List[str] = []
    w = out.append
    w("## The closed box, corrected")
    w("")
    w("The cubes of a window of sizes are counted in every box, and the matrix of the open "
      "system is found by the regression of the docstring of `benchmarks/run_kbpilot.py` (the "
      "form of Sevilla and Cortes-Huerto, arXiv:2110.14536, Eq. 14). Window A has the cubes "
      "0.200 to 0.300 of the side of the box and window B has 0.20 to 0.50. The rule of the "
      "reading was written before any corrected number was computed. The error after +/- is "
      f"the standard error over {BLOCKS} blocks of frames.")
    w("")
    w("| Run | Molarity, mol/L | Measured factor | Cube 1/4, not corrected | "
      "Window A, corrected | Window B, corrected |")
    w("|---|---:|---:|---:|---:|---:|")
    for name, b in sorted(closed["boxes"].items(),
                          key=lambda kv: (kv[1]["molarity"], kv[0])):
        old = series.get(name)
        plain = (f"{old['cubes']['0.250']['gamma']:.2f}" if old is not None else "-")
        w(f"| {name} | {b['molarity']:.2f} | {b['measured_factor']:.2f} | {plain} | "
          f"{b['A']['gamma']:.2f} +/- {b['A']['se']:.2f} | "
          f"{b['B']['gamma']:.2f} +/- {b['B']['se']:.2f} |")
    w("")
    w("The runs with `_long` in their name are boxes of 20 ns; the others are of 4 ns.")
    w("")
    w("**The reading of the rule.**")
    w("")
    lo, hi = WINDOW_AGREE
    w(f"* *Is the method readable?* The geometric mean over the 12 boxes of the factor from "
      f"window B over the factor from window A is {reading['window_ratio']:.2f} (the rule asks "
      f"for {lo:g} to {hi:g}), with single boxes from "
      f"{min(reading['window_ratio_each']):.2f} to {max(reading['window_ratio_each']):.2f}. "
      f"The scatter of one start is {reading['scatter']:.2f} in the logarithm of the factor "
      f"(the rule asks for at most {START_SCATTER_MAX:g}). So the method is "
      + ("readable." if reading["readable"] else "not readable."))
    w(f"* *Is the measured level reached?* The ratio of the factor of window A to the measured "
      f"factor, as the geometric mean of the two starts, is "
      + ", ".join(f"{v['ratio']:.2f} at {v['molarity']:.2f} mol/L"
                  for v in sorted(reading["ratios"].values(), key=lambda v: v["molarity"]))
      + f". Its geometric mean over the four concentrations is {reading['level']:.2f}, and the "
      f"rule asks for {1 / LABEL_FACTOR:.2f} to {LABEL_FACTOR:g}. The level is "
      + ("reached." if reading["level_reached"] else "not reached."))
    meaning = {"a": "the closed box was a main cause of the low factor",
               "b": "the closed box is not the cause: the force field with the charges of the "
                    "ions multiplied by 0.7 does not give the measured factor",
               "c": "the boxes of item BT9 are too small for this route"}
    w(f"* *Outcome ({reading['outcome']}).* {meaning[reading['outcome']].capitalize()}.")
    both = [series[n] for n in series if n in closed["boxes"]]
    plain_rank = _spearman([b["measured_factor"] for b in both],
                           [b["cubes"]["0.250"]["gamma"] for b in both])
    w(f"* *Described, not judged.* The rank correlation of the corrected factor with the "
      f"measured one over the 12 boxes is {reading['spearman_a']:+.2f} (window A) and "
      f"{reading['spearman_b']:+.2f} (window B); the cube of 1/4 without correction gave "
      f"{plain_rank:+.2f}.")
    w("")
    pathc = os.path.join(results, "closed_other.json")
    if os.path.isfile(pathc):
        c = _read(results, "closed_other")["boxes"]
        w("**The boxes with other charge factors, corrected** (described, not judged). The "
          "measured factor at 1.11 mol/kg is 2.37.")
        w("")
        w("| Run | Factor on the charges | Solvent molecules | Window A | Window B |")
        w("|---|---:|---:|---:|---:|")
        for r in sorted(c.values(), key=lambda r: (-r["ion_charge_scale"], r["n_solvent"],
                                                   r["run"])):
            w(f"| {r['run']} | {r['ion_charge_scale']:g} | {r['n_solvent']} | "
              f"{r['A']['gamma']:.2f} +/- {r['A']['se']:.2f} | "
              f"{r['B']['gamma']:.2f} +/- {r['B']['se']:.2f} |")
        w("")
    path62 = os.path.join(results, "closed62.json")
    if os.path.isfile(path62):
        a = _read(results, "closed62")["boxes"]
        w("**The 62 formulations, corrected** (described, not judged; window A; there is no "
          "measured factor for these electrolytes).")
        w("")
        w("| Formulation | Run | Window A | Window B |")
        w("|---|---|---:|---:|")
        for r in sorted(a.values(), key=lambda r: (r["id"], r["run"])):
            w(f"| {r['id']} | {r['run']} | {r['A']['gamma']:.2f} +/- {r['A']['se']:.2f} | "
              f"{r['B']['gamma']:.2f} +/- {r['B']['se']:.2f} |")
        w("")
    return out


def write_table(results: str = RESULTS) -> str:
    series = _read(results, "series")
    out: List[str] = ["# Item BT11, a pilot: the thermodynamic factor from the stored boxes", ""]
    w = out.append
    w("The factor is read from the fluctuations of the numbers of molecules in cubes, in the boxes "
      "of item BT9 (1,000 solvent molecules, 4 ns, charges of the ions multiplied by 0.7). The "
      "definition and what the pilot leaves out are in the docstring of "
      "`benchmarks/run_kbpilot.py`. The cubes are 1/4, 1/3 and 1/2 of the side of the box; they "
      "are not corrected for the closed box. The error after +/- is the standard error over "
      f"{BLOCKS} blocks of frames.")
    w("")
    w("## The six concentrations of the series")
    w("")
    w("| Run | Molarity, mol/L | Measured factor | Cube 1/4 | Cube 1/3 | Cube 1/2 |")
    w("|---|---:|---:|---:|---:|---:|")
    boxes = sorted(series["boxes"].values(), key=lambda r: (r["molarity"], r["run"]))
    for r in boxes:
        cells = " | ".join(f"{v['gamma']:.2f} +/- {v['se']:.2f}" for v in r["cubes"].values())
        w(f"| {r['run']} | {r['molarity']:.2f} | {r['measured_factor']:.2f} | {cells} |")
    w("")
    mol = [r["molarity"] for r in boxes]
    meas = [r["measured_factor"] for r in boxes]
    for key in boxes[0]["cubes"]:
        g = [r["cubes"][key]["gamma"] for r in boxes]
        w(f"* Cube {float(key):.2f} of the side: the rank correlation with the measured factor "
          f"is {_spearman(meas, g):+.2f}, and the rank correlation with the molarity "
          f"{_spearman(mol, g):+.2f}.")
    w("")
    pathc = os.path.join(results, "charges.json")
    if os.path.isfile(pathc):
        c = _read(results, "charges")["boxes"]
        w("## The factor on the charges of the ions")
        w("")
        w("The older boxes of item BT9 at the reference electrolyte (1.11 mol/kg). The measured "
          "factor at this concentration is 2.37. The boxes of the series at 0.7 are in the first "
          "table.")
        w("")
        w("| Run | Factor on the charges | Solvent molecules | Cube 1/4 | Cube 1/3 | Cube 1/2 |")
        w("|---|---:|---:|---:|---:|---:|")
        for r in sorted(c.values(), key=lambda r: (-r["ion_charge_scale"], r["n_solvent"], r["run"])):
            cells = " | ".join(f"{v['gamma']:.2f} +/- {v['se']:.2f}" for v in r["cubes"].values())
            w(f"| {r['run']} | {r['ion_charge_scale']:g} | {r['n_solvent']} | {cells} |")
        w("")
    path62 = os.path.join(results, "all62.json")
    if os.path.isfile(path62):
        a = _read(results, "all62")["boxes"]
        w("## The 62 formulations")
        w("")
        w("The cube of 1/2 of the side. There is no measured factor for these electrolytes.")
        w("")
        w("| Formulation | Run | Factor, cube 1/2 | Standard error |")
        w("|---|---|---:|---:|")
        for r in sorted(a.values(), key=lambda r: (r["id"], r["run"])):
            v = r["cubes"][f"{CUBES[-1]:.3f}"]
            w(f"| {r['id']} | {r['run']} | {v['gamma']:.2f} | {v['se']:.2f} |")
        w("")
    out.extend(closed_lines(results))
    path = os.path.join(results, "table.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("series", "all62", "charges", "closed", "closed_other",
                                         "closed62", "report", "all"), default="all")
    ap.add_argument("--results", default=RESULTS)
    args = ap.parse_args(argv)
    stages = (("series", "all62", "charges", "closed", "closed_other", "closed62", "report")
              if args.stage == "all" else (args.stage,))
    for stage in stages:
        if stage == "series":
            save("series", series_stage(), args.results)
        elif stage == "all62":
            save("all62", all62_stage(), args.results)
        elif stage == "charges":
            save("charges", charges_stage(), args.results)
        elif stage == "closed":
            save("closed", closed_stage(), args.results)
        elif stage == "closed_other":
            save("closed_other", closed_other_stage(), args.results)
        elif stage == "closed62":
            save("closed62", closed62_stage(), args.results)
        else:
            print("the table:", write_table(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

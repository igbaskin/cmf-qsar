#!/usr/bin/env python
"""
Is the film of a battery inside the domain of the lithium hop model?  Plan item BT13, part (b).

The film that forms on the negative electrode (the solid-electrolyte interphase) holds lithium
fluoride, lithium oxide and lithium carbonate as crystals. The hop model of item BT7 predicts the
barrier of one lithium hop from the structure. It was fitted to the barriers of 1,652 hops in
852 crystals of the public set nebDFT2k, which holds no phase of the film: no crystal with only
lithium, carbon, oxygen and fluorine. Part (b) asks whether the model is still reliable on them.

The question is the one of the tolerance rule of item MS1. A model has a *calibrated deviation*:
the spread of its prediction, multiplied by one factor so that the errors on hops it has not seen,
divided by the deviation (the z value), have a root mean square of one. A phase is inside the
domain if its barriers fall within those deviations.

What is compared
----------------
* The *prediction*: a random forest (300 trees) on the invariant rows of the field description of
  the hop (the rows that item BT7 uses), fitted to all 1,652 hops. Its deviation is the spread of
  the predictions of its trees. The factor is measured on ten folds that hold out whole
  structures. This is the arm **fields**. The arm **fields with bond-valence barrier** adds the
  barrier of the bond-valence method as one more column, as item MS1 does; it is reported, and it
  is not part of the gate, because the bond-valence barrier of the training hops comes from the
  collection and the one of the new hops is computed here by another program of the same method.
* The *reference*: the barrier of the same vacancy hop from a nudged elastic band with VASP
  (``vasp_neb.py``): PBE, a supercell with one lithium vacancy of charge -1, the highest image of a
  band of five images with the climbing image, minus the initial end state. It is the same kind of
  calculation that gave the training labels. The hops are the nearest-neighbour hops of each
  phase, one for every orbit of the space group (``prepare_film_phases.py``).

The gate, fixed before any barrier of the film was calculated
-------------------------------------------------------------
Only the vacancy mechanism is tested, because it is the one that the training labels have. For
every hop the z value is (VASP barrier minus predicted barrier) divided by the calibrated
deviation of the arm **fields**. Read it in three ways:

* **inside the domain** if every |z| is at most 2 and the root mean square of the z values is at
  most 1.5;
* **outside the domain** if any |z| is above 3, or the root mean square is above 2;
* **not decided** otherwise.

Also reported, and not part of the gate: the mean absolute error in eV against the 0.21 eV of the
model on its own test hops, and the rank correlation of the predicted and the calculated
barriers. A hop whose band did not converge is left out of the gate and listed.

Usage
-----
    python benchmarks/prepare_film_phases.py        # structures, hops, jobs
    # the barriers, in WSL, for every job of examples/sei_phases/jobs.json:
    #   python3 benchmarks/vasp_neb.py examples/sei_phases/jobs.json LiF_0 --np 20
    python benchmarks/run_film_phases.py --collect  # copies the barriers into the repository
    python benchmarks/run_film_phases.py            # the prediction, the comparison, the table
    python benchmarks/run_film_phases.py --report   # rebuild the table from the stored result
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

EXAMPLES = os.path.join(ROOT, "examples", "sei_phases")
RESULTS = os.path.join(HERE, "results", "film_phases")
CACHE = os.path.join(HERE, "cache", "film_phases")
BARRIERS = os.path.join(EXAMPLES, "barriers.json")
FOLDS = 10
TREES = 300
SEED = 0
#: the gate
INSIDE_Z, INSIDE_RMS, OUTSIDE_Z, OUTSIDE_RMS = 2.0, 1.5, 3.0, 2.0
#: the mean absolute error of the forest on the held-out hops of nebDFT2k, from item BT7
OWN_MAE = 0.212


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


# --------------------------------------------------------------------------- #
# The new hops
# --------------------------------------------------------------------------- #
def phases(path: str = os.path.join(EXAMPLES, "phases.json")) -> Dict[str, dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def hop_names(ph: Dict[str, dict]) -> List[str]:
    """The job name of every hop, in the order of the hop set: ``<phase>_<number of the hop>``."""
    return [f"{name}_{k}" for name, p in ph.items() for k in range(len(p["hops"]))]


def new_hopset(ph: Dict[str, dict]):
    """The hops of the phases as a HopSet, with an oxidation state for every atom."""
    from ase import Atoms
    from cmfqsar.hops import Hop, HopSet
    from cmfqsar.periodic import oxidation_states

    structures, names, hops = [], [], []
    for k, (name, p) in enumerate(ph.items()):
        a = Atoms(symbols=p["symbols"], positions=np.asarray(p["positions"], float),
                  cell=np.asarray(p["cell"], float), pbc=True)
        ox = oxidation_states(list(p["symbols"]))
        a.set_array("oxi_states", np.array([float(ox[s]) for s in p["symbols"]]))
        structures.append(a)
        names.append(f"{p['id']} {p['formula']}")
        cell, pos = np.asarray(p["cell"], float), np.asarray(p["positions"], float)
        for i, h in enumerate(p["hops"]):
            off = np.asarray(h["offset"], int)
            shift = off @ cell
            hop = Hop(k, int(h["a"]), int(h["b"]), tuple(int(x) for x in off),
                      start=pos[h["a"]].copy(), vector=pos[h["b"]] + shift - pos[h["a"]],
                      shift=shift, y=0.0)
            hop.name = f"{name}_{i}"
            hops.append(hop)
    return HopSet(structures, names, hops, "Li")


# --------------------------------------------------------------------------- #
# The model and its calibration
# --------------------------------------------------------------------------- #
def training(say=log):
    """The training hops: the HopSet, the field set, the rows, the barriers, the bond-valence
    barriers of the collection and the structure of each hop."""
    import run_nebdft as N
    from run_hops import fieldset_for
    from cmfqsar.localenv import local_features

    hs, doc, bvse, split = N.load()
    fs = fieldset_for(hs, "file")
    t = hs.targets()
    path = os.path.join(CACHE, "rows.npz")
    n = len(t.y)
    X = None
    if os.path.isfile(path):
        with np.load(path) as z:
            if int(z["n"]) == n:
                X = z["X"]
    if X is None:
        t0 = time.time()
        crystals = hs.crystals(fs)
        envs = hs.environments(crystals, rows=t.atom, rho=N.RHO, r_max=N.R_MAX)
        X = local_features(envs)
        os.makedirs(CACHE, exist_ok=True)
        np.savez_compressed(path, n=n, X=X)
        say(f"  rows of the training hops in {time.time() - t0:.0f} s")
    return {"hs": hs, "fs": fs, "X": X, "y": np.asarray(t.y, float),
            "bvse": bvse[np.asarray(t.atom, int)], "groups": np.asarray(t.molecule, int)}


def new_rows(ph, fs):
    """The rows of the hops of the phases, and their bond-valence barriers."""
    import run_nebdft as N
    from cmfqsar.hops import bvse_barriers
    from cmfqsar.localenv import local_features

    ns = new_hopset(ph)
    crystals = ns.crystals(fs)
    t = ns.targets()
    envs = ns.environments(crystals, rows=t.atom, rho=N.RHO, r_max=N.R_MAX)
    X = local_features(envs)
    bvse_barriers(ns, grid_percolation=False, spread=False)
    b = np.array([ns.hops[int(r)].y for r in t.atom], float)
    return X, b, [ns.hops[int(r)].name for r in t.atom]


def forest(X, y, seed: int = SEED):
    from sklearn.ensemble import RandomForestRegressor
    return RandomForestRegressor(n_estimators=TREES, n_jobs=-1, random_state=seed).fit(X, y)


def spread(model, X) -> Tuple[np.ndarray, np.ndarray]:
    trees = np.array([t.predict(X) for t in model.estimators_])
    return trees.mean(axis=0), np.maximum(trees.std(axis=0), 1e-6)


def folds_of(groups: np.ndarray, k: int, rng) -> List[np.ndarray]:
    """Folds that hold out whole groups."""
    ids = rng.permutation(np.unique(groups))
    parts = np.array_split(ids, k)
    return [np.flatnonzero(np.isin(groups, p)) for p in parts]


def calibrate(X, y, groups, k: int = FOLDS, say=log) -> dict:
    """Out-of-fold predictions and spreads of the forest, and the factor that makes the root
    mean square of the z values one."""
    rng = np.random.default_rng(SEED)
    n = len(y)
    mean, sd = np.full(n, np.nan), np.full(n, np.nan)
    for i, te in enumerate(folds_of(groups, k, rng)):
        tr = np.setdiff1d(np.arange(n), te)
        mean[te], sd[te] = spread(forest(X[tr], y[tr]), X[te])
        say(f"    fold {i + 1} of {k}")
    z = (mean - y) / sd
    factor = float(np.sqrt(np.mean(z ** 2)))
    err = mean - y
    zc = err / (sd * factor)
    return {"factor": factor, "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "inside_1sd": float(np.mean(np.abs(zc) <= 1)),
            "inside_2sd": float(np.mean(np.abs(zc) <= 2)),
            "mean_sd_calibrated": float(np.mean(sd * factor))}


def predict(say=log) -> dict:
    """The prediction of the barriers of the film hops by two arms, with their calibration."""
    t0 = time.time()
    tr = training(say)
    ph = phases()
    Xn, bn, names = new_rows(ph, tr["fs"])
    say(f"  {len(names)} hops of {len(ph)} phases, rows {Xn.shape}")
    out = {"hops": names, "bvse_barrier_here": bn.tolist(), "arms": {}, "n_train": len(tr["y"]),
           "structures_train": int(len(np.unique(tr["groups"])))}
    arms = {"fields": (tr["X"], Xn),
            "fields with bond-valence barrier": (np.hstack([tr["X"], tr["bvse"][:, None]]),
                                                 np.hstack([Xn, bn[:, None]]))}
    for arm, (Xt, Xp) in arms.items():
        say(f"  arm {arm}: calibration")
        cal = calibrate(Xt, tr["y"], tr["groups"], say=say)
        m, s = spread(forest(Xt, tr["y"]), Xp)
        out["arms"][arm] = dict(cal, predicted=m.tolist(), sd=(s * cal["factor"]).tolist(),
                                sd_raw=s.tolist())
    out["seconds"] = round(time.time() - t0, 1)
    return out


# --------------------------------------------------------------------------- #
# The comparison with the calculation
# --------------------------------------------------------------------------- #
def answer(z: np.ndarray) -> str:
    """The three answers of the gate for the z values of the hops that have a barrier."""
    z = np.asarray(z, float)
    if z.size == 0:
        return "no barrier"
    rms = float(np.sqrt(np.mean(z ** 2)))
    if np.max(np.abs(z)) > OUTSIDE_Z or rms > OUTSIDE_RMS:
        return "outside the domain"
    if np.max(np.abs(z)) <= INSIDE_Z and rms <= INSIDE_RMS:
        return "inside the domain"
    return "not decided"


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).correlation)


def converged(job: dict) -> bool:
    """Whether the two end states and the band of a job reached their force criteria."""
    return bool(job.get("initial", {}).get("converged") and job.get("final", {}).get("converged")
                and job.get("band", {}).get("converged"))


def compare(pred: dict, barriers: Dict[str, dict]) -> dict:
    """z values, errors and the gate, for every arm."""
    names = pred["hops"]
    have = [i for i, n in enumerate(names) if n in barriers and converged(barriers[n])
            and barriers[n].get("barrier") is not None]
    out = {"hops": names, "used": [names[i] for i in have],
           "left_out": [n for n in names if n not in [names[i] for i in have]], "arms": {}}
    ref = np.array([barriers[names[i]]["barrier"] for i in have], float)
    out["reference"] = {n: barriers[n].get("barrier") for n in names if n in barriers}
    for arm, a in pred["arms"].items():
        p = np.array([a["predicted"][i] for i in have], float)
        s = np.array([a["sd"][i] for i in have], float)
        z = (ref - p) / s
        out["arms"][arm] = {"z": z.tolist(), "error": (ref - p).tolist(),
                            "mae": float(np.mean(np.abs(ref - p))) if len(have) else float("nan"),
                            "z_rms": float(np.sqrt(np.mean(z ** 2))) if len(have) else float("nan"),
                            "z_max": float(np.max(np.abs(z))) if len(have) else float("nan"),
                            "rank": rank_correlation(p, ref), "answer": answer(z)}
    return out


def collect(root: str = "~/work/interphase") -> int:
    """Copy the results of the VASP runs from WSL into ``examples/sei_phases/barriers.json``."""
    code = ("import json,glob,os;r={};"
            "[r.__setitem__(os.path.basename(os.path.dirname(f)),json.load(open(f))) "
            f"for f in glob.glob(os.path.expanduser('{root}')+'/*/result.json')];"
            "print(json.dumps(r))")
    res = subprocess.run(["wsl", "-e", "python3", "-c", code], capture_output=True, text=True,
                         check=True)
    line = [ln for ln in res.stdout.splitlines() if ln.startswith("{")][-1]
    doc = json.loads(line)
    doc = {k: v for k, v in doc.items() if k in set(hop_names(phases()))}
    os.makedirs(EXAMPLES, exist_ok=True)
    with open(BARRIERS, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
    log(f"{len(doc)} jobs copied to {os.path.relpath(BARRIERS, ROOT)}")
    return len(doc)


# --------------------------------------------------------------------------- #
# The run and the table
# --------------------------------------------------------------------------- #
def run(results: str = RESULTS) -> dict:
    pred = predict()
    barriers = json.load(open(BARRIERS, encoding="utf-8")) if os.path.isfile(BARRIERS) else {}
    out = {"prediction": pred, "comparison": compare(pred, barriers), "barriers": barriers}
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "film_phases.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    return out


def report(results: str = RESULTS) -> str:
    doc = json.load(open(os.path.join(results, "film_phases.json"), encoding="utf-8"))
    pred, comp, bar = doc["prediction"], doc["comparison"], doc["barriers"]
    ph = phases()
    lines = ["# Is the film of a battery inside the domain of the hop model? "
             "(plan item BT13, part b)", "",
             f"The model: a random forest on the field description of a hop, fitted to "
             f"{pred['n_train']} hops of {pred['structures_train']} crystals of nebDFT2k. The "
             "reference: a nudged elastic band with VASP (PBE) for the vacancy hop of lithium "
             "in a supercell of each phase. The deviation is the spread of the trees, multiplied "
             "by the factor that gives the z values of the held-out hops a root mean square of "
             "one.", ""]
    for arm, a in pred["arms"].items():
        lines.append(f"* Arm *{arm}*: factor {a['factor']:.2f}; on the held-out hops of "
                     f"nebDFT2k the mean absolute error is {a['mae']:.3f} eV and "
                     f"{100 * a['inside_2sd']:.0f} % of the barriers lie within 2 deviations.")
    lines += ["", "| Hop | Length (A) | Bond-valence barrier here (eV) | VASP barrier (eV) | "
              "Band converged | Predicted, fields (eV) | Deviation (eV) | z | "
              "Predicted, with bond-valence (eV) | z |", "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    names = pred["hops"]
    f1, f2 = pred["arms"]["fields"], pred["arms"]["fields with bond-valence barrier"]
    for i, n in enumerate(names):
        phase, k = n.rsplit("_", 1)
        b = bar.get(n, {})
        ref = b.get("barrier")
        conv = "yes" if converged(b) else ("no" if b else "not run")
        def z(a):
            return f"{(ref - a['predicted'][i]) / a['sd'][i]:+.2f}" if ref is not None else ""
        lines.append(f"| {phase} hop {int(k) + 1} | {ph[phase]['hops'][int(k)]['length']:.2f} | "
                     f"{pred['bvse_barrier_here'][i]:.2f} | "
                     f"{'' if ref is None else format(ref, '.3f')} | {conv} | "
                     f"{f1['predicted'][i]:.3f} | {f1['sd'][i]:.3f} | {z(f1)} | "
                     f"{f2['predicted'][i]:.3f} | {z(f2)} |")
    lines += ["", "## The gate", "",
              "| Arm | Hops used | Mean absolute error (eV) | Root mean square of z | "
              "Largest |z| | Rank correlation | Answer |", "|---|---:|---:|---:|---:|---:|---|"]
    for arm, a in comp["arms"].items():
        lines.append(f"| {arm} | {len(comp['used'])} | {a['mae']:.3f} | {a['z_rms']:.2f} | "
                     f"{a['z_max']:.2f} | {a['rank']:+.2f} | {a['answer']} |")
    lines += ["", f"Rule: inside the domain if every |z| is at most {INSIDE_Z:g} and the root mean "
              f"square is at most {INSIDE_RMS:g}; outside if any |z| is above {OUTSIDE_Z:g} or "
              f"the root mean square is above {OUTSIDE_RMS:g}; not decided otherwise. The gate "
              "is the arm *fields*. The model's own mean absolute error on held-out hops is "
              f"{OWN_MAE:.3f} eV."]
    if comp["left_out"]:
        lines.append(f"Hops without a converged barrier: {', '.join(comp['left_out'])}.")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("Usage")[0])
    ap.add_argument("--collect", action="store_true", help="copy the VASP results from WSL")
    ap.add_argument("--report", action="store_true", help="only rebuild the table")
    a = ap.parse_args(argv)
    if a.collect:
        collect()
        return 0
    if not a.report:
        run()
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""
A diffusion model steered by a fitted CMF model: plan item ND9.

A pretrained 3D diffusion model (EDM of Hoogeboom et al. 2022, the weights of its authors for
GEOM-Drugs) makes molecules from noise.  Item ND9 steers it, in the late steps of the sampling,
with the gradient of the activity that a fitted CMF model predicts.  The gradient is the one of
``cmfqsar/gradients.py``.  The question of the item is one question: does a molecule made under
this steering have a higher activity than a molecule made without it, when a model that did not
steer it does the judging?

What is steered and what is judged
----------------------------------
The set is the Sutherland series DHFR (361 molecules, named before any run because it is the
series with the best prediction on halves: R² 0.63 for the invariant kernel on a random half,
against 0.2 to 0.5 for the other five series that were looked at, and its molecules have a median
of 41 atoms with hydrogens, which suits the generator).  The molecules are cut into two random
halves, A and B.  The model is the rotation-invariant autocorrelation kernel with the five
physico-chemical fields, a Gaussian process with ridge 0.01, distance range 8 angstrom and width
0.5 angstrom.  This kernel needs no frame, so a generated molecule needs no alignment.

* Steering model: fitted on one half.  Judge: fitted on the other half.  Both directions are
  used (A steers, B judges; B steers, A judges), for three random splits into halves
  (seeds 0, 1 and 2).  So there are six directions.
* In each direction, 12 pairs of molecules are made.  A pair has the same random seed, so the
  steered molecule and the unsteered molecule start from the same noise.  Every molecule has 41
  atoms with hydrogens.
* The steering has two settings, fixed before any run: the scale 1.0 and guidance in the last
  half of the steps (start 0.5).  They were not tuned.  One pair of molecules (the seed 0 on one
  half of DHFR) was made first to check that the code runs and how long it takes; the steering
  model scored the steered molecule 9.77 and the unsteered molecule 8.31.  The judge was not
  fitted for it.

What counts as a molecule
-------------------------
The generator makes atoms and no bonds; the bonds are perceived from the distances and are single
bonds only (``cmfqsar/fielddiffusion.py``).  A generated structure is often in several pieces.
The largest piece is the molecule, as in the upstream code.  A molecule is *counted* if all of
these hold:

* the largest piece has at least 25 atoms (hydrogens included);
* RDKit sanitises it (valences are allowed);
* its synthetic-accessibility score (Ertl and Schuffenhauer 2009) is at most 6.0;
* its fields can be built.

The judge's prediction of the counted molecule is its score.

The gate (pass rule)
--------------------
The item continues only if both parts hold.

* **Gain.**  The mean judge score of the counted steered molecules is higher than that of the
  counted unsteered molecules, and the 95 % bootstrap interval of the difference (5,000 draws over
  the molecules of each arm, separately) is above zero.  This is the interval of rule 4.
* **Validity.**  The share of steered molecules that are counted is at least 0.5 and at most 0.1
  below the share of unsteered molecules that are counted.

If the gate is not met, rule 5 of the development plan applies: the module stays in the program as
a display and research tool, the result is recorded, and nothing else (ND13 included) is built on
it.  The paired difference (over the pairs in which both molecules are counted) is reported too,
but it is not the gate.

What the table shows besides the gate: the score of the steering model for both arms (it shows
that the steering does what it is meant to do, on the model that steers), the mean activity of the
molecules of the judge's half and of its best tenth (for scale), the size and the synthetic
accessibility of the molecules, the share of steps that were guided, and the time.

Limits that are known before the run: the generator was trained for 14 epochs of 3,000 (the
state of the published file); it makes single bonds only, so the fields of a generated molecule
(partial charges, hydrophobicity) are those of a graph without aromatic rings; and the judge was
fitted on 180 molecules of one series, so it extrapolates to molecules of another kind.  A gain is
a gain in the prediction of a model of this series, not a measured activity.

Usage
-----
    python benchmarks/run_fielddiffusion.py --split 0 --threads 8
    python benchmarks/run_fielddiffusion.py --split 1 --threads 8
    python benchmarks/run_fielddiffusion.py --split 2 --threads 8
    python benchmarks/run_fielddiffusion.py --report

The upstream code and the weights must be in ``benchmarks/cache/edm/upstream`` (see
``cmfqsar/fielddiffusion.py``).  A molecule takes about one minute; the three splits can run at
the same time.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from rdkit import Chem, RDLogger                                            # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "fielddiffusion")
UPSTREAM = os.path.join(HERE, "cache", "edm", "upstream")
SERIES = "DHFR"
SPLITS = (0, 1, 2)
PAIRS = 12
N_ATOMS = 41
SCALE = 1.0
START = 0.5
MIN_ATOMS = 25
SA_LIMIT = 6.0
SHARE_MIN = 0.5
SHARE_SLACK = 0.1
DRAWS = 5000
ARMS = ("unsteered", "steered")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def load_series():
    from cmfqsar.dataio import load_dataset
    from cmfqsar.fields import AtomTable, FieldSet, build_fields
    ds = load_dataset(os.path.join(ROOT, "examples", "sutherland", f"{SERIES}.sdf"), subset="all")
    fs = FieldSet.create(alpha=0.5)
    mf = [build_fields(m, fs, n) for m, n in zip(ds.mols, ds.names)]
    return fs, mf, np.asarray(ds.activity, float), AtomTable


def halves(n, split):
    order = np.random.RandomState(int(split)).permutation(n)
    return order[: n // 2], order[n // 2:]


def fit(fs, mf, y, rows, AtomTable):
    from cmfqsar.model import CMFModel
    model = CMFModel(fieldset=fs, method="gp", kernel_source="autocorrelation", ac_d_max=8.0,
                     ac_sigma=0.5, params={"lam": 0.01})
    model.fit(AtomTable.from_molecules([mf[i] for i in rows]), y[rows], cv_folds=0)
    return model


def result_file(split, direction):
    return os.path.join(RESULTS, f"{SERIES}_split{split}_dir{direction}.json")


def one_molecule(gen, FD, steer, judge, seed, steered):
    """Make one molecule and measure it; returns the record."""
    t = time.time()
    pos, types, counts = gen.sample(N_ATOMS, seed=seed, guide=steer if steered else None,
                                    scale=SCALE, start=START)
    piece_pos, piece_types, n_pieces = FD.largest_piece(gen, pos, types)
    mol = FD.sanitized(gen, piece_pos, piece_types) if len(piece_pos) >= MIN_ATOMS else None
    sa = FD.sa_score(mol) if mol is not None else None
    a = steer.score(piece_pos, piece_types) if mol is not None else None
    b = judge.score(piece_pos, piece_types) if mol is not None else None
    counted = bool(mol is not None and sa is not None and sa <= SA_LIMIT and a is not None
                   and b is not None)
    return {"seed": seed, "steered": bool(steered), "pieces": int(n_pieces),
            "piece_atoms": int(len(piece_pos)), "sanitised": mol is not None, "sa": sa,
            "counted": counted, "steering_score": a, "judge_score": b,
            "guided": counts["guided"], "skipped": counts["skipped"],
            "seconds": time.time() - t,
            "smiles": Chem.MolToSmiles(Chem.RemoveHs(mol)) if mol is not None else None,
            "positions": np.round(piece_pos, 4).tolist(), "types": piece_types.tolist()}


def run_split(split, threads):
    import torch
    torch.set_num_threads(int(threads))
    from cmfqsar import fielddiffusion as FD
    os.makedirs(RESULTS, exist_ok=True)
    fs, mf, y, AtomTable = load_series()
    a, b = halves(len(mf), split)
    gen = FD.EDMGenerator(UPSTREAM)
    for direction, (steer_rows, judge_rows) in enumerate(((a, b), (b, a))):
        path = result_file(split, direction)
        out = {"series": SERIES, "split": split, "direction": direction, "pairs": PAIRS,
               "n_atoms": N_ATOMS, "scale": SCALE, "start": START,
               "steer_rows": steer_rows.tolist(), "judge_rows": judge_rows.tolist(),
               "judge_mean": float(y[judge_rows].mean()),
               "judge_top_tenth": float(np.sort(y[judge_rows])[-max(1, len(judge_rows) // 10):].mean()),
               "molecules": []}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                out = json.load(fh)
        done = {(m["seed"], m["steered"]) for m in out["molecules"]}
        steer_model = fit(fs, mf, y, steer_rows, AtomTable)
        judge_model = fit(fs, mf, y, judge_rows, AtomTable)
        steer = FD.ModelGuide(gen, steer_model, fs)
        judge = FD.ModelGuide(gen, judge_model, fs)
        for i in range(PAIRS):
            seed = 10000 * (split + 1) + 100 * direction + i
            for steered in (False, True):
                if (seed, steered) in done:
                    continue
                rec = one_molecule(gen, FD, steer, judge, seed, steered)
                out["molecules"].append(rec)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(out, fh)
                log(f"split {split} direction {direction} seed {seed} "
                    f"{'steered  ' if steered else 'unsteered'}: counted {rec['counted']}, "
                    f"pieces {rec['pieces']}, atoms {rec['piece_atoms']}, SA {rec['sa']}, "
                    f"steering {rec['steering_score']}, judge {rec['judge_score']}, "
                    f"{rec['seconds']:.0f} s")


# ------------------------------------------------------------------------------------- report
def collect():
    runs = []
    for split in SPLITS:
        for direction in (0, 1):
            path = result_file(split, direction)
            if os.path.exists(path):
                with open(path, encoding="utf-8") as fh:
                    runs.append(json.load(fh))
    return runs


def bootstrap_difference(x, y, draws=DRAWS, seed=0):
    """Mean of `x` minus mean of `y`, with a 95 % interval from resampling each separately."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    boot = np.array([x[rng.integers(0, len(x), len(x))].mean()
                     - y[rng.integers(0, len(y), len(y))].mean() for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(x.mean() - y.mean()), "low": float(lo), "high": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def summary(runs):
    mols = [m for r in runs for m in r["molecules"]]
    out = {"runs": len(runs)}
    for arm, steered in zip(ARMS, (False, True)):
        sel = [m for m in mols if m["steered"] == steered]
        cnt = [m for m in sel if m["counted"]]
        out[arm] = {"made": len(sel), "counted": len(cnt),
                    "share": len(cnt) / len(sel) if sel else float("nan"),
                    "judge": [m["judge_score"] for m in cnt],
                    "steering": [m["steering_score"] for m in cnt],
                    "sa": [m["sa"] for m in cnt], "atoms": [m["piece_atoms"] for m in sel],
                    "pieces": [m["pieces"] for m in sel],
                    "guided": [m["guided"] for m in sel], "skipped": [m["skipped"] for m in sel],
                    "seconds": [m["seconds"] for m in sel]}
    pairs = []
    by = {(r["split"], r["direction"], m["seed"], m["steered"]): m
          for r in runs for m in r["molecules"]}
    for (s, d, seed, steered), m in by.items():
        if not steered:
            other = by.get((s, d, seed, True))
            if other and m["counted"] and other["counted"]:
                pairs.append(other["judge_score"] - m["judge_score"])
    out["pairs"] = pairs
    return out


def write_table():
    runs = collect()
    lines = ["# A diffusion model steered by a fitted CMF model (plan item ND9)", "",
             "A pretrained 3D diffusion model (EDM, GEOM-Drugs weights of its authors) makes "
             "molecules. In the last half of its steps the noise it predicts is changed by the "
             "gradient of the activity that a fitted CMF model predicts "
             "(`cmfqsar/fielddiffusion.py`). The steering model is fitted on one half of the "
             f"series {SERIES}. A model fitted on the other half judges the molecules. Every "
             "molecule has 41 atoms with hydrogens. A steered molecule and an unsteered molecule "
             "of a pair start from the same noise. The generator makes single bonds only; a "
             "molecule is the largest piece of the generated structure, and it is counted if it "
             f"has at least {MIN_ATOMS} atoms, RDKit sanitises it and its synthetic-accessibility "
             f"score is at most {SA_LIMIT:g}.", ""]
    if not runs:
        lines.append("No result yet.")
    else:
        s = summary(runs)
        un, st = s["unsteered"], s["steered"]
        judge_mean = np.mean([r["judge_mean"] for r in runs])
        judge_top = np.mean([r["judge_top_tenth"] for r in runs])
        lines += [f"## Result ({len(runs)} directions of {PAIRS} pairs)", "",
                  "Scores are predicted activities (the negative decimal logarithm of a "
                  "concentration). Mean over the counted molecules.", "",
                  "| Arm | Molecules made | Molecules counted | Share counted | Judge score | "
                  "Steering score | Synthetic accessibility | Atoms of the largest piece | "
                  "Pieces | Steps guided | Seconds |", "|---|---:|---:|---:|---:|---:|---:|---:|"
                  "---:|---:|---:|"]
        for arm, d in ((ARMS[0], un), (ARMS[1], st)):
            lines.append(
                f"| {arm} | {d['made']} | {d['counted']} | {100 * d['share']:.0f} % | "
                f"{np.mean(d['judge']):.2f} | {np.mean(d['steering']):.2f} | {np.mean(d['sa']):.2f} | "
                f"{np.mean(d['atoms']):.1f} | {np.mean(d['pieces']):.1f} | "
                f"{np.mean(d['guided']):.0f} of {int(np.mean(np.array(d['guided']) + np.array(d['skipped'])))}"
                f" | {np.mean(d['seconds']):.0f} |")
        lines += ["", f"For scale: the mean activity of the molecules of the judge's half is "
                  f"{judge_mean:.2f}, and that of its best tenth is {judge_top:.2f}.", ""]
        gate = None
        if un["counted"] >= 2 and st["counted"] >= 2:
            gate = bootstrap_difference(st["judge"], un["judge"])
            steer_gain = bootstrap_difference(st["steering"], un["steering"], seed=1)
            lines += ["| Comparison | Difference of the mean score | 95 % interval |", "|---|---:|---:|",
                      f"| steered against unsteered, judge | {gate['mean']:+.3f} | "
                      f"[{gate['low']:+.3f}, {gate['high']:+.3f}] |",
                      f"| steered against unsteered, steering model | {steer_gain['mean']:+.3f} | "
                      f"[{steer_gain['low']:+.3f}, {steer_gain['high']:+.3f}] |"]
            if len(s["pairs"]) >= 2:
                p = np.array(s["pairs"])
                rng = np.random.default_rng(2)
                boot = np.array([p[rng.integers(0, len(p), len(p))].mean() for _ in range(DRAWS)])
                lo, hi = np.percentile(boot, [2.5, 97.5])
                lines.append(f"| paired, judge ({len(p)} pairs with both counted) | {p.mean():+.3f} | "
                             f"[{lo:+.3f}, {hi:+.3f}] |")
            lines.append("")
        lines += ["## The gate", ""]
        if gate is None:
            lines += ["Too few counted molecules to judge.", ""]
        else:
            gain_ok = gate["mean"] > 0 and gate["low"] > 0
            valid_ok = st["share"] >= SHARE_MIN and st["share"] >= un["share"] - SHARE_SLACK
            lines += ["| Part | Value | Rule | Result |", "|---|---:|---|---|",
                      f"| Gain | {gate['mean']:+.3f} [{gate['low']:+.3f}, {gate['high']:+.3f}] | "
                      "interval above zero | " + ("met" if gain_ok else "not met") + " |",
                      f"| Validity | {100 * st['share']:.0f} % counted, unsteered "
                      f"{100 * un['share']:.0f} % | at least 50 % and at most 10 points below "
                      "unsteered | " + ("met" if valid_ok else "not met") + " |", "",
                      f"The gate is {'met' if gain_ok and valid_ok else 'not met'}.", ""]
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "table.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", type=int, default=None, choices=SPLITS)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    if args.split is not None:
        run_split(args.split, args.threads)
    if args.report:
        print(write_table())


if __name__ == "__main__":
    main()

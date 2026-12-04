#!/usr/bin/env python
"""
A flow-matching generator steered by a fitted CMF model: plan item ND13.

ND9 steered a diffusion model (EDM) and did not meet its gate: the gain was +0.073 with a 95 %
interval of -0.757 to +0.835, and the generator made single bonds only.  Item ND13 asks the same
question of a second generator, FlowMol3 (flow matching, trained on GEOM-Drugs by its authors;
``cmfqsar/flowgen.py``).  This generator makes bonds with their orders, so the molecule is a
molecule and not a cloud of atoms, and a sample takes 8 seconds on a GPU.  The question is the
one of ND9: does a molecule made under the steering of a fitted model have a higher activity than
a molecule made without it, when a model that did not steer it does the judging?

The runner must be started in the WSL environment of ``benchmarks/flowmol_env.sh``
(Python 3.10, PyTorch with CUDA, DGL).

Four arms, from the same noise and the same random jumps
--------------------------------------------------------
Every molecule of one seed starts from the same noise and the same random numbers for the jumps
of the atom types and bonds.  The number of nodes comes from the size distribution of the
training set, for that seed (it includes fake atoms that the generator removes at the end).

* ``unsteered``: the plain sample.
* ``steered``: in the last half of the steps (start 0.5) the predicted end point of the positions
  is moved by ``1.0 * (1 - t)`` along the gradient of the activity that the steering model
  predicts for the end point read as a molecule.  Scale and start are the settings of ND9, kept
  fixed; they were not tuned.
* ``latent``: the second mode of the item.  The starting noise is moved four times along the
  gradient of the steering model's prediction, carried back through the 250 steps; each move has
  a root mean square of 0.1 per node (the standard deviation of the prior is 1).  There are five
  samples, the plain one and four moved ones.  The sample with the highest steering score among
  the counted ones is the result of the arm (what a designer would take).  The result of the last
  sample is reported too.  The step was set on one trial pair (seed 10000 of one half of DHFR)
  that ran 0.05, 0.1 and 0.25 and looked at the steering score only; the judge was not fitted
  for it.  The trial showed no step size that keeps the molecule, so 0.1, between the two
  others, was taken without a further search.
* ``latent_random``: the same as ``latent`` with a random direction in the place of the gradient
  (the same step, five samples, the best by the steering score).  It is the control that shows
  how much of the gain of ``latent`` comes from taking the best of five molecules.

The atom types and bonds are jumps, so only the positions are differentiable.  On the trial pair
the molecule changed after the first move at every step size (so the molecule is not a smooth
function of the starting noise), and the code is exact for the positions only.  The runner
counts how often the molecule stays the same (``same_graph``).

What is steered and what is judged
----------------------------------
The set is the Sutherland series DHFR (361 molecules), the series of ND9, with the model of ND9:
a Gaussian process (ridge 0.01) on the rotation-invariant autocorrelation kernel of the five
physico-chemical fields, distance range 8 angstrom, width 0.5 angstrom.  The molecules are cut
into two random halves (seeds 0, 1 and 2), the steering model is fitted on one half and the judge
on the other, in both directions: six directions.  Each direction has 12 seeds (72 seeds in
all), the seeds of ND9.

What counts as a molecule
-------------------------
The generated molecule is the largest piece of the structure.  It is *counted* if it has at least
25 atoms (hydrogens included), RDKit sanitises it (it did so before the piece was taken), its
synthetic-accessibility score (Ertl and Schuffenhauer 2009) is at most 6.0 and its fields can be
built by the steering model and by the judge.  The judge's prediction of the counted molecule is
its score.

The gate (pass rule)
--------------------
The gate of ND9, applied to each steered arm against ``unsteered`` on the same seeds.

* **Gain.**  The mean judge score of the counted molecules of the arm is higher than that of the
  counted unsteered molecules, and the 95 % bootstrap interval of the difference (5,000 draws
  over the molecules of each arm, separately) is above zero.
* **Validity.**  The share of the arm's molecules that are counted is at least 0.5 and at most
  0.1 below the share of the unsteered molecules.

``latent`` has a third part: its gain over ``latent_random`` must also have an interval above
zero.  The cost per counted molecule (seconds of the arm divided by the share counted) is
reported for every arm.  The generators of ND9 and ND13 share one gate; the one that passes at
the lower cost is kept and the other is recorded under rule 5 of the development plan.  If neither
passes, rule 5 applies to both.

Besides the gate the table shows the steering model's own score for each arm (it shows that the
steering does what it is meant to do on the model that steers), the judge's mean activity and
that of its best tenth (for scale), the size and synthetic accessibility of the molecules, and
the figures of ND9 beside those of ND13.

Usage
-----
    python benchmarks/run_flowgen.py --split 0
    python benchmarks/run_flowgen.py --split 1
    python benchmarks/run_flowgen.py --split 2
    python benchmarks/run_flowgen.py --report        # the table, from the stored results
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
sys.path.insert(0, HERE)

from rdkit import Chem, RDLogger                                            # noqa: E402

RDLogger.DisableLog("rdApp.*")

RESULTS = os.path.join(HERE, "results", "flowgen")
SERIES = "DHFR"
SPLITS = (0, 1, 2)
PAIRS = 12
SCALE = 1.0
START = 0.5
ITERATIONS = 4
STEP = 0.1
MIN_ATOMS = 25
SA_LIMIT = 6.0
SHARE_MIN = 0.5
SHARE_SLACK = 0.1
DRAWS = 5000
ARMS = ("unsteered", "steered", "latent", "latent_random")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def result_file(split, direction):
    return os.path.join(RESULTS, f"{SERIES}_split{split}_dir{direction}.json")


def evaluate(sample, steer, judge):
    """Measure one generated sample: the piece, the counted flag, the scores."""
    from cmfqsar import fielddiffusion as FD
    from cmfqsar import flowgen as FG
    rec = {"counted": False, "sa": None, "steering_score": None, "judge_score": None,
           "piece_atoms": 0, "pieces": 0, "smiles": None}
    if sample.mol is None:
        return rec
    piece, n_pieces = FG.largest_piece(sample.mol)
    rec["pieces"] = int(n_pieces)
    rec["piece_atoms"] = int(piece.GetNumAtoms())
    try:
        Chem.SanitizeMol(piece)
    except Exception:                                                      # noqa: BLE001
        return rec
    rec["smiles"] = Chem.MolToSmiles(Chem.RemoveHs(piece))
    if piece.GetNumAtoms() < MIN_ATOMS:
        return rec
    rec["sa"] = FD.sa_score(piece)
    rec["steering_score"] = steer.score(piece)
    rec["judge_score"] = judge.score(piece)
    rec["counted"] = bool(rec["sa"] is not None and rec["sa"] <= SA_LIMIT
                          and rec["steering_score"] is not None and rec["judge_score"] is not None)
    return rec


def best_counted(recs):
    """Index of the counted record with the highest steering score, or None."""
    ok = [i for i, r in enumerate(recs) if r["counted"]]
    return max(ok, key=lambda i: recs[i]["steering_score"]) if ok else None


def random_ascent(gen, seed, n, steer, rng_seed):
    """The control of ``latent``: the same moves of the same size in random directions."""
    torch = gen.torch
    prior = gen.draw_prior(seed, n)
    rng = np.random.RandomState(rng_seed)
    samples = []
    for k in range(ITERATIONS + 1):
        samples.append(gen.sample(seed, n_atoms=n, prior=prior))
        if k == ITERATIONS:
            break
        d = rng.normal(size=(n, 3))
        d -= d.mean(axis=0, keepdims=True)
        d /= np.sqrt(np.mean(np.sum(d * d, axis=1)))
        prior = dict(prior)
        prior["x_0"] = prior["x_0"] + torch.as_tensor(STEP * d, dtype=prior["x_0"].dtype,
                                                      device=prior["x_0"].device)
    return samples


def make_arm(gen, arm, seed, n, steer, judge):
    """One molecule of one arm; returns the record."""
    from cmfqsar import flowgen as FG                                      # noqa: F401
    t = time.time()
    extra = {}
    if arm in ("unsteered", "steered"):
        s = gen.sample(seed, n_atoms=n, guide=steer if arm == "steered" else None,
                       scale=SCALE, start=START)
        rec = evaluate(s, steer, judge)
        extra = {"guided": s.guided, "skipped": s.skipped}
    else:
        if arm == "latent":
            samples = gen.latent_ascent(seed, steer, iterations=ITERATIONS, step=STEP, n_atoms=n)
        else:
            samples = random_ascent(gen, seed, n, steer, rng_seed=seed)
        recs = [evaluate(s, steer, judge) for s in samples]
        pick = best_counted(recs)
        rec = dict(recs[pick if pick is not None else len(recs) - 1])
        last = recs[-1]
        smiles = [r["smiles"] for r in recs]
        extra = {"samples": len(samples), "picked": pick,
                 "steering_scores": [r["steering_score"] for r in recs],
                 "judge_scores": [r["judge_score"] for r in recs],
                 "counted_each": [r["counted"] for r in recs],
                 "last_counted": last["counted"], "last_judge_score": last["judge_score"],
                 "last_steering_score": last["steering_score"],
                 "same_graph": [bool(smiles[0] is not None and sm == smiles[0]) for sm in smiles[1:]]}
    rec.update({"seed": seed, "arm": arm, "seconds": time.time() - t, "nodes": n})
    rec.update(extra)
    return rec


def run_split(split):
    from run_fielddiffusion import fit, halves, load_series
    from cmfqsar import flowgen as FG
    os.makedirs(RESULTS, exist_ok=True)
    fs, mf, y, AtomTable = load_series()
    a, b = halves(len(mf), split)
    gen = FG.FlowMolGenerator()
    for direction, (steer_rows, judge_rows) in enumerate(((a, b), (b, a))):
        path = result_file(split, direction)
        out = {"series": SERIES, "split": split, "direction": direction, "pairs": PAIRS,
               "scale": SCALE, "start": START, "iterations": ITERATIONS, "step": STEP,
               "steer_rows": steer_rows.tolist(), "judge_rows": judge_rows.tolist(),
               "judge_mean": float(y[judge_rows].mean()),
               "judge_top_tenth": float(np.sort(y[judge_rows])[-max(1, len(judge_rows) // 10):].mean()),
               "molecules": []}
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                out = json.load(fh)
        done = {(m["seed"], m["arm"]) for m in out["molecules"]}
        steer = FG.FlowModelGuide(fit(fs, mf, y, steer_rows, AtomTable), fs)
        judge = FG.FlowModelGuide(fit(fs, mf, y, judge_rows, AtomTable), fs)
        for i in range(PAIRS):
            seed = 10000 * (split + 1) + 100 * direction + i
            n = gen.draw_size(seed)
            for arm in ARMS:
                if (seed, arm) in done:
                    continue
                rec = make_arm(gen, arm, seed, n, steer, judge)
                out["molecules"].append(rec)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(out, fh)
                log(f"split {split} direction {direction} seed {seed} {arm:13s}: counted "
                    f"{rec['counted']}, atoms {rec['piece_atoms']}, SA {rec['sa']}, steering "
                    f"{rec['steering_score']}, judge {rec['judge_score']}, {rec['seconds']:.0f} s")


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
    return {"mean": float(x.mean() - y.mean()), "low": float(lo), "high": float(hi)}


def arm_summary(runs, arm):
    mols = [m for r in runs for m in r["molecules"] if m["arm"] == arm]
    cnt = [m for m in mols if m["counted"]]
    share = len(cnt) / len(mols) if mols else float("nan")
    seconds = float(np.mean([m["seconds"] for m in mols])) if mols else float("nan")
    return {"made": len(mols), "counted": len(cnt), "share": share,
            "judge": [m["judge_score"] for m in cnt], "steering": [m["steering_score"] for m in cnt],
            "sa": [m["sa"] for m in cnt], "atoms": [m["piece_atoms"] for m in mols],
            "seconds": seconds,
            "per_counted": seconds / share if share and share > 0 else float("nan"),
            "same": [s for m in mols for s in m.get("same_graph", [])]}


def gate_rows(s, arm, base="unsteered"):
    """The gate parts of one arm against `base`: list of (part, value text, rule, met)."""
    un, st = s[base], s[arm]
    if un["counted"] < 2 or st["counted"] < 2:
        return None
    gain = bootstrap_difference(st["judge"], un["judge"])
    rows = [("Gain over unsteered", f"{gain['mean']:+.3f} [{gain['low']:+.3f}, {gain['high']:+.3f}]",
             "interval above zero", gain["low"] > 0),
            ("Validity", f"{100 * st['share']:.0f} % counted, unsteered {100 * un['share']:.0f} %",
             "at least 50 % and at most 10 points below unsteered",
             st["share"] >= SHARE_MIN and st["share"] >= un["share"] - SHARE_SLACK)]
    if arm == "latent" and s["latent_random"]["counted"] >= 2:
        g2 = bootstrap_difference(st["judge"], s["latent_random"]["judge"], seed=3)
        rows.append(("Gain over the random-direction control",
                     f"{g2['mean']:+.3f} [{g2['low']:+.3f}, {g2['high']:+.3f}]",
                     "interval above zero", g2["low"] > 0))
    return rows


def edm_figures():
    """The figures of ND9 (the file of results of that item), or None."""
    try:
        import run_fielddiffusion as RF
        runs = RF.collect()
        if not runs:
            return None
        s = RF.summary(runs)
        gate = RF.bootstrap_difference(s["steered"]["judge"], s["unsteered"]["judge"])
        return {"made": s["steered"]["made"], "share_st": s["steered"]["share"],
                "share_un": s["unsteered"]["share"], "gain": gate,
                "seconds_un": float(np.mean(s["unsteered"]["seconds"])),
                "seconds_st": float(np.mean(s["steered"]["seconds"]))}
    except Exception:                                                      # noqa: BLE001
        return None


def write_table():
    runs = collect()
    lines = ["# A flow-matching generator steered by a fitted CMF model (plan item ND13)", "",
             "FlowMol3 (flow matching; GEOM-Drugs weights of its authors) makes molecules with "
             "bonds and their orders. A fitted CMF model steers it, in two ways: it moves the "
             "predicted end point in the last half of the steps (`steered`), or it moves the "
             "starting noise along the gradient, carried back through the steps (`latent`). "
             "`latent_random` is the control of `latent` with random directions. A model fitted "
             f"on the other half of the series {SERIES} judges the molecules. A molecule is "
             f"counted if its largest piece has at least {MIN_ATOMS} atoms, its "
             f"synthetic-accessibility score is at most {SA_LIMIT:g} and its fields can be built.", ""]
    if not runs:
        lines.append("No result yet.")
    else:
        s = {arm: arm_summary(runs, arm) for arm in ARMS}
        judge_mean = np.mean([r["judge_mean"] for r in runs])
        judge_top = np.mean([r["judge_top_tenth"] for r in runs])
        lines += [f"## Result ({len(runs)} directions of {PAIRS} seeds)", "",
                  "Scores are predicted activities (the negative decimal logarithm of a "
                  "concentration). Mean over the counted molecules.", "",
                  "| Arm | Molecules made | Molecules counted | Share counted | Judge score | "
                  "Steering score | Synthetic accessibility | Atoms of the largest piece | "
                  "Seconds per molecule | Seconds per counted molecule |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            d = s[arm]
            if not d["counted"]:
                lines.append(f"| {arm} | {d['made']} | 0 | 0 % | | | | | {d['seconds']:.0f} | |")
                continue
            lines.append(f"| {arm} | {d['made']} | {d['counted']} | {100 * d['share']:.0f} % | "
                         f"{np.mean(d['judge']):.2f} | {np.mean(d['steering']):.2f} | "
                         f"{np.mean(d['sa']):.2f} | {np.mean(d['atoms']):.1f} | {d['seconds']:.0f} | "
                         f"{d['per_counted']:.0f} |")
        lines += ["", f"For scale: the mean activity of the molecules of the judge's half is "
                  f"{judge_mean:.2f}, and that of its best tenth is {judge_top:.2f}.", ""]
        same = s["latent"]["same"]
        if same:
            lines += [f"In the `latent` arm the molecule stayed the same after a move in "
                      f"{100 * np.mean(same):.0f} % of {len(same)} moves; the molecule is not a "
                      "smooth function of the starting noise.", ""]
        lines += ["## The gate", "", "Each arm against `unsteered` on the same seeds.", ""]
        verdict = {}
        for arm in ("steered", "latent"):
            rows = gate_rows(s, arm)
            lines += [f"### {arm}", ""]
            if rows is None:
                lines += ["Too few counted molecules to judge.", ""]
                continue
            lines += ["| Part | Value | Rule | Result |", "|---|---:|---|---|"]
            for part, val, rule, ok in rows:
                lines.append(f"| {part} | {val} | {rule} | {'met' if ok else 'not met'} |")
            verdict[arm] = all(ok for *_, ok in rows)
            lines += ["", f"The gate is {'met' if verdict[arm] else 'not met'} for `{arm}`.", ""]
        if s["latent"]["counted"] >= 2 and s["latent_random"]["counted"] >= 2:
            lines += ["The result of the last sample of `latent`, with no choice by the steering "
                      "score:", ""]
            lastj = [m["last_judge_score"] for r in runs for m in r["molecules"]
                     if m["arm"] == "latent" and m.get("last_counted")]
            if len(lastj) >= 2 and s["unsteered"]["counted"] >= 2:
                d = bootstrap_difference(lastj, s["unsteered"]["judge"], seed=4)
                lines += [f"{d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}] against unsteered "
                          f"({len(lastj)} counted molecules).", ""]
        edm = edm_figures()
        if edm:
            g = edm["gain"]
            lines += ["## The generator of ND9 for comparison", "",
                      f"EDM, same series and seeds: gain {g['mean']:+.3f} [{g['low']:+.3f}, "
                      f"{g['high']:+.3f}], {100 * edm['share_st']:.0f} % of the steered and "
                      f"{100 * edm['share_un']:.0f} % of the unsteered molecules counted, "
                      f"{edm['seconds_un']:.0f} and {edm['seconds_st']:.0f} seconds per molecule.", ""]
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "table.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--split", type=int, default=None, choices=SPLITS)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    if args.split is not None:
        run_split(args.split)
    if args.report:
        print(write_table())


if __name__ == "__main__":
    main()

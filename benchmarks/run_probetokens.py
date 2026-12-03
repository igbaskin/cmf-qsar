#!/usr/bin/env python
"""
Learned probe tokens: plan item ND4c.

The Nystroem construction of item B6 describes a molecule by its fields at a set of landmarks.
A landmark can be a Gaussian in the frame of the superposition.  Such a landmark is a *probe*:
the response of a molecule at a probe is the overlap of its field with the Gaussian of the
probe.  The atoms of a molecule attend to the probes, with the overlap as the attention score,
and a linear readout (a ridge regression) reads the responses.  Item ND4c lets the training
move the probes and change their widths.  The probes are then learned tokens, and adding a
second layer gives a small set transformer.  The co-field survives in the first layer
(``cmfqsar/probetokens.py``; the module has the details).

The question of the item is one question: does moving the probes improve the model, on the same
sets and splits, compared with the same probes left where they start?

The sets and the splits are those of ND14a and ND4b: COMPAS-1D (8,678 polybenzenoid
hydrocarbons, the HOMO-LUMO gap, five seeds) and the eight Sutherland series (ten seeds each);
random 70 % training, 15 % validation, 15 % test.  The attenuations, the field weights, the
normalisation and the start of the ridge are those that the grid search of ND1 chose for the
split; they are not trained, except the ridge.  The fields are all the fields of the set,
including the ring fields of COMPAS-1D, with the amplitudes of the force field and the rules
(no network is used).  The objective, the quasi-Newton method (L-BFGS-B, 30 iterations, first
step 0.3, at most 40 evaluations), the five folds inside the training part and the early stopping
on the validation rows are those of ND14a.

Settings fixed before any run
-----------------------------
* The number of probes is the number of landmark molecules of ND14a divided by the number of
  fields, rounded: 111 on COMPAS-1D (9 fields, about 1,000 columns in all) and, on a Sutherland
  series, the number of training molecules divided by 5 (51 on DHFR).  Every field has a column
  for every probe, so the models have about as many columns as the landmark molecules of ND14a.
* The probes start on atoms of randomly chosen training molecules, each with the width factor of
  its atom (the seed of the split decides).
* A centre may move 3 angstrom from its start; the logarithm of a width factor may change by
  1.5 either way.
* The second layer has 32 hidden units; its weights start with the standard deviation
  0.1 / sqrt(columns).
No setting was tuned on any data.  One trial of the module on DHFR split 0 (50 probes, one
layer) checked that the code runs and how long it takes.  Its test scores were seen: R² 0.632 with
trained probes and 0.648 with fixed probes.  No setting was changed after it.

The models
----------
    fixed probes          the probes stay where they start; only the ridge is trained
    trained probes        centres, widths and ridge are trained; the model of the gate
    trained probes, two layers   as above, with the second layer
    ND14a: fixed amplitudes      rows copied from the result files of ND14a: the same sets,
                                 splits and test molecules, with landmark molecules
    ND14a: one amplitude per atom   (same)

The comparisons, fixed before any measured run
-----------------------------------------------
Paired differences of the absolute error on the same test molecules, with a 95 % bootstrap
interval (2,000 draws over the molecules; a molecule in the test part of several seeds counts
once).  A negative difference means that the first model has the smaller error.

    1  trained probes against fixed probes          the gate of the item
    2  trained probes against ND14a: one amplitude per atom
    3  trained probes against ND14a: fixed amplitudes
    4  fixed probes against ND14a: fixed amplitudes     does a set of probes replace the
                                                        landmark molecules?
    5  two layers against trained probes
    6  two layers against ND14a: one amplitude per atom

The gate (pass rule).  The item continues only if comparison 1 is negative with an interval that
excludes zero on COMPAS-1D and on DHFR.  DHFR is named before any run because it is the largest
Sutherland series (397 molecules) and it is the gate series of ND14a and ND4b.  The other seven
series are reported too.  If the gate is not met, rule 5 of the development plan applies: the
module stays in the program, the result is recorded, and nothing else is built on it.  If the gate
is met, the report says in addition whether the trained probes also beat ND14a (comparison 2);
a gate that is met with no gain over ND14a means that the learned probes help, but that the
learned amplitudes of ND14a remain the better way to spend the training.  The two layers are not
part of the gate.  They are a lead for a later item only if comparison 5 and comparison 6 are both
negative with intervals that exclude zero on both gate sets.

What the table shows besides the gate: how far the centres moved and how much the widths changed
(a reading, not a gate), and how the training changed the criterion.

Usage
-----
    python benchmarks/run_probetokens.py --stage train       # needs PyTorch; CPU is enough
    python benchmarks/run_probetokens.py --report

The stage ``train`` needs the result files of ND14a under ``benchmarks/results/amplitudes/``, the
graphs of its stage ``pack`` and the files of ND1.  A COMPAS-1D split takes about half an hour.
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

from cmfqsar import probetokens as PT                                       # noqa: E402

import run_amplitudes as RA                                                 # noqa: E402
import run_learnable as RL                                                  # noqa: E402

RESULTS = os.path.join(HERE, "results", "probetokens")
SUTHERLAND = RL.SUTHERLAND
SETS = RL.SETS
SEEDS = dict(RL.SEEDS)
GATE_SERIES = RA.GATE_SERIES
FOLDS = RL.FOLDS
STEPS = 30
FIRST_STEP = 0.3

FIXED = "ND14a: fixed amplitudes"
ND14A = "ND14a: one amplitude per atom"
FIXED_PROBES = "fixed probes"
PROBES = "trained probes"
DEEP = "trained probes, two layers"
#: label -> (depth, whether the probes are trained)
MODELS = {FIXED_PROBES: (1, False), PROBES: (1, True), DEEP: (2, True)}
PAIRS = (
    (1, PROBES, FIXED_PROBES, "the gate of the item"),
    (2, PROBES, ND14A, "against the learned amplitudes of ND14a"),
    (3, PROBES, FIXED, "against the fixed amplitudes with landmark molecules"),
    (4, FIXED_PROBES, FIXED, "does a set of probes replace the landmark molecules?"),
    (5, DEEP, PROBES, "the second layer"),
    (6, DEEP, ND14A, "the second layer against ND14a"),
)
ROWS = (FIXED, ND14A, FIXED_PROBES, PROBES, DEEP)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def probes_of(name, n_fields, n_landmarks):
    """The number of probes: about as many columns as ND14a has landmark molecules."""
    return max(1, int(round(n_landmarks / n_fields)))


def result_file(name, seed):
    return os.path.join(RESULTS, f"{name}_{seed}.json")


def record(res):
    at = int(np.argmin([h["valid_rmse"] for h in res.history]))
    cvs = [h["cv"] for h in res.history]
    moves = res.moves()
    return {**res.settings(), "select": "valid", "cv_start": float(res.start["cv"]),
            "cv_lowest": float(min(cvs)), "cv_kept": float(cvs[at]), "kept_evaluation": at,
            "valid_rmse_start": float(res.start["valid_rmse"]),
            "valid_rmse": float(res.history[at]["valid_rmse"]),
            "evaluations": int(res.evaluations), "weights": int(res.start["weights"]),
            "move_over_1": float(np.mean(moves > 1.0)), "stop": str(res.start.get("stop", "")),
            "seconds": float(res.seconds)}


def train_stage(sets=SETS, seeds=None, force=False, models=None, verbose=False):
    os.makedirs(RESULTS, exist_ok=True)
    for name in sets:
        graph = None
        for seed in (seeds if seeds is not None else SEEDS[name]):
            path = result_file(name, seed)
            out = None
            if os.path.exists(path) and not force:
                with open(path, encoding="utf-8") as fh:
                    out = json.load(fh)
            wanted = [m for m in (models or MODELS) if out is None or m not in out["models"]]
            if not wanted:
                continue
            if graph is None:
                graph, y, molecules = RA.load_graph(name)
                _packed, _y, _molecules, groups = RL.load_atoms(name)
            split = RL.nd1_split(name, seed, molecules)["split"]
            land = RL.landmarks_of(name, seed, split["train"])
            start = RL.start_of(name, seed, groups, len(split["train"]))
            count = probes_of(name, len(graph["names"]), len(land))
            if out is None:
                out = {"set": name, "seed": seed, "n": len(y), "n_train": len(split["train"]),
                       "n_valid": len(split["valid"]), "n_test": len(split["test"]),
                       "test": split["test"].tolist(), "fields": graph["names"],
                       "probes": count, "landmarks": int(len(land)),
                       "start": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                 for k, v in start.items()}, "models": {}, "trained": {}}
            for label in wanted:
                depth, learn = MODELS[label]
                res = PT.train(graph, y, split["train"], split["valid"], probes=count,
                               alpha=start["alpha"], h=start["h"], lam=start["lam"],
                               normalize=start["normalize"], depth=depth, learn_probes=learn,
                               steps=STEPS, folds=FOLDS, seed=seed, predict=split["test"],
                               first_step=FIRST_STEP, log=log if verbose else None)
                out["models"][label] = RL.scores(y, res.pred, split["test"])
                out["trained"][label] = record(res)
                log(f"    {name} seed {seed}: {label}: test R2 {out['models'][label]['r2']:+.3f}, "
                    f"MAE {out['models'][label]['mae']:.4f}, {res.evaluations} evaluations, "
                    f"{res.seconds:.0f} s, centres moved {res.moves().mean():.2f} A")
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(out, fh)
            log(f"  {name} seed {seed} done")


# ------------------------------------------------------------------------------------- the report
def collect(name):
    """One record per seed: the rows of this item and the rows of ND14a for the same test
    molecules."""
    runs = []
    for seed in SEEDS[name]:
        path = result_file(name, seed)
        if not os.path.exists(path) or not os.path.exists(RA.result_file(name, seed)):
            continue
        with open(path, encoding="utf-8") as fh:
            r = json.load(fh)
        if not all(k in r["models"] for k in MODELS):
            continue
        with open(RA.result_file(name, seed), encoding="utf-8") as fh:
            nd14 = json.load(fh)
        if nd14["test"] != r["test"]:
            raise SystemExit(f"{name} seed {seed}: the test rows differ from those of ND14a")
        for mine, theirs in ((FIXED, RA.FIXED), (ND14A, RA.NEIGHBOURS)):
            r["models"][mine] = nd14["models"][theirs]
            r["trained"][mine] = nd14["trained"][theirs]
        runs.append(r)
    return runs


def _changes(runs, keys):
    lines = ["| Model | Numbers trained | Criterion at the start | Criterion of the kept model "
             "| Validation RMSE at the start | Validation RMSE of the kept model | Share of "
             "the trainings in which early stopping kept the start | Evaluations | Seconds |",
             "|---|" + "---:|" * 8]
    for key in keys:
        tr = [r["trained"][key] for r in runs]
        kept = np.mean([x["kept_evaluation"] == 0 for x in tr])
        lines.append(
            f"| {key} | {tr[0]['weights']} | {np.mean([x['cv_start'] for x in tr]):.4f} | "
            f"{np.mean([x['cv_kept'] for x in tr]):.4f} | "
            f"{np.mean([x['valid_rmse_start'] for x in tr]):.4f} | "
            f"{np.mean([x['valid_rmse'] for x in tr]):.4f} | {100 * kept:.0f} % | "
            f"{np.mean([x['evaluations'] for x in tr]):.0f} | "
            f"{np.mean([x['seconds'] for x in tr]):.0f} |")
    return lines


def _movement(runs):
    keys = (PROBES, DEEP)
    lines = ["| Model | Mean move of a centre, angstrom | Largest move, angstrom | Share of the "
             "centres that moved more than 1 angstrom | Smallest width factor | Largest width "
             "factor |", "|---|---:|---:|---:|---:|---:|"]
    for key in keys:
        tr = [r["trained"][key] for r in runs]
        lines.append(
            f"| {key} | {np.mean([x['move_mean'] for x in tr]):.2f} | "
            f"{np.max([x['move_max'] for x in tr]):.2f} | "
            f"{100 * np.mean([x['move_over_1'] for x in tr]):.0f} % | "
            f"{np.min([x['width_low'] for x in tr]):.2f} | "
            f"{np.max([x['width_high'] for x in tr]):.2f} |")
    return lines


def write_table():
    """The table of plan item ND4c, from the result files; returns the path."""
    lines = ["# Learned probe tokens (plan item ND4c)", "",
             "A probe is a Gaussian in the frame of the superposition. The response of a molecule "
             "at a probe is the overlap of its field with the Gaussian. A ridge regression reads "
             "the responses of all fields at all probes. Here the training moves the probes and "
             "changes their widths (`cmfqsar/probetokens.py`). The question is whether moving the "
             "probes improves the model compared with the same probes left where they start. The "
             "number of probes is chosen so that the model has about as many columns as ND14a "
             "has landmark molecules. The sets, the splits, the attenuations and the objective are "
             "those of ND14a. Every score is on the test rows. The rows of ND14a are copied from "
             "its result files for the same test rows.", ""]
    compas = collect("compas-1D")
    if compas:
        k = len(compas)
        lines += [f"## COMPAS-1D ({compas[0]['n']} molecules, {k} seeds, "
                  f"{compas[0]['probes']} probes in each of {len(compas[0]['fields'])} fields)",
                  "", "The gap between the highest occupied and the lowest unoccupied orbital, in "
                  "eV. Mean ± standard deviation over the seeds.", "",
                  "| Model | Test R² | Mean absolute error, eV |", "|---|---:|---:|"]
        for key in ROWS:
            lines.append(f"| {key} | {RL._pm(compas, key)} | {RL._pm(compas, key, 'mae')} |")
        lines += ["", "### Paired differences on COMPAS-1D", "",
                  "Difference of the absolute error on the same test molecules, in eV, with a "
                  "95 % bootstrap interval. A negative value means that the first model has the "
                  "smaller error.", "", "| Number | Comparison | Difference, eV |",
                  "|---:|---|---:|"]
        for num, a, b, _what in PAIRS:
            lines.append(f"| {num} | {a} against {b} | {RL._pair(RL.paired(compas, a, b), 4)} |")
        lines += ["", "### What the training changed on COMPAS-1D", "",
                  "The criterion is the out-of-fold squared error inside the training part, "
                  "divided by the variance of the activity. The validation error is in eV.",
                  ""] + _changes(compas, ROWS)
        lines += ["", "How far the training moved the probes (all fields share the probes):",
                  ""] + _movement(compas) + [""]
    series = {s: collect(s) for s in SUTHERLAND}
    series = {s: r for s, r in series.items() if r}
    if series:
        keys = list(ROWS)
        lines += [f"## The Sutherland series ({len(series)} series, "
                  f"{len(next(iter(series.values())))} seeds each)", "",
                  "Every training molecule is a landmark in ND14a. The number of probes is the "
                  "number of training molecules divided by 5, in each of the 5 fields. Test R², "
                  "mean over the seeds. The column before the last is the mean over the series. "
                  "The last column is the median over all splits of all series. The series of the "
                  f"gate is {GATE_SERIES}, named before any run.", "",
                  "| Model | " + " | ".join(series) + " | Mean over the series | Median over "
                  "all splits |", "|---|" + "---:|" * (len(series) + 2)]
        for key in keys:
            vals = [np.mean([r["models"][key]["r2"] for r in runs]) for runs in series.values()]
            every = [r["models"][key]["r2"] for runs in series.values() for r in runs]
            lines.append(f"| {key} | " + " | ".join(f"{v:+.3f}" for v in vals)
                         + f" | {np.mean(vals):+.3f} | {np.median(every):+.3f} |")
        lines += ["", "### Paired differences on the Sutherland series", "",
                  "Difference of the absolute error on the same test molecules, in units of the "
                  "activity (the negative decimal logarithm of a concentration), with a 95 % "
                  "bootstrap interval. A negative value means that the first model has the "
                  "smaller error.", "",
                  "| Number | Comparison | " + " | ".join(series) + " | Series better | "
                  "Series worse |", "|---:|---|" + "---:|" * (len(series) + 2)]
        for num, a, b, _what in PAIRS:
            ps = [RL.paired(runs, a, b) for runs in series.values()]
            better = sum(1 for q in ps if q["excludes_zero"] and q["mean"] < 0)
            worse = sum(1 for q in ps if q["excludes_zero"] and q["mean"] > 0)
            lines.append(f"| {num} | {a} against {b} | "
                         + " | ".join(f"{q['mean']:+.3f} [{q['low']:+.3f}, {q['high']:+.3f}]"
                                      for q in ps) + f" | {better} | {worse} |")
        every = [r for runs in series.values() for r in runs]
        lines += ["", "### What the training changed on the Sutherland series", "",
                  "Means over all series and seeds. The criterion is the out-of-fold squared "
                  "error inside the training part, divided by the variance of the activity.",
                  ""] + _changes(every, ROWS)
        lines += ["", "How far the training moved the probes:", ""] + _movement(every) + [""]
    gate = []
    for label, runs in (("COMPAS-1D", compas), (GATE_SERIES, series.get(GATE_SERIES, []))):
        if runs:
            gate.append((label, RL.paired(runs, PROBES, FIXED_PROBES),
                         RL.paired(runs, PROBES, ND14A)))
    if gate:
        lines += ["## The gate", "",
                  f"The item continues only if *{PROBES}* has a smaller absolute error than "
                  f"*{FIXED_PROBES}* on COMPAS-1D and on {GATE_SERIES}, with an interval that "
                  "excludes zero on both. The last column shows comparison 2, which is not part "
                  "of the gate.", "",
                  f"| Set | {PROBES} against {FIXED_PROBES} | Gate | {PROBES} against {ND14A} |",
                  "|---|---:|---|---:|"]
        met_all = True
        for label, q, q2 in gate:
            met = q["excludes_zero"] and q["mean"] < 0
            met_all = met_all and met
            lines.append(f"| {label} | {RL._pair(q, 4)} | {'met' if met else 'not met'} | "
                         f"{RL._pair(q2, 4)} |")
        lines += ["", f"The gate is {'met' if met_all and len(gate) == 2 else 'not met'}.", ""]
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "table.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", action="append", default=[], choices=["train"])
    ap.add_argument("--sets", default=None, help="comma-separated; default: all")
    ap.add_argument("--seeds", default=None, help="comma-separated; default: all of a set")
    ap.add_argument("--models", default=None, help="labels separated by ;")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print every evaluation")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    sets = tuple(args.sets.split(",")) if args.sets else SETS
    seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else None
    for stage in args.stage:
        if stage == "train":
            train_stage(sets, seeds, args.force,
                        args.models.split(";") if args.models else None, args.verbose)
    if args.report:
        print(write_table())


if __name__ == "__main__":
    main()

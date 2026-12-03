#!/usr/bin/env python
"""
A learned atom-pair score inside the kernel: plan item ND4b.

In every field of CMF a pair of atoms ``i`` and ``j`` of two molecules adds the product of
their amplitudes, ``a_i a_j``, times the overlap of their two Gaussians.  Item ND14a let a
network on the atoms produce the amplitude ``a_i``; the pair score is then still a product of
two numbers.  Item ND4b replaces the product by the inner product of two learned atom
embeddings, ``<e_i, e_j>``, where ``e_i`` has one channel more than one, for example three
channels ``(a_i, u_1(i), u_2(i))``.  The kernel is then a sum of three field kernels, one for
every channel, so it is positive definite and in closed form, and the model is still linear
in the fields.  The co-field is one map for every channel.  The first channel is the
amplitude of ND14a with the fixed amplitude in it.  The extra channels are outputs of the
same network on the atoms (``cmfqsar/amplitudes.py``, argument ``channels``).  They start
small and a penalty holds them near zero, as it does for the correction of the first channel.
A pair score of this form can learn that two atoms of the same kind interact more than two
atoms of different kinds, which no product of two amplitudes can.

The question of the item is one question: does the pair score improve on the amplitude of
ND14a, inside the same kernel, on the same splits?

The sets, the splits and the starting values are those of ND14a and ND2: COMPAS-1D (8,678
polybenzenoid hydrocarbons, the HOMO-LUMO gap, 1,000 landmark molecules, five seeds) and the
eight Sutherland series (every training molecule a landmark, ten seeds each); random 70 %
training, 15 % validation, 15 % test.  The attenuations, the field weights and the start of
the ridge are those of the grid search of ND1; they are not trained.  The network, its
penalty (0.1), its first step (0.3), its 16 hidden units, its two rounds of reading the
bonded neighbours and its 30 iterations are those of ND14a, unchanged.  The amplitudes of all
five fields of a Sutherland series and of the four atom fields of COMPAS-1D are learned.

The models
----------
    ND14a                         one amplitude per atom (rows copied from the result files of
                                  ND14a: the same sets, splits and test molecules)
    embedding, 3 channels         two extra channels; the model of the gate
    embedding, 2 channels         one extra channel (Sutherland series only)
    embedding, 5 channels         four extra channels (Sutherland series only)

The model of the gate costs about 1.6 times a training of ND14a (a check on DHFR split 0 took
120 s against 75 s on this machine), so on COMPAS-1D only that model is trained, and on the
Sutherland series the models of 2 and 5 channels are trained on the first five seeds only
(the model of the gate on all ten).  The Gaussian kernel layer of ND14a is not repeated here.
A check on DHFR split 0 before any other run showed that 0 extra channels reproduces the
mean absolute error of ND14a to ten digits.

The standard deviation of the output weights of the extra channels at the start (0.2)
decides how large the extra channels are at the start.  It was chosen on the validation rows
of the first split of DHFR among 0.02, 0.05 and 0.2 (stage ``tune``): the validation RMSE
was 0.6261, 0.6254 and 0.6206, so 0.2 was kept.  It was not chosen again on any other set.

The comparisons, fixed before any measured run
-----------------------------------------------
Paired differences of the absolute error on the same test molecules, with a 95 % bootstrap
interval (2,000 draws over the molecules; a molecule in the test part of several seeds counts
once).  A negative difference means that the first model has the smaller error.

    1  embedding, 3 channels against ND14a         the gate of the item
    2  embedding, 3 channels against fixed amplitudes   what the whole step from the fixed
                                                   model gains
    3  embedding, 2 channels against ND14a          (Sutherland)
    4  embedding, 5 channels against ND14a          (Sutherland)
    5  embedding, 5 channels against 3 channels     (Sutherland) does more channels help?

The gate (pass rule).  The item continues only if comparison 1 is negative with an interval
that excludes zero on COMPAS-1D and on DHFR.  DHFR is named before any run because it is the
largest Sutherland series (397 molecules).  The other seven series are reported too.  If the
gate is not met, rule 5 of the development plan applies: the extra channels stay in the
program as an option, the result is recorded, and nothing else is built on them.

What the table shows besides the gate: for every learned field, the share of the squared
amplitude that sits in the extra channels after training (stage ``reading``); and whether
an extra channel separates atom types, as the root mean square of its amplitude for every
atom type.  These are readings and not gates.

Usage
-----
    python benchmarks/run_amplitudes.py --stage pack     # the graphs, once (they are shared)
    python benchmarks/run_pairscore.py --stage tune      # the start size, on DHFR split 0
    python benchmarks/run_pairscore.py --stage train     # needs PyTorch; uses a GPU if any
    python benchmarks/run_pairscore.py --stage reading
    python benchmarks/run_pairscore.py --report

The stage ``train`` needs the result files of ND14a under ``benchmarks/results/amplitudes/``
and the graphs of its stage ``pack``.  Run one GPU job at a time.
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

from cmfqsar import amplitudes as A                                         # noqa: E402

import run_amplitudes as RA                                                 # noqa: E402
import run_learnable as RL                                                  # noqa: E402

RESULTS = os.path.join(HERE, "results", "pairscore")
CACHE = os.path.join(HERE, "cache", "pairscore")
SUTHERLAND = RL.SUTHERLAND
SETS = RL.SETS
SEEDS = dict(RL.SEEDS)
GATE_SERIES = RA.GATE_SERIES
FOLDS = RL.FOLDS
#: the network of ND14a, unchanged
NETWORK = dict(RA.NETWORK, rounds=2)
#: standard deviation of the output weights of the extra channels at the start; chosen on the
#: validation rows of the first split of DHFR (stage tune)
SPREAD = 0.2
TUNE_SPREADS = (0.02, 0.05, 0.2)
TUNE_CHANNELS = 2
TUNE_SET = ("DHFR", 0)

FIXED = "fixed amplitudes"
ND14A = "ND14a: one amplitude per atom"
EMB2 = "embedding, 2 channels"
EMB3 = "embedding, 3 channels"
EMB5 = "embedding, 5 channels"
#: label -> number of extra channels
MODELS = {EMB3: 2, EMB2: 1, EMB5: 4}
COMPAS_MODELS = (EMB3,)
#: the models of 2 and 5 channels are trained on the first five seeds of a Sutherland series
FEW_SEEDS = {EMB2: 5, EMB5: 5}
PAIRS = (
    (1, EMB3, ND14A, "the gate of the item"),
    (2, EMB3, FIXED, "the whole step from the fixed amplitudes"),
    (3, EMB2, ND14A, "one extra channel"),
    (4, EMB5, ND14A, "four extra channels"),
    (5, EMB5, EMB3, "more channels"),
)
ROWS = (FIXED, ND14A, EMB2, EMB3, EMB5)


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def models_of(name, seed=None):
    return [k for k in MODELS if (name != "compas-1D" or k in COMPAS_MODELS)
            and (seed is None or seed < FEW_SEEDS.get(k, 10 ** 9))]


def with_models(runs, *keys):
    """The runs that hold all the models `keys`."""
    return [r for r in runs if all(k in r["models"] for k in keys)]


def result_file(name, seed):
    return os.path.join(RESULTS, f"{name}_{seed}.json")


def models_file(name, seed):
    """The trained models of one split (network, coefficients, amplitudes of the landmarks)."""
    return os.path.join(CACHE, f"{name}_{seed}_models.npz")


def keep(kept, key, res):
    """What the reading stage needs of one trained model."""
    kept[f"{key}|coef"] = np.asarray(res.coef, float)
    kept[f"{key}|bias"] = np.array(res.bias)
    kept[f"{key}|lam"] = np.array(res.lam)
    for f, a in enumerate(res.land["a"]):
        kept[f"{key}|a_{f}"] = np.asarray(a, np.float32)
    for f, a in enumerate(res.land["extra"]):
        if a is not None:
            kept[f"{key}|extra_{f}"] = np.asarray(a, np.float32)
    for k, v in res.state.items():
        kept[f"{key}|net|{k}"] = np.asarray(v, float)


def _train_one(graph, y, split, land, start, fields, channels, seed, spread, device, name,
               verbose):
    tr, va, te = split["train"], split["valid"], split["test"]
    return A.train(graph, y, tr, land, valid=va, fields=fields, alpha=start["alpha"],
                   h=start["h"], lam=start["lam"], hidden=NETWORK["hidden"],
                   rounds=NETWORK["rounds"], penalty=NETWORK["penalty"],
                   normalize=start["normalize"], steps=NETWORK["steps"], folds=FOLDS,
                   seed=seed, predict=te, first_step=NETWORK["first_step"], device=device,
                   dtype=RA.precision(name), channels=channels, spread=spread,
                   log=log if verbose else None)


# --------------------------------------------------------------------------------------- tune
TUNE_FILE = os.path.join(RESULTS, "tune.json")


def tune_stage(device=None, verbose=False):
    """The size of the extra channels at the start, on the validation rows of DHFR split 0."""
    os.makedirs(RESULTS, exist_ok=True)
    name, seed = TUNE_SET
    graph, y, molecules = RA.load_graph(name)
    _packed, _y, _molecules, groups = RL.load_atoms(name)
    fields = RA.learned_fields(name, graph)
    split = RL.nd1_split(name, seed, molecules)["split"]
    land = RL.landmarks_of(name, seed, split["train"])
    start = RL.start_of(name, seed, groups, len(split["train"]))
    out = {"set": name, "seed": seed, "channels": TUNE_CHANNELS, "rows": []}
    for spread in TUNE_SPREADS:
        res = _train_one(graph, y, split, land, start, fields, TUNE_CHANNELS, seed, spread,
                         device, name, verbose)
        at = int(np.argmin([h["valid_rmse"] for h in res.history]))
        row = {"spread": spread, "valid_rmse_start": float(res.start["valid_rmse"]),
               "valid_rmse": float(res.history[at]["valid_rmse"]), "kept_evaluation": at,
               "evaluations": int(res.evaluations)}
        out["rows"].append(row)
        log(f"  spread {spread}: validation RMSE {row['valid_rmse']:.4f} "
            f"(start {row['valid_rmse_start']:.4f}), kept evaluation {at}")
    out["best"] = min(out["rows"], key=lambda r: r["valid_rmse"])["spread"]
    with open(TUNE_FILE, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    log(f"  the lowest validation error is at spread {out['best']}")


# ------------------------------------------------------------------------------------- training
def record(res):
    at = int(np.argmin([h["valid_rmse"] for h in res.history]))
    cvs = [h["cv"] for h in res.history]
    return {**res.settings(), "learned": list(res.learned), "select": "valid",
            "channels": int(res.channels), "cv_start": float(res.start["cv"]),
            "cv_lowest": float(min(cvs)), "cv_kept": float(cvs[at]), "kept_evaluation": at,
            "valid_rmse_start": float(res.start["valid_rmse"]),
            "valid_rmse": float(res.history[at]["valid_rmse"]),
            "evaluations": int(res.evaluations), "weights": int(res.start["weights"]),
            "stop": str(res.start.get("stop", "")), "seconds": float(res.seconds),
            "pass_seconds": float(res.pass_seconds)}


def train_stage(sets=SETS, seeds=None, device=None, force=False, models=None, verbose=False):
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(CACHE, exist_ok=True)
    for name in sets:
        graph = None
        for seed in (seeds if seeds is not None else SEEDS[name]):
            path = result_file(name, seed)
            out = None
            if os.path.exists(path) and not force:
                with open(path, encoding="utf-8") as fh:
                    out = json.load(fh)
            wanted = [m for m in (models or models_of(name, seed))
                      if (models is not None or m in models_of(name, seed))
                      and (out is None or m not in out["models"])]
            if not wanted:
                continue
            if graph is None:
                graph, y, molecules = RA.load_graph(name)
                _packed, _y, _molecules, groups = RL.load_atoms(name)
                fields = RA.learned_fields(name, graph)
            split = RL.nd1_split(name, seed, molecules)["split"]
            land = RL.landmarks_of(name, seed, split["train"])
            start = RL.start_of(name, seed, groups, len(split["train"]))
            if out is None:
                out = {"set": name, "seed": seed, "n": len(y), "n_train": len(split["train"]),
                       "n_valid": len(split["valid"]), "n_test": len(split["test"]),
                       "test": split["test"].tolist(), "fields": graph["names"],
                       "learned_fields": fields, "landmarks": int(len(land)),
                       "network": dict(NETWORK, spread=SPREAD),
                       "start": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                 for k, v in start.items()}, "models": {}, "trained": {}}
            kept = {}
            if os.path.exists(models_file(name, seed)):
                with np.load(models_file(name, seed), allow_pickle=False) as z:
                    kept = {k: z[k] for k in z.files}
            kept["landmarks"] = land
            for label in wanted:
                res = _train_one(graph, y, split, land, start, fields, MODELS[label], seed,
                                 SPREAD, device, name, verbose)
                out["models"][label] = RL.scores(y, res.pred, split["test"])
                out["trained"][label] = record(res)
                keep(kept, label, res)
                share = [res.correction.get(f"{f}|{c}", 0.0) for f in fields
                         for c in range(1, MODELS[label] + 1)]
                log(f"    {name} seed {seed}: {label}: test R2 "
                    f"{out['models'][label]['r2']:+.3f}, MAE {out['models'][label]['mae']:.4f}, "
                    f"{res.evaluations} evaluations, {res.seconds:.0f} s, extra channels "
                    f"rms {np.mean(share):.2f}")
                np.savez_compressed(models_file(name, seed), **kept)
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(out, fh)
            log(f"  {name} seed {seed} done")


# -------------------------------------------------------------------------------------- reading
READING_FILE = os.path.join(RESULTS, "reading.json")


def reading_stage(sets=SETS, seeds=None):
    """What the extra channels hold, for the model of the gate.

    For every split and every learned field, over the atoms of the landmark molecules that
    carry the field: the share of the squared amplitude that sits in the extra channels, the
    correlation of every extra channel with the first channel, and for every atom type the
    root mean square of every extra channel in units of the field scale.
    """
    out = {}
    if os.path.exists(READING_FILE):
        with open(READING_FILE, encoding="utf-8") as fh:
            out = json.load(fh)
    for name in sets:
        graph = None
        for seed in (seeds if seeds is not None else SEEDS[name]):
            key = f"{name}_{seed}"
            if key in out or not os.path.exists(models_file(name, seed)):
                continue
            with np.load(models_file(name, seed), allow_pickle=False) as z:
                kept = {k: z[k] for k in z.files}
            if f"{EMB3}|extra_0" not in kept and not any(f"{EMB3}|extra_{f}" in kept
                                                         for f in range(9)):
                continue
            if graph is None:
                graph, _y, _molecules = RA.load_graph(name)
                n_types = len(graph["types"])
            land = np.asarray(kept["landmarks"], int)
            rec = {}
            for f, field in enumerate(graph["names"]):
                if f"{EMB3}|extra_{f}" not in kept:
                    continue
                a0 = np.asarray(kept[f"{EMB3}|a_{f}"], float)
                ex = np.asarray(kept[f"{EMB3}|extra_{f}"], float)
                use = np.asarray(graph["w"][f], float)[land] != 0.0
                atom = np.asarray(graph["atom"][f])[land][use]
                kind = np.argmax(graph["x"][atom, :n_types], axis=1)
                scale = float(graph["scale"][f])
                total = float((a0[use] ** 2).sum() + (ex[:, use] ** 2).sum())
                row = {"share": float((ex[:, use] ** 2).sum() / total) if total > 0 else None,
                       "channels": []}
                for c in range(ex.shape[0]):
                    u = ex[c][use]
                    spread = u.std() > 0 and a0[use].std() > 0
                    row["channels"].append({
                        "correlation_with_first": float(np.corrcoef(u, a0[use])[0, 1])
                        if spread else None,
                        "rms": float(np.sqrt(np.mean((u / scale) ** 2))),
                        "by_type": {graph["types"][t]: [int(np.sum(kind == t)),
                                                        float(np.sqrt(np.mean(
                                                            (u[kind == t] / scale) ** 2)))]
                                    for t in np.unique(kind)}})
                rec[field] = row
            out[key] = rec
            log(f"  {key}: share of the extra channels " + ", ".join(
                f"{field} {100 * row['share']:.1f} %" for field, row in rec.items()
                if row["share"] is not None))
            with open(READING_FILE, "w", encoding="utf-8") as fh:
                json.dump(out, fh, indent=1)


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
        if EMB3 not in r["models"]:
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
    lines = ["| Model | Weights of the network | Criterion at the start | Criterion of the "
             "kept model | Validation RMSE at the start | Validation RMSE of the kept model "
             "| Share of the trainings in which early stopping kept the start | Evaluations "
             "| Seconds |", "|---|" + "---:|" * 8]
    for key in keys:
        runs_k = with_models(runs, key)
        if not runs_k:
            continue
        tr = [r["trained"][key] for r in runs_k]
        kept = np.mean([x["kept_evaluation"] == 0 for x in tr])
        lines.append(
            f"| {key} | {tr[0]['weights']} | {np.mean([x['cv_start'] for x in tr]):.4f} | "
            f"{np.mean([x['cv_kept'] for x in tr]):.4f} | "
            f"{np.mean([x['valid_rmse_start'] for x in tr]):.4f} | "
            f"{np.mean([x['valid_rmse'] for x in tr]):.4f} | {100 * kept:.0f} % | "
            f"{np.mean([x['evaluations'] for x in tr]):.0f} | "
            f"{np.mean([x['seconds'] for x in tr]):.0f} |")
    return lines


def _sizes(runs, key, fields):
    """Root mean square of every channel of the model `key` over the learned atoms, mean over
    the runs, in units of the field scale: a list of rows (channel, one value per field)."""
    n_extra = MODELS[key]
    rows = []
    for c in range(n_extra + 1):
        cells = []
        for f in fields:
            name = f if c == 0 else f"{f}|{c}"
            cells.append(np.mean([r["trained"][key]["correction"].get(name, 0.0)
                                  for r in runs]))
        rows.append(cells)
    return rows


def _sizes_table(runs, keys):
    fields = runs[0]["learned_fields"]
    lines = ["| Model | Channel | " + " | ".join(fields) + " |",
             "|---|---|" + "---:|" * len(fields)]
    for key in keys:
        if key not in MODELS or not with_models(runs, key):
            continue
        for c, cells in enumerate(_sizes(with_models(runs, key), key, fields)):
            lines.append(f"| {key} | {'first (the correction)' if c == 0 else c} | "
                         + " | ".join(f"{v:.2f}" for v in cells) + " |")
    return lines


def _reading(name, reading):
    keys = [k for k in reading if k.rsplit("_", 1)[0] == name]
    if not keys:
        return [], []
    fields = list(reading[keys[0]])
    lines = ["| Field | Share of the squared amplitude in the extra channels | Correlation of "
             "channel 1 with the first channel | Correlation of channel 2 with the first "
             "channel |", "|---|---:|---:|---:|"]
    for f in fields:
        rows = [reading[k][f] for k in keys if f in reading[k]]
        share = [x["share"] for x in rows if x["share"] is not None]
        cells = [f"{100 * np.mean(share):.1f} %" if share else "-"]
        for c in (0, 1):
            v = [x["channels"][c]["correlation_with_first"] for x in rows
                 if len(x["channels"]) > c and x["channels"][c]["correlation_with_first"]
                 is not None]
            cells.append(f"{np.mean(v):+.2f}" if v else "-")
        lines.append(f"| {f} | " + " | ".join(cells) + " |")
    types = sorted({t for k in keys for f in fields for x in reading[k].get(f, {}).get(
        "channels", [])[:1] for t in x["by_type"]})
    count = {t: sum(reading[k][f]["channels"][0]["by_type"].get(t, [0])[0] for k in keys
                    for f in fields if f in reading[k]) for t in types}
    total = sum(count.values())
    types = [t for t in types if total and count[t] >= 0.01 * total]
    by_type = ["| Atom type | " + " | ".join(f"{f}, channel {c}" for f in fields
                                            for c in (1, 2)) + " |",
               "|---|" + "---:|" * (2 * len(fields))]
    for t in types:
        cells = []
        for f in fields:
            for c in (0, 1):
                v = [reading[k][f]["channels"][c]["by_type"][t] for k in keys
                     if f in reading[k] and t in reading[k][f]["channels"][c]["by_type"]]
                n = sum(x[0] for x in v)
                cells.append("-" if not n else
                             f"{np.sqrt(sum(x[0] * x[1] ** 2 for x in v) / n):.2f}")
        by_type.append(f"| {t} | " + " | ".join(cells) + " |")
    return lines, by_type


def write_table():
    """The table of plan item ND4b, from the result files; returns the path."""
    reading = {}
    if os.path.exists(READING_FILE):
        with open(READING_FILE, encoding="utf-8") as fh:
            reading = json.load(fh)
    lines = ["# A learned atom-pair score inside the kernel (plan item ND4b)", "",
             "In every field a pair of atoms adds the product of their two amplitudes times the "
             "overlap of their Gaussians. Plan item ND14a let a network produce the amplitude of "
             "an atom. Here the product of two amplitudes is replaced by the inner product of "
             "two learned atom embeddings, which have one channel (the amplitude of ND14a) and "
             "one to four extra channels (`cmfqsar/amplitudes.py`, argument `channels`). The "
             "kernel is the sum over the channels of a field kernel, so it is positive "
             "definite, it stays in closed form, and the model keeps one co-field for every "
             "channel. The extra channels start small (standard deviation of the output "
             f"weights {SPREAD:g}) and a penalty holds them near zero. The network, the "
             "penalty, the sets, the splits and the starting values are those of plan item "
             "ND14a. Every score is on the test rows. The rows of ND14a are copied from its "
             "result files for the same test rows.", ""]
    if os.path.exists(TUNE_FILE):
        with open(TUNE_FILE, encoding="utf-8") as fh:
            tune = json.load(fh)
        lines += [f"## The start size of the extra channels", "",
                  f"Chosen on the validation rows of the first split of {tune['set']} with "
                  f"{tune['channels'] + 1} channels, before any other run. Validation RMSE, in "
                  "units of the activity.", "",
                  "| Standard deviation of the output weights at the start | Validation RMSE at "
                  "the start | Validation RMSE of the kept model | Evaluation kept |",
                  "|---:|---:|---:|---:|"]
        for r in tune["rows"]:
            lines.append(f"| {r['spread']:g}{' (chosen)' if r['spread'] == tune['best'] else ''}"
                         f" | {r['valid_rmse_start']:.4f} | {r['valid_rmse']:.4f} | "
                         f"{r['kept_evaluation']} |")
        lines.append("")
    compas = collect("compas-1D")
    if compas:
        k = len(compas)
        lines += [f"## COMPAS-1D ({compas[0]['n']} molecules, {k} seeds, "
                  f"{compas[0]['landmarks']} landmark molecules)", "",
                  "The gap between the highest occupied and the lowest unoccupied orbital, in "
                  "eV. Mean ± standard deviation over the seeds. The amplitudes of "
                  + ", ".join(f"`{f}`" for f in compas[0]["learned_fields"])
                  + " are learned; the ring fields stay fixed.", "",
                  "| Model | Test R² | Mean absolute error, eV |", "|---|---:|---:|"]
        for key in ROWS:
            if all(key in r["models"] for r in compas):
                lines.append(f"| {key} | {RL._pm(compas, key)} | {RL._pm(compas, key, 'mae')} |")
        lines += ["", "### Paired differences on COMPAS-1D", "",
                  "Difference of the absolute error on the same test molecules, in eV, with a "
                  "95 % bootstrap interval. A negative value means that the first model has the "
                  "smaller error.", "", "| Number | Comparison | Difference, eV |",
                  "|---:|---|---:|"]
        for num, a, b, _what in PAIRS:
            if all(a in r["models"] and b in r["models"] for r in compas):
                lines.append(f"| {num} | {a} against {b} | "
                             f"{RL._pair(RL.paired(compas, a, b), 4)} |")
        lines += ["", "### What the training changed on COMPAS-1D", "",
                  "The criterion is the out-of-fold squared error inside the training part, "
                  "divided by the variance of the activity. The validation error is in eV.",
                  ""] + _changes(compas, ROWS)
        lines += ["", "Root mean square of every channel over the learned atoms of the training "
                  "molecules, in units of the field scale (the root mean square of the fixed "
                  "amplitude):", ""] + _sizes_table(compas, ROWS)
        part, by_type = _reading("compas-1D", reading)
        if part:
            lines += ["", "What the extra channels hold, over the atoms of the landmark "
                      "molecules; means over the seeds:", ""] + part
            lines += ["", "Root mean square of each extra channel for every atom type that holds "
                      "at least 1 % of the learned atoms, in units of the field scale:",
                      ""] + by_type
        lines.append("")
    series = {s: collect(s) for s in SUTHERLAND}
    series = {s: r for s, r in series.items() if r}
    if series:
        keys = [key for key in ROWS if any(key in r["models"] for runs in series.values()
                                           for r in runs)]
        lines += [f"## The Sutherland series ({len(series)} series, "
                  f"{len(next(iter(series.values())))} seeds each)", "",
                  "Every training molecule is a landmark. The amplitudes of all five fields are "
                  "learned. Test R², mean over the seeds; the models of 2 and 5 channels have five "
                  "seeds, so the rows of the same five seeds are given for the other models. The "
                  "column before the last is the "
                  "mean over the series. The last column is the median over all splits of all "
                  f"series. The series of the gate is {GATE_SERIES}, named before any run.", "",
                  "| Model | " + " | ".join(series) + " | Mean over the series | Median over "
                  "all splits |", "|---|" + "---:|" * (len(series) + 2)]
        few = [k for k in keys if k in FEW_SEEDS]
        table_rows = [(k, k, None) for k in keys]
        if few:
            first = max(FEW_SEEDS[k] for k in few)
            table_rows += [(FIXED, f"{FIXED} (first {first} seeds)", first),
                           (ND14A, f"{ND14A} (first {first} seeds)", first),
                           (EMB3, f"{EMB3} (first {first} seeds)", first)]
        for key, label, first in table_rows:
            def pick(runs):
                return [r for r in with_models(runs, key)
                        if first is None or r["seed"] < first]
            vals = [np.mean([r["models"][key]["r2"] for r in pick(runs)])
                    for runs in series.values()]
            every = [r["models"][key]["r2"] for runs in series.values() for r in pick(runs)]
            lines.append(f"| {label} | " + " | ".join(f"{v:+.3f}" for v in vals)
                         + f" | {np.mean(vals):+.3f} | {np.median(every):+.3f} |")
        lines += ["", "### Paired differences on the Sutherland series", "",
                  "Difference of the absolute error on the same test molecules, in units of the "
                  "activity (the negative decimal logarithm of a concentration), with a 95 % "
                  "bootstrap interval. A negative value means that the first model has the "
                  "smaller error.", "",
                  "| Number | Comparison | " + " | ".join(series) + " | Series better | "
                  "Series worse |", "|---:|---|" + "---:|" * (len(series) + 2)]
        for num, a, b, _what in PAIRS:
            if a not in keys or b not in keys:
                continue
            ps = [RL.paired(with_models(runs, a, b), a, b) for runs in series.values()]
            better = sum(1 for q in ps if q["excludes_zero"] and q["mean"] < 0)
            worse = sum(1 for q in ps if q["excludes_zero"] and q["mean"] > 0)
            lines.append(f"| {num} | {a} against {b} | "
                         + " | ".join(f"{q['mean']:+.3f} [{q['low']:+.3f}, {q['high']:+.3f}]"
                                      for q in ps) + f" | {better} | {worse} |")
        every = [r for runs in series.values() for r in runs]
        lines += ["", "The models of 2 and 5 channels were trained on the first five seeds of "
                  "every series; the paired differences and the means of their rows use "
                  "those seeds only.", "",
                  "### What the training changed on the Sutherland series", "",
                  "Means over all series and seeds. The criterion is the out-of-fold squared "
                  "error inside the training part, divided by the variance of the activity.",
                  ""] + _changes(every, keys)
        lines += ["", "Root mean square of every channel over the learned atoms of the training "
                  "molecules, in units of the field scale:", ""] + _sizes_table(every, keys)
        part, by_type = _reading(GATE_SERIES, reading)
        if part:
            lines += ["", f"What the extra channels hold on {GATE_SERIES}; means over the "
                      "seeds:", ""] + part
            lines += ["", f"Root mean square of each extra channel on {GATE_SERIES} for every "
                      "atom type that holds at least 1 % of the learned atoms, in units of "
                      "the field scale:", ""] + by_type
        lines.append("")
    gate = []
    for label, runs in (("COMPAS-1D", compas), (GATE_SERIES, series.get(GATE_SERIES, []))):
        if runs:
            gate.append((label, RL.paired(runs, EMB3, ND14A)))
    if gate:
        lines += ["## The gate", "",
                  f"The item continues only if *{EMB3}* has a smaller absolute error than "
                  f"*{ND14A}* on COMPAS-1D and on {GATE_SERIES}, with an interval that "
                  "excludes zero on both.", "",
                  "| Set | Difference of the absolute error | Gate |", "|---|---:|---|"]
        for label, q in gate:
            met = q["excludes_zero"] and q["mean"] < 0
            lines.append(f"| {label} | {RL._pair(q, 4)} | {'met' if met else 'not met'} |")
        lines.append("")
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "table.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage", action="append", default=[],
                    choices=["tune", "train", "reading"])
    ap.add_argument("--sets", default=None, help="comma-separated; default: all")
    ap.add_argument("--seeds", default=None, help="comma-separated; default: all of a set")
    ap.add_argument("--device", default=None, help="cpu or cuda (default: cuda if there is one)")
    ap.add_argument("--models", default=None, help="labels separated by ;")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="print every evaluation")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    sets = tuple(args.sets.split(",")) if args.sets else SETS
    seeds = tuple(int(s) for s in args.seeds.split(",")) if args.seeds else None
    for stage in args.stage:
        if stage == "tune":
            tune_stage(args.device, args.verbose)
        elif stage == "train":
            train_stage(sets, seeds, args.device, args.force,
                        args.models.split(";") if args.models else None, args.verbose)
        elif stage == "reading":
            reading_stage(sets, seeds)
    if args.report:
        print(write_table())


if __name__ == "__main__":
    main()

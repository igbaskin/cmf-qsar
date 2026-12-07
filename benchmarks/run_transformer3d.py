#!/usr/bin/env python
"""
A transformer on the atoms, with no superposition and no field: plan item ND4d.

The item asks the last open question of the deep-learning section.  Every other item kept the
kernel model of CMF and changed what feeds it.  This item removes it: a transformer
(``cmfqsar/transformer3d.py``) reads one molecule as a set of atoms, uses the element of every
atom and the distance between every two atoms, and predicts the number.  It needs no frame, so
the molecules do not have to be superposed.  It gives up three things that a CMF model has: the
closed-form solution, the co-field (a map in space that shows where the model reads the
molecule) and the exact split of the prediction over the fields.  The entry of the plan says it
"makes sense only on large sets such as COMPAS-1", so the question is the one of the other items
turned round: is there a set on which giving the co-field up pays, and how large must a training
part be for that?

The sets, the splits and the test molecules are those of plan items ND1 and ND14a: COMPAS-1D
(8,678 polybenzenoid hydrocarbons, the HOMO-LUMO gap in eV, five random splits of 70 % training,
15 % validation and 15 % test) and the eight Sutherland series (ten splits each).  The molecules
are read with their xTB geometries (COMPAS-1D) or their aligned poses (Sutherland).  The
transformer sees only the elements and the distances, so the alignment plays no part.

The models
----------
    transformer, 3D distances    attention biased by the straight distance between two atoms
    transformer, bond paths      the same network, which never sees the coordinates, biased by the
                                 number of bonds between two atoms: what the 3D geometry adds is
                                 the difference of these two rows

The sizes (width and number of layers) were chosen on the validation rows of the first split of
COMPAS-1D, among width 64 and 128 and 2 and 4 layers.  For the small series the width (32 or 64)
and the dropout (0 or 0.1) were chosen on the validation rows of the first split of DHFR, the
largest series (397 molecules), with two layers.  Nothing else was tuned: 8 heads, 300 epochs of
the AdamW method with a cosine learning rate that starts at 0.001, the mean absolute error as the
loss, batch of 128 molecules (32 for the series), and the state with the lowest validation error is
kept (the epochs stop after 60 without an improvement).  The test rows are read for the scores
only.

The comparisons, fixed before any run
-------------------------------------
Paired differences of the absolute error on the same test molecules, 95 % bootstrap interval
(a molecule in several test parts counts once).  A negative value means that the first model has
the smaller error.  The other models are read from the result files of ND1 and ND14a, which hold
their errors on the same test rows.

    1  COMPAS-1D: transformer, 3D distances, against the model of ND14a with the learned
       amplitudes, with neighbours and with the Gaussian layer (the best field model; it has no
       co-field)                                                                    the GATE
    2  the transformer against the model of ND14a with the learned amplitudes and with
       neighbours, without the layer (the best field model that keeps its co-field)
    3  the transformer against the device of ND1 with message passing (a graph network, no
       coordinates, no fields)
    4  the transformer with 3D distances against the transformer with bond paths
    5  the same transformer trained twice from two starts (the noise of one training)
    6  each Sutherland series: the transformer against the model of ND14a with the learned
       amplitudes and with neighbours, and 3D distances against bond paths

The gate is comparison 1: the transformer is worth its loss of the co-field on COMPAS-1D if its
error is below the error of the best field model and the interval of the difference excludes
zero.  The series are reported and are not part of the gate.  A learning curve (the first split,
training parts of 250 to 4,000 molecules) gives the size from which the transformer is better
than the best field model trained on all 6,074 molecules; it is one training for each size.

Usage
-----
    python benchmarks/run_transformer3d.py --stage pack                 # needs RDKit
    PYTHONPATH=. <python with CUDA>  benchmarks/run_transformer3d.py --stage tune
    PYTHONPATH=. <python with CUDA>  benchmarks/run_transformer3d.py --stage train
    PYTHONPATH=. <python with CUDA>  benchmarks/run_transformer3d.py --stage curve
    python benchmarks/run_transformer3d.py --report                     # the table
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

from cmfqsar import transformer3d as T                                      # noqa: E402

RESULTS = os.path.join(HERE, "results", "transformer3d")
CACHE = os.path.join(HERE, "cache", "transformer3d")
ND1 = os.path.join(HERE, "results", "featuriser")
ND14A = os.path.join(HERE, "results", "amplitudes")
SUTHERLAND = ("ACE", "AChE", "BZR", "COX2", "DHFR", "GPB", "THER", "THR")
SETS = ("compas-1D",) + SUTHERLAND
SEEDS = {s: tuple(range(10)) for s in SUTHERLAND}
SEEDS["compas-1D"] = tuple(range(5))
TUNE_SERIES = "DHFR"

SPACE = "transformer, 3D distances"
PATHS = "transformer, bond paths"
SECOND = "transformer, 3D distances, second start"
#: the training settings that were fixed before any run
TRAINING = {"compas-1D": {"epochs": 300, "batch_size": 128, "lr": 1e-3, "patience": 60},
            "series": {"epochs": 300, "batch_size": 32, "lr": 1e-3, "patience": 60}}
HEADS = 8
#: the grids of the choice of the sizes
GRID_COMPAS = [{"dim": d, "layers": n} for d in (64, 128) for n in (2, 4)]
GRID_SERIES = [{"dim": d, "dropout": p, "layers": 2} for d in (32, 64) for p in (0.0, 0.1)]
CURVE_SIZES = (250, 500, 1000, 2000, 4000)
SECOND_START = 100

#: the models of the other items that the transformer is compared with
ND14A_BEST = "ND14a: learned, with neighbours, layer"
ND14A_LINEAR = "ND14a: learned, with neighbours"
DEVICE = "ND1: device, message passing"
ND1_BEST = "ND1: CMF vector + collectors, message passing network"
FROM_ND14A = {"learned, with neighbours, layer": ND14A_BEST, "learned, with neighbours": ND14A_LINEAR,
              "fixed amplitudes": "ND14a: fixed amplitudes",
              "fixed amplitudes, layer": "ND14a: fixed amplitudes, layer"}
FROM_ND1 = {"device, message passing": DEVICE,
            "CMF vector + collectors, message passing | network": ND1_BEST,
            "CMF kernel": "ND1: CMF kernel", "CMF kernel, Gaussian layer": "ND1: CMF kernel, "
            "Gaussian layer", "fingerprint": "ND1: fingerprint"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------------------------ the data
def cache_file(name):
    return os.path.join(CACHE, f"{name}.npz")


def pack_stage(sets=SETS):
    """The atoms of every molecule: element, coordinates and bond paths."""
    os.makedirs(CACHE, exist_ok=True)
    for name in sets:
        if name == "compas-1D":
            import run_compas as RC
            ds, _meta = RC.load_prepared("1D")
        else:
            from cmfqsar.dataio import load_dataset
            ds = load_dataset(os.path.join(ROOT, "examples", "sutherland", f"{name}.sdf"))
        packed = T.pack_molecules(ds.mols)
        T.save_packed(cache_file(name), packed, y=np.asarray(ds.activity, float),
                      names=np.array(list(ds.names)))
        log(f"  {name}: {len(ds.mols)} molecules, at most {packed['z'].shape[1]} atoms, "
            f"elements {sorted(set(int(v) for v in np.unique(packed['z'])) - {0})}")


def load(name):
    packed, extra = T.load_packed(cache_file(name))
    return packed, np.asarray(extra["y"], float), [str(v) for v in extra["names"]]


def split_of(name, seed, names):
    """The split of ND1 for one seed; the molecules must be the same, in the same order."""
    z = np.load(os.path.join(ND1, "device", f"{name}_mp_{seed}.npz"), allow_pickle=False)
    if [str(n) for n in z["names"]] != list(names):
        raise SystemExit(f"the device file of {name} seed {seed} lists other molecules")
    return {k: np.asarray(z[k], int) for k in ("train", "valid", "test")}


def scores(y, pred, test):
    e = pred[test] - y[test]
    return {"r2": 1.0 - float(np.sum(e ** 2)) / float(np.sum((y[test] - y[test].mean()) ** 2)),
            "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "abs_errors": np.abs(e).astype(np.float32).tolist()}


def result_file(name, seed):
    return os.path.join(RESULTS, f"{name}_{seed}.json")


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh)


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------- the choice of the sizes
TUNE_DIR = os.path.join(RESULTS, "tune")
TUNES = (("compas-1D", "compas-1D", GRID_COMPAS), ("series", TUNE_SERIES, GRID_SERIES))


def tune_file(key, i):
    return os.path.join(TUNE_DIR, f"{key}_{i}.json")


def tune_stage(index=None):
    """The sizes, chosen on the validation rows of the first split and nothing else.

    Every size is one file, so that the trainings can run in several processes at once.
    """
    for key, name, grid in TUNES:
        data, y, names = load(name)
        split = split_of(name, 0, names)
        for i, cfg in enumerate(grid):
            if (index is not None and i != index) or os.path.exists(tune_file(key, i)):
                continue
            res = T.train(data, y, split, heads=HEADS, bias="euclid", seed=0, device=device(),
                          **cfg, **TRAINING[key if key == "compas-1D" else "series"])
            write_json(tune_file(key, i), {"set": name, "config": cfg,
                                           "valid_mae": res["valid_mae"],
                                           "epochs_run": res["epochs_run"],
                                           "best_epoch": res["best_epoch"],
                                           "seconds": res["seconds"], "weights": res["weights"]})
            log(f"  {name} {cfg}: validation MAE {res['valid_mae']:.4f}, "
                f"{res['epochs_run']} epochs, {res['seconds']:.0f} s")


def tune_rows():
    """{key: {"set", "grid": [records], "chosen": config}} from the files; keys that are not
    complete are left out."""
    out = {}
    for key, name, grid in TUNES:
        rows = [read_json(tune_file(key, i)) for i in range(len(grid))
                if os.path.exists(tune_file(key, i))]
        if len(rows) == len(grid):
            out[key] = {"set": name, "grid": rows,
                        "chosen": min(rows, key=lambda r: r["valid_mae"])["config"]}
    return out


def chosen(name):
    rows = tune_rows()
    key = "compas-1D" if name == "compas-1D" else "series"
    if key not in rows:
        raise SystemExit("run --stage tune first: the sizes are not chosen")
    return dict(rows[key]["chosen"])


def settings(name):
    return TRAINING["compas-1D" if name == "compas-1D" else "series"]


# -------------------------------------------------------------------------------- the training
def record(res):
    return {"valid_mae": res["valid_mae"], "epochs_run": res["epochs_run"],
            "best_epoch": res["best_epoch"], "seconds": res["seconds"],
            "weights": res["weights"]}


def train_stage(sets=SETS, seeds=None, force=False):
    for name in sets:
        data, y, names = load(name)
        cfg = chosen(name)
        for seed in (seeds if seeds is not None else SEEDS[name]):
            path = result_file(name, seed)
            out = read_json(path) if os.path.exists(path) and not force else None
            split = split_of(name, seed, names)
            te = split["test"]
            if out is None:
                out = {"set": name, "seed": seed, "n": len(y), "n_train": len(split["train"]),
                       "n_valid": len(split["valid"]), "n_test": len(te), "test": te.tolist(),
                       "config": cfg, "models": {}, "trained": {}}
            todo = [(PATHS, "graph", seed), (SPACE, "euclid", seed)]
            if name == "compas-1D" and seed == 0:
                todo.append((SECOND, "euclid", seed + SECOND_START))
            for label, bias, start in todo:
                if label in out["models"]:
                    continue
                res = T.train(data, y, split, heads=HEADS, bias=bias, seed=start,
                              device=device(), **cfg, **settings(name))
                out["models"][label] = scores(y, res["pred"], te)
                out["trained"][label] = record(res)
                log(f"    {name} seed {seed}: {label}: test R2 {out['models'][label]['r2']:+.3f}, "
                    f"MAE {out['models'][label]['mae']:.4f}, best epoch {res['best_epoch']} of "
                    f"{res['epochs_run']}, {res['seconds']:.0f} s")
                write_json(path, out)
            log(f"  {name} seed {seed} done")


CURVE_FILE = os.path.join(RESULTS, "curve.json")


def curve_stage(sizes=CURVE_SIZES):
    name = "compas-1D"
    data, y, names = load(name)
    split = split_of(name, 0, names)
    cfg = chosen(name)
    out = read_json(CURVE_FILE) if os.path.exists(CURVE_FILE) else {}
    for n in sizes:
        row = out.setdefault(str(n), {})
        for label, bias in ((SPACE, "euclid"), (PATHS, "graph")):
            if label in row:
                continue
            res = T.train(data, y, split, heads=HEADS, bias=bias, seed=0, device=device(),
                          train_rows=n, **cfg, **settings(name))
            row[label] = {"mae": scores(y, res["pred"], split["test"])["mae"],
                          "valid_mae": res["valid_mae"], "seconds": res["seconds"],
                          "epochs_run": res["epochs_run"]}
            log(f"  {n} training molecules, {label}: test MAE {row[label]['mae']:.4f}, "
                f"{res['seconds']:.0f} s")
            write_json(CURVE_FILE, out)


# ------------------------------------------------------------------------------ the references
def with_references(run):
    """The errors of ND1 and ND14a on the same test rows, added to the record of a run."""
    name, seed = run["set"], run["seed"]
    models = dict(run["models"])
    for path, table in ((os.path.join(ND14A, f"{name}_{seed}.json"), FROM_ND14A),
                        (os.path.join(ND1, f"{name}_{seed}.json"), FROM_ND1)):
        if not os.path.exists(path):
            continue
        ref = read_json(path)
        if ref["test"] != run["test"]:
            raise SystemExit(f"{path} has other test rows than the run of the transformer")
        for old, new in table.items():
            if old in ref["models"]:
                models[new] = ref["models"][old]
    out = dict(run)
    out["models"] = models
    return out


def paired(runs, a, b, draws=2000, seed=0):
    """The difference of the absolute errors of two models over the test molecules of every
    seed: a molecule that is in several test parts counts once, with its mean difference."""
    diff = {}
    for r in runs:
        if a not in r["models"] or b not in r["models"]:
            continue
        da = np.asarray(r["models"][a]["abs_errors"], float)
        db = np.asarray(r["models"][b]["abs_errors"], float)
        for i, v in zip(r["test"], da - db):
            diff.setdefault(int(i), []).append(float(v))
    if not diff:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"),
                "excludes_zero": False, "molecules": 0}
    d = np.array([np.mean(v) for v in diff.values()])
    rng = np.random.default_rng(seed)
    boot = np.array([np.mean(d[rng.integers(0, len(d), len(d))]) for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0), "molecules": int(len(d))}


def collect(name):
    runs = []
    for seed in SEEDS[name]:
        path = result_file(name, seed)
        if os.path.exists(path):
            runs.append(with_references(read_json(path)))
    return runs


def _pair(p, nd=4):
    return (f"{p['mean']:+.{nd}f} [{p['low']:+.{nd}f}, {p['high']:+.{nd}f}]"
            + ("" if p["excludes_zero"] else " (includes zero)"))


def _mean_mae(runs, key):
    v = [r["models"][key]["mae"] for r in runs if key in r["models"]]
    return float(np.mean(v)) if v else float("nan")


def _std_mae(runs, key):
    v = [r["models"][key]["mae"] for r in runs if key in r["models"]]
    return float(np.std(v)) if v else float("nan")


def _mean_r2(runs, key):
    v = [r["models"][key]["r2"] for r in runs if key in r["models"]]
    return float(np.mean(v)) if v else float("nan")


# --------------------------------------------------------------------------------- the report
COMPAS_PAIRS = (
    (SPACE, ND14A_BEST, "1 (the gate)"), (SPACE, ND14A_LINEAR, "2"), (SPACE, DEVICE, "3"),
    (SPACE, PATHS, "4"), (SPACE, SECOND, "5 (the noise of one training)"),
    (SPACE, ND1_BEST, "extra"), (PATHS, ND14A_BEST, "extra"), (PATHS, DEVICE, "extra"))


def summarise():
    out = {"sets": {}}
    for name in SETS:
        runs = collect(name)
        if not runs:
            continue
        pairs = {}
        for a, b, tag in COMPAS_PAIRS:
            if all(a in r["models"] and b in r["models"] for r in runs[:1]) or name != "compas-1D":
                p = paired(runs, a, b)
                if p["molecules"]:
                    pairs[f"{a} | {b}"] = {"tag": tag, **p}
        out["sets"][name] = {"runs": len(runs), "pairs": pairs,
                             "mae": {k: _mean_mae(runs, k) for k in runs[0]["models"]}}
    comp = out["sets"].get("compas-1D")
    gate = None
    if comp:
        g = comp["pairs"].get(f"{SPACE} | {ND14A_BEST}")
        gate = {"found": bool(g), "better": bool(g and g["excludes_zero"] and g["mean"] < 0),
                "difference": g}
    out["gate"] = gate
    out["met"] = bool(gate and gate["better"] and comp["runs"] == len(SEEDS["compas-1D"]))
    return out


def report_lines():
    comp = collect("compas-1D")
    lines = ["# A transformer on the atoms, without superposition (plan item ND4d)", ""]
    lines += ["The transformer reads the elements and the distances between atoms. It needs no frame "
              "and has no co-field. Every error is on the same test molecules as the models of "
              "items ND1 and ND14a, whose errors are copied from their result files.", ""]
    if comp:
        keys = [SPACE, PATHS, SECOND, ND14A_BEST, ND14A_LINEAR, "ND14a: fixed amplitudes, layer",
                "ND14a: fixed amplitudes", DEVICE, ND1_BEST, "ND1: CMF kernel, Gaussian layer",
                "ND1: CMF kernel", "ND1: fingerprint"]
        lines += [f"## COMPAS-1D ({comp[0]['n']} molecules, {len(comp)} splits, "
                  f"{comp[0]['n_train']} training molecules each)", "",
                  "The gap between the highest occupied and the lowest unoccupied orbital, in eV. "
                  "Mean and standard deviation over the splits.", "",
                  "| Model | Test R² | Mean absolute error, eV |", "|---|---:|---:|"]
        for k in keys:
            if any(k in r["models"] for r in comp):
                n = sum(k in r["models"] for r in comp)
                lines.append(f"| {k}{'' if n == len(comp) else f' ({n} split)'} | "
                             f"{_mean_r2(comp, k):+.3f} | {_mean_mae(comp, k):.4f} ± "
                             f"{_std_mae(comp, k):.4f} |")
        lines += ["", "### Paired differences on COMPAS-1D", "",
                  "Difference of the absolute error on the same test molecules, in eV, with a 95 % "
                  "bootstrap interval. A negative value means that the first model has the "
                  "smaller error.", "",
                  "| Comparison | First model | Second model | Difference, eV |", "|---|---|---|---:|"]
        for a, b, tag in COMPAS_PAIRS:
            p = paired(comp, a, b)
            if p["molecules"]:
                lines.append(f"| {tag} | {a} | {b} | {_pair(p)} |")
        t = [r["trained"][SPACE] for r in comp if SPACE in r["trained"]]
        lines += ["", f"A training of the transformer took {np.mean([x['seconds'] for x in t]):.0f} "
                  f"seconds on average ({np.mean([x['best_epoch'] for x in t]):.0f} epochs to the "
                  f"best state, {t[0]['weights']} weights).", ""]
    tune = tune_rows()
    if tune:
        lines += ["## The sizes", "",
                  "Chosen on the validation rows of the first split only. The test rows were not "
                  "read.", "", "| Set | Width | Layers | Dropout | Validation error, eV | "
                  "Chosen |", "|---|---:|---:|---:|---:|---|"]
        for key in ("compas-1D", "series"):
            if key in tune:
                for r in tune[key]["grid"]:
                    c = r["config"]
                    lines.append(f"| {tune[key]['set']} | {c['dim']} | {c['layers']} | "
                                 f"{c.get('dropout', 0.0)} | {r['valid_mae']:.4f} | "
                                 f"{'yes' if r['config'] == tune[key]['chosen'] else ''} |")
        lines.append("")
    if os.path.exists(CURVE_FILE):
        curve = read_json(CURVE_FILE)
        ref = {}
        if comp:
            r0 = [r for r in comp if r["seed"] == 0][0]
            ref = {k: r0["models"][k]["mae"] for k in (ND14A_BEST, ND14A_LINEAR, DEVICE)
                   if k in r0["models"]}
            full = {k: r0["models"][k]["mae"] for k in (SPACE, PATHS) if k in r0["models"]}
        lines += ["## Learning curve on the first split of COMPAS-1D", "",
                  "One training for each size; the training part is a random part of the 6,074 "
                  "molecules. Test error in eV.", "",
                  "| Training molecules | Transformer, 3D distances | Transformer, bond paths |",
                  "|---:|---:|---:|"]
        for n in sorted(curve, key=int):
            lines.append(f"| {n} | {curve[n][SPACE]['mae']:.4f} | {curve[n][PATHS]['mae']:.4f} |"
                         if SPACE in curve[n] and PATHS in curve[n] else
                         f"| {n} | {curve[n].get(SPACE, {}).get('mae', float('nan')):.4f} | "
                         f"{curve[n].get(PATHS, {}).get('mae', float('nan')):.4f} |")
        if comp:
            lines.append(f"| 6074 (the split of the table above) | {full.get(SPACE, float('nan')):.4f} | "
                         f"{full.get(PATHS, float('nan')):.4f} |")
            lines += ["", "On the same split, trained on all 6,074 molecules: "
                      + ", ".join(f"{k} {v:.4f}" for k, v in ref.items()) + "."]
            for k, v in ref.items():
                best = [int(n) for n in sorted(curve, key=int)
                        if SPACE in curve[n] and curve[n][SPACE]["mae"] <= v]
                lines.append(f"The smallest training part for which the transformer with 3D distances "
                             f"has an error not above that of {k} (trained on all 6,074 "
                             f"molecules): {best[0]} molecules." if best else
                             f"The transformer with 3D distances, trained on at most "
                             f"{max(int(n) for n in curve)} molecules, has an error above that of "
                             f"{k} (trained on all 6,074 molecules).")
        lines.append("")
    series = [(n, collect(n)) for n in SUTHERLAND]
    series = [(n, r) for n, r in series if r]
    if series:
        lines += ["## The eight Sutherland series", "",
                  "Test R² (mean over the splits), and the paired difference of the absolute "
                  "error in the units of the activity, with a 95 % bootstrap interval.", "",
                  "| Series | Splits | Molecules | Transformer, 3D distances | Transformer, bond "
                  "paths | ND14a, learned, with neighbours | 3D against ND14a | 3D against bond "
                  "paths |", "|---|---:|---:|---:|---:|---:|---|---|"]
        for n, runs in series:
            a = paired(runs, SPACE, ND14A_LINEAR)
            b = paired(runs, SPACE, PATHS)
            lines.append(f"| {n} | {len(runs)} | {runs[0]['n']} | {_mean_r2(runs, SPACE):+.3f} | "
                         f"{_mean_r2(runs, PATHS):+.3f} | {_mean_r2(runs, ND14A_LINEAR):+.3f} | "
                         f"{_pair(a, 3) if a['molecules'] else '-'} | "
                         f"{_pair(b, 3) if b['molecules'] else '-'} |")
        means = {k: np.mean([_mean_r2(r, k) for _n, r in series])
                 for k in (SPACE, PATHS, ND14A_LINEAR)}
        lines += ["", "Mean test R² over the series: " + ", ".join(
            f"{k} {v:+.3f}" for k, v in means.items()) + "."]
    out = summarise()
    if out["gate"] and out["gate"]["found"]:
        g = out["gate"]["difference"]
        lines += ["", "## The gate", "",
                  f"The transformer with 3D distances against {ND14A_BEST} on COMPAS-1D: "
                  f"{_pair(g)} eV.", "",
                  f"**Gate of item ND4d: {'met' if out['met'] else 'not met'}.** "
                  + ("The transformer is below the best field model and the interval excludes "
                     "zero." if out["met"] else
                     "The interval does not exclude zero in favour of the transformer.")]
    return lines


def write_table():
    os.makedirs(RESULTS, exist_ok=True)
    text = "\n".join(report_lines()) + "\n"
    path = os.path.join(RESULTS, "table.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    write_json(os.path.join(RESULTS, "transformer3d.json"), summarise())
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--stage", choices=["pack", "tune", "train", "curve"])
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--index", type=int, default=None, help="tune: only this size of the grids")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    sets = tuple(a.sets) if a.sets else SETS
    if a.stage == "pack":
        pack_stage(sets)
    elif a.stage == "tune":
        tune_stage(a.index)
    elif a.stage == "train":
        train_stage(sets, a.seeds, a.force)
    elif a.stage == "curve":
        curve_stage()
    if a.report or a.stage is None:
        log(f"table: {write_table()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

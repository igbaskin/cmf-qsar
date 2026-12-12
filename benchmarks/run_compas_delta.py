#!/usr/bin/env python
"""
The HOMO-LUMO gap of polybenzenoid hydrocarbons from the GFN2-xTB gap: what the fields add to the
correction, against cheap references (the companion of tutorial 35).

`run_compas.py` (the study "A frame by rule" in the manual) found that a straight line in the
GFN2-xTB gap already predicts the DFT gap of COMPAS-1D to 0.036 eV (mean absolute error), better
than any field model of the gap itself. It then fitted the fields to what the line leaves
(delta-learning: the target is the DFT gap minus the line, the line fitted on the training part
of each split) and reached 0.018 eV with the Gaussian kernel layer. Two things were not measured
there, and this script measures them on the same splits.

1. **The cheap references of the remainder.** A field model of the remainder must beat a model
   of the remainder that needs no field: a ridge regression on the counts of atom classes, ring
   classes, Clar sextets and the sum of the HOMA indices (the counts that the indicator and
   ring fields reduce to when their attenuation goes to zero), a Gaussian kernel on the same
   counts, and a random forest on the counts and on the RDKit descriptors.
2. **The edge of the attenuation grid.** In the stored delta runs the attenuation 0.1 A^-2, the
   lowest of the grid (0.1 to 5), was chosen for several groups in every split. Here the field
   model of the remainder is fitted again with the wider grid of the resolution stage, 0.02 to
   20 A^-2 (`run_compas.ALPHAS_EXT`), everything else as before.

The splits are those of `run_compas.py`: three random splits (80/10/10, seeds 0 to 2) and three
size splits (train on molecules of fewer than N rings, test on those of N rings, N = 8, 9, 10).
A reference chooses its settings on the training part only: the ridge and the width of the
Gaussian kernel by five-fold cross-validation on a subsample of 2,500 training molecules (the
subsample the field search uses), then the ridge again on the whole training part. Every model
predicts the same test molecules, so the comparison is paired: the difference of the mean
absolute errors with a 95 % interval from a bootstrap over the test molecules.

Usage
-----
    python benchmarks/run_compas_delta.py --stage control      # size8 on the stored grid, 1 min
    python benchmarks/run_compas_delta.py --stage references   # the cheap references, 14 min
    python benchmarks/run_compas_delta.py --stage fields       # all six splits, 71 min
    python benchmarks/run_compas_delta.py --report             # rebuild the table

The control stage fits size8 again on the grid of the study and checks that the test predictions
are those stored by `run_compas.py` (they were: the largest difference was 0). Its file
`control_size8.json` is not kept in the repository.

The field stage needs the kernels that `run_compas.py --stage kernels` and `--stage resolution`
leave in `benchmarks/cache/compas/kernels` (all attenuations of `ALPHAS_EXT`), and the xTB table
COMPAS-1x in `benchmarks/cache/compas`. One field process holds about 5 GB.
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

import run_compas as RC  # noqa: E402
from cmfqsar import pbh  # noqa: E402
from cmfqsar.model import _kfold_indices, krr_fit  # noqa: E402

SET = "1D"
GROUPS = "ABCDE"
SPLITS = ("random0", "random1", "random2", "size8", "size9", "size10")
RESULTS = os.path.join(HERE, "results", "compas_delta")
#: widths of the Gaussian kernel on the standardised counts, in units of the median distance
WIDTHS = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
RIDGES = (1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)
N_BOOT = 2000


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def path(name: str) -> str:
    return os.path.join(RESULTS, name)


def rounded(obj, digits: int = 5):
    """The same structure with every float rounded (numpy arrays become lists)."""
    if isinstance(obj, dict):
        return {k: rounded(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(v, digits) for v in obj]
    if isinstance(obj, np.ndarray):
        return rounded(obj.tolist(), digits)
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), digits)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save(obj, name: str) -> None:
    """A compact JSON file (no indentation), so that the per-molecule lists stay small."""
    os.makedirs(RESULTS, exist_ok=True)
    with open(path(name), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, separators=(",", ":"), default=RC._json_default)
        fh.write("\n")


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def load():
    """The molecules, the DFT and xTB gaps, the counts and the splits of COMPAS-1D."""
    ds, meta = RC.load_prepared(SET)
    gap = np.asarray(meta["gap"], float)
    gx = RC.xtb_gaps(SET, meta["names"])
    if gx is None:
        raise SystemExit("the GFN2-xTB gaps (COMPAS-1x) are not in benchmarks/cache/compas")
    counts = np.array([pbh.count_features(m, homa=True) for m in ds.mols], float)
    splits = RC.jload(RC.results_path(SET, "splits"))
    return ds, meta, gap, gx, counts, splits


def standardise(X: np.ndarray, tr: np.ndarray) -> np.ndarray:
    mean, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
    return (X - mean) / np.where(sd > 0, sd, 1.0)


# --------------------------------------------------------------------------- #
# The cheap references
# --------------------------------------------------------------------------- #

def _cv_ridge_linear(X, y, folds, ridges=RIDGES):
    best = None
    for lam in ridges:
        pred = np.zeros(len(y))
        for f in folds:
            rest = np.setdiff1d(np.arange(len(y)), f)
            A = np.c_[X[rest], np.ones(len(rest))]
            P = np.diag(np.r_[np.full(X.shape[1], lam), 0.0])
            w = np.linalg.solve(A.T @ A + P, A.T @ y[rest])
            pred[f] = np.c_[X[f], np.ones(len(f))] @ w
        err = float(np.sqrt(np.mean((pred - y) ** 2)))
        if best is None or err < best[0]:
            best = (err, lam)
    return best[1]


def ridge_counts(Z, y, tr, te, seed):
    """Ridge regression with an intercept on the standardised counts; ridge by 5-fold CV."""
    lam = _cv_ridge_linear(Z[tr], y[tr], _kfold_indices(len(tr), RC.FOLDS, seed))
    A = np.c_[Z[tr], np.ones(len(tr))]
    P = np.diag(np.r_[np.full(Z.shape[1], lam), 0.0])
    w = np.linalg.solve(A.T @ A + P, A.T @ y[tr])
    return np.c_[Z[te], np.ones(len(te))] @ w, {"ridge": lam}


def _sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def gauss_counts(Z, y, tr, te, seed):
    """Kernel ridge regression with a Gaussian kernel on the standardised counts.

    The width (relative to the median squared distance of the subsample) and the ridge are
    chosen by 5-fold CV on the subsample of 2,500 training molecules that the field search uses;
    the ridge is then chosen again by 5-fold CV on the whole training part.
    """
    rng = np.random.RandomState(seed)
    sub = np.sort(rng.choice(tr, size=min(RC.SUBSAMPLE, len(tr)), replace=False))
    D_sub = _sqdist(Z[sub], Z[sub])
    med = float(np.median(D_sub[np.triu_indices(len(sub), 1)]))
    folds_sub = _kfold_indices(len(sub), RC.FOLDS, seed)
    best = None
    for w in WIDTHS:
        K = np.exp(-D_sub / (w * med))
        lam, err, _ = RC.best_lambda(K, y[sub], folds_sub, RIDGES)
        if best is None or err < best[0]:
            best = (err, w)
    width = best[1]
    K_tr = np.exp(-_sqdist(Z[tr], Z[tr]) / (width * med))
    lam, _err, _ = RC.best_lambda(K_tr, y[tr], _kfold_indices(len(tr), RC.FOLDS, seed), RIDGES)
    a, b = krr_fit(K_tr, y[tr], lam)
    del K_tr
    pred = np.exp(-_sqdist(Z[te], Z[tr]) / (width * med)) @ a + b
    return pred, {"width": width, "ridge": lam}


def forest(X, y, tr, te, seed):
    from sklearn.ensemble import RandomForestRegressor
    rf = RandomForestRegressor(n_estimators=300, n_jobs=4, random_state=seed)
    rf.fit(X[tr], y[tr])
    return rf.predict(X[te]), {"trees": 300}


def references() -> dict:
    t0 = time.time()
    ds, meta, gap, gx, counts, splits = load()
    log(f"{len(gap)} molecules, {counts.shape[1]} counts ({time.time() - t0:.0f} s)")
    X_desc, desc_names = RC.descriptor_matrix(ds.mols)
    log(f"{len(desc_names)} RDKit descriptors ({time.time() - t0:.0f} s)")
    out = {"count_names": list(pbh.count_names(homa=True)), "n_descriptors": len(desc_names),
           "splits": {}}
    for sname in SPLITS:
        sp = splits[sname]
        tr, te = np.asarray(sp["train"], int), np.asarray(sp["test"], int)
        seed = int(sp["seed"])
        delta, (slope, icpt) = RC.delta_target(gap, gx, tr)
        Z = standardise(counts, tr)
        rec = {"line": {"slope": slope, "intercept": icpt}, "test": te.tolist(),
               "y_test": [round(float(v), 5) for v in gap[te]],
               "line_test": [round(float(v), 5) for v in slope * gx[te] + icpt],
               "models": {}}
        runs = {"xTB line + ridge on the counts": lambda: ridge_counts(Z, delta, tr, te, seed),
                "xTB line + Gaussian kernel on the counts":
                    lambda: gauss_counts(Z, delta, tr, te, seed),
                "xTB line + random forest on the counts": lambda: forest(counts, delta, tr, te, seed),
                "xTB line + random forest on the RDKit descriptors":
                    lambda: forest(X_desc, delta, tr, te, seed)}
        for name, run in runs.items():
            t1 = time.time()
            pred, settings = run()
            rec["models"][name] = {"pred_delta": [round(float(v), 5) for v in pred], "settings": settings,
                                   "seconds": round(time.time() - t1, 1)}
            mae = float(np.mean(np.abs(delta[te] - pred)))
            log(f"{sname} {name}: MAE {mae:.4f} eV {settings} ({time.time() - t1:.0f} s)")
        out["splits"][sname] = rec
        save(out, "references.json")
    return out


# --------------------------------------------------------------------------- #
# The field model of the remainder, on the wider attenuation grid
# --------------------------------------------------------------------------- #

def field_runs(split_names: Sequence[str], alphas=RC.ALPHAS_EXT, out_name="fields_wide_{}.json",
               max_loaded: int = 6) -> dict:
    """The delta field model of every split, each split in its own file (so that two processes
    can run different splits at once)."""
    RC.check_krr_equivalence()
    ds, meta = RC.load_prepared(SET)
    gap = np.asarray(meta["gap"], float)
    gx = RC.xtb_gaps(SET, meta["names"])
    splits = RC.jload(RC.results_path(SET, "splits"))
    store = RC.KernelStore(SET, max_loaded=max_loaded)
    done = {}
    for sname in split_names:
        key = f"{RC.DELTA}|{GROUPS}|{sname}"
        p = path(out_name.format(sname))
        if os.path.isfile(p):
            done.update(RC.jload(p))
            continue
        split = dict(splits[sname], name=sname)
        y, line = RC.delta_target(gap, gx, np.asarray(split["train"], int))
        res = RC.evaluate_set(store, GROUPS, split, y, target=RC.DELTA, alphas=alphas,
                              layer="gauss")
        res["y_test"] = y[np.asarray(split["test"], int)]
        res["xtb_line"] = {"slope": line[0], "intercept": line[1]}
        # the search trace is long; the chosen settings and the predictions are what is used
        res.pop("search_trace", None)
        done[key] = res
        save(rounded({key: res}, 6), os.path.basename(p))
        c = res["configs"][res["chosen"]]
        log(f"{key}: {res['chosen']} alphas {c['alphas']} gamma {c['gamma']} lam {c['lam']:g} "
            f"test MAE {c['test']['mae']:.4f} RMSE {c['test']['rmse']:.4f} ({res['seconds']:.0f} s)")
    return done


def control() -> None:
    """size8 on the stored grid: the stored result must come back (and the run is timed)."""
    t0 = time.time()
    res = field_runs(["size8"], alphas=RC.ALPHAS, out_name="control_{}.json")
    key = f"{RC.DELTA}|{GROUPS}|size8"
    new = res[key]
    old = RC.jload(RC.results_path(SET, f"fields_{GROUPS}"))[key]
    a = np.asarray(new["configs"][new["chosen"]]["y_test_pred"])
    b = np.asarray(old["configs"][old["chosen"]]["y_test_pred"])
    log(f"control size8: chosen {new['chosen']} (stored {old['chosen']}), largest difference of "
        f"the test predictions {np.max(np.abs(a - b)):.2e} eV, {time.time() - t0:.0f} s "
        f"(stored run {old['seconds']:.0f} s)")


# --------------------------------------------------------------------------- #
# Comparison and report
# --------------------------------------------------------------------------- #

def _settings(r: dict) -> dict:
    c = r["configs"][r["chosen"]]
    return {"chosen": r["chosen"], "alphas": c["alphas"], "gamma": c["gamma"], "lam": c["lam"],
            "pred_delta": np.asarray(c["y_test_pred"], float)}


def stored_fields(name: str = "fields_wide_{}.json") -> Dict[str, dict]:
    """The test predictions of the remainder by the field model, per split: the model of the
    study (the grid 0.1-5 of run_compas.py) and, where it has run, the same model on the wide
    grid 0.02-20."""
    old = RC.jload(RC.results_path(SET, f"fields_{GROUPS}"))
    out = {}
    for s in SPLITS:
        key = f"{RC.DELTA}|{GROUPS}|{s}"
        if key not in old:
            continue
        new = RC.jload(path(name.format(s))) if os.path.isfile(path(name.format(s))) else {}
        out[s] = {"stored": _settings(old[key]),
                  "wide": _settings(new[key]) if key in new else None}
    return out


def paired(err_a: np.ndarray, err_b: np.ndarray, seed: int = 0) -> dict:
    """Mean of |err_a| minus mean of |err_b|, with a bootstrap interval over the molecules."""
    d = np.abs(err_a) - np.abs(err_b)
    rng = np.random.RandomState(seed)
    boots = np.array([d[rng.randint(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
    return {"mean": float(d.mean()), "lo": float(np.percentile(boots, 2.5)),
            "hi": float(np.percentile(boots, 97.5))}


FIELD = "xTB line + fields of the remainder (Gaussian layer)"
FIELD_WIDE = "the same fields, attenuation grid widened to 0.02-20"
LINE = "xTB line alone"


def summary() -> dict:
    refs = RC.jload(path("references.json"))
    fields_ = stored_fields()
    out = {"splits": {}, "fields": {}, "fields_pred": {}}
    for s in SPLITS:
        if s not in refs["splits"] or s not in fields_:
            continue
        r = refs["splits"][s]
        y, line = np.asarray(r["y_test"]), np.asarray(r["line_test"])
        preds = {LINE: line}
        for name, m in r["models"].items():
            preds[name] = line + np.asarray(m["pred_delta"])
        preds[FIELD] = line + fields_[s]["stored"]["pred_delta"]
        if fields_[s]["wide"] is not None:
            preds[FIELD_WIDE] = line + fields_[s]["wide"]["pred_delta"]
        err = {k: v - y for k, v in preds.items()}
        rows = {k: {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e * e)))}
                for k, e in err.items()}
        refs_only = [k for k in preds if k not in (FIELD, FIELD_WIDE, LINE)]
        best_ref = min(refs_only, key=lambda k: rows[k]["mae"])
        diffs = {k: paired(err[FIELD], err[k]) for k in [LINE] + refs_only}
        grid_change = paired(err[FIELD_WIDE], err[FIELD]) if FIELD_WIDE in err else None
        out["splits"][s] = {"n_test": len(y), "models": rows, "best_reference": best_ref,
                            "field_minus": diffs, "wide_minus_stored_grid": grid_change,
                            "settings": {k: m["settings"] for k, m in r["models"].items()}}
        out["fields"][s] = {g: ({k: v for k, v in f.items() if k != "pred_delta"}
                                if f is not None else None) for g, f in fields_[s].items()}
        # the field model's prediction of the remainder on the test part, for the tutorial
        out["fields_pred"][s] = [round(float(v), 5) for v in fields_[s]["stored"]["pred_delta"]]
    return out


def report(p: Optional[str] = None) -> str:
    lines = ["# The gap of polybenzenoid hydrocarbons from the GFN2-xTB gap: cheap references of "
             "the correction (tutorial 35)", ""]
    if os.path.isfile(path("references.json")):
        d = summary()
        if p is None:                       # a test writes its table elsewhere and no summary
            save(d, "summary.json")
        lines += ["COMPAS-1D, 8,678 molecules. Every model is the straight line in the GFN2-xTB "
                  "gap (fitted on the training part) plus a model of what the line leaves. Mean "
                  "absolute error on the test part, in meV (1 meV = 0.001 eV). Random splits "
                  "80/10/10; a size split trains on molecules of fewer than N rings and tests on "
                  "those of N rings.", "",
                  "| Model | " + " | ".join(d["splits"]) + " |",
                  "|---|" + "---:|" * len(d["splits"])]
        names: List[str] = []
        for v in d["splits"].values():
            names += [n for n in v["models"] if n not in names]
        for nm in names:
            lines.append(f"| {nm} | " + " | ".join(
                f"{v['models'][nm]['mae'] * 1000:.1f}" if nm in v["models"] else "not run"
                for v in d["splits"].values()) + " |")
        lines += ["", "## The fields against each reference", "",
                  "Mean absolute error of the field model minus that of the reference, in meV, "
                  "with a 95 % bootstrap interval over the test molecules. Below zero: the "
                  "fields are better.", "",
                  "| Reference | " + " | ".join(d["splits"]) + " |",
                  "|---|" + "---|" * len(d["splits"])]
        for nm in [n for n in names if n not in (FIELD, FIELD_WIDE)]:
            lines.append(f"| {nm} | " + " | ".join(
                "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(1000 * v["field_minus"][nm][k]
                                                      for k in ("mean", "lo", "hi")))
                for v in d["splits"].values()) + " |")
        lines += ["", "## The attenuation grid of the field model", "",
                  "| Split | Grid | Configuration | Attenuation per group (A^-2) | Layer width "
                  "| Ridge | Wide grid minus stored grid, MAE in meV |",
                  "|---|---|---|---|---|---|---|"]
        for s, both in d["fields"].items():
            g = d["splits"][s]["wide_minus_stored_grid"]
            for grid, f in (("0.1-5 (the study)", both["stored"]), ("0.02-20", both["wide"])):
                if f is None:
                    lines.append(f"| {s} | {grid} | not run | | | | |")
                    continue
                al = ", ".join(f"{k} {v:g}" for k, v in f["alphas"].items())
                gm = "-" if f["gamma"] is None else f"{f['gamma']:g}"
                ch = ("{:+.1f} [{:+.1f}, {:+.1f}]".format(*(1000 * g[k] for k in ("mean", "lo", "hi")))
                      if grid == "0.02-20" and g is not None else "")
                lines.append(f"| {s} | {grid} | {f['chosen']} | {al} | {gm} | {f['lam']:g} | {ch} |")
        lines += ["", "Settings of the references (chosen on the training part):", ""]
        for s, v in d["splits"].items():
            st = "; ".join(f"{k.replace('xTB line + ', '')}: " + ", ".join(
                f"{a} {b:g}" for a, b in st_.items()) for k, st_ in v["settings"].items())
            lines.append(f"* {s}: {st}")
        lines.append("")
    text = "\n".join(lines)
    p = p or path("table.md")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("control", "references", "fields"))
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    ap.add_argument("--report", action="store_true", help="only rebuild the table")
    args = ap.parse_args(argv)
    if args.stage == "control":
        control()
        return 0
    if args.stage == "references":
        references()
    elif args.stage == "fields":
        field_runs(args.splits)
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

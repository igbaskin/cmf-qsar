#!/usr/bin/env python
"""
Guests of synthetic cavity hosts: do the CMF fields predict binding, and does a water probe help?
(plan item SC4)

Plan item SC4 asked for a second host family, prepared with the medium, the counter-ion and the
stoichiometry as columns, and for a first run that includes the water probe field "so that its
value is settled by measurement and not by argument".  ``examples/make_hostguest_examples.py``
builds the tables (eight hosts, 87 guests, from the SAMPL6 to SAMPL9 answer sheets).  This script
measures them.

The data are small.  The largest host has 16 guests and the smallest has 4.  A model of one host
cannot be judged on 4 to 16 guests with any power, so the guests of all eight hosts are modelled
together and judged together.  This is pre-registered below, together with what the data can and
cannot decide.

The models
----------
Every model is a kernel ridge regression on a kernel between guests (ridge 0.1, fixed before the
run, no choice by the data).  Six models are compared:

  mean         the mean of the other guests of the same host.  No model: the floor.
  size         the mean of the same host plus a straight line in the number of heavy atoms
               (hydrogens left out), fitted on the training guests of all hosts.  A cavity binds
               a larger guest more strongly, so this is the one-number baseline that the fields
               have to beat.
  counts       the cosine kernel of atom-type counts (``cmfqsar.chemotypes.count_kernel``).
  fields       the rotation-invariant autocorrelation kernel (``cmfqsar.invariant``) of the five
               fields (electrostatic, steric, hydrophobic, hydrogen-bond acceptor and donor),
               distance range 8 angstrom, width 0.5 angstrom, field width alpha 0.5: the settings
               of ND9.
  fields+water the same kernel with the GRID-like water probe field added (``cmfqsar.probes``,
               4 Gaussian terms per atom).
  water        the water probe field alone.

Two ways to hold a guest out
----------------------------
* **pooled** (the main measurement).  One model for all hosts.  Hold one guest out.  The target of
  every training guest is its log K minus the mean of the training guests of its own host, so a
  host's overall level (a different medium, a different cavity) is removed.  The held-out guest is
  predicted as the mean of the training guests of its host plus the model.  This assumes that what
  makes a guest bind well is shared between the hosts, which is a strong assumption and is the
  thing that is tested.
* **within host**.  One model per host, trained on the other guests of that host only.  It needs
  no assumption about other hosts and has 3 to 15 training guests.

Hydrogens are added to every guest and one conformer is made (ETKDG, seed 0), as in
``run_cyclodextrin.py``.  The guest is written in the charge state of the medium (see the
preparation script).  The hosts are not in the model: they enter only as the offset of each host.

The pre-registered gate
-----------------------
The statistic is the mean squared error of the held-out guests of the pooled measurement (log10 K
squared).  A difference between two models is the mean of the paired differences of the squared
errors, with a 95 % interval from resampling the guests 5,000 times (the same guests in both
models).

1. **Water probe.**  The water probe *helps* if the interval of
   MSE(fields+water) - MSE(fields) lies entirely below zero.  It does *not help* if the interval
   lies entirely inside the margin of +/- 10 % of MSE(fields) (the data then show that any
   difference is small).  Otherwise the answer is *not resolved*.  The same rule is applied to the
   within-host measurement and reported, but only the pooled one decides.
2. **Fields against the one-number baseline.**  The fields are *better than size* if the interval
   of MSE(fields) - MSE(size) lies entirely below zero.

SC4 has no gain gate of its own; the item says the water probe is to be settled by measurement.
The data may leave it unsettled, and that is a result.  By rule 6 of the development plan the
tables are prepared by script; by rule 5 a probe that is not shown to help stays an option.

Also reported (not part of the gate): the share of the error of the host mean that a model
removes, and the result for ridge 0.01 and 1.

A rank correlation inside each host was planned as a second reported figure and was dropped
after the first run, before any decision depended on it: with a guest held out, the prediction
"mean of the other guests of the host" is lower exactly when the guest's own value is higher, so
the host mean has a rank correlation of -1.00 by construction and every other model is pulled
the same way.  The number cannot be read, so it is not shown.

Usage
-----
    python benchmarks/run_hostguest.py                  # measure (a few minutes)
    python benchmarks/run_hostguest.py --report         # results/hostguest/table.md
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

from rdkit import RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

DATA = os.path.join(ROOT, "examples", "hostguest")
RESULTS = os.path.join(HERE, "results", "hostguest")

#: file name, short label
SETS = [("octa_acid.csv", "OA"), ("temoa.csv", "TEMOA"), ("exo_octa_acid.csv", "exo-OA"),
        ("teetoa.csv", "TEETOA"), ("cb8.csv", "CB8"), ("cb8_drugs.csv", "CB8 drugs"),
        ("trimertrip.csv", "TrimerTrip"), ("wp6.csv", "WP6")]
FIELDS = ["electrostatic", "steric", "hydrophobic", "hba", "hbd"]
ALPHA = 0.5
D_MAX = 8.0
SIGMA = 0.5
LAM = 0.1
LAM_SENSITIVITY = (0.01, 1.0)
MODELS = ("mean", "size", "counts", "fields", "fields+water", "water")
DRAWS = 5000
MARGIN = 0.10                  # of MSE(fields), for "does not help"


def log(msg):
    print(msg, flush=True)


def load_guests():
    """All guests: (mols, names, y, host index, heavy-atom counts)."""
    from cmfqsar.dataio import load_dataset
    mols, names, y, host = [], [], [], []
    for h, (fname, _) in enumerate(SETS):
        ds = load_dataset(os.path.join(DATA, fname))
        act = np.asarray(ds.activity, float)
        for m, n, a in zip(ds.mols, ds.names, act):
            if np.isfinite(a):
                mols.append(m)
                names.append(n)
                y.append(float(a))
                host.append(h)
    heavy = np.array([m.GetNumHeavyAtoms() for m in mols], float)
    return mols, names, np.asarray(y), np.asarray(host), heavy


def kernels(mols, names):
    """The cosine kernels of the models that have one."""
    from cmfqsar.chemotypes import count_kernel
    from cmfqsar.fields import FieldSet, build_fields
    from cmfqsar.invariant import AutocorrelationSpec, autocorrelation_kernel, feature_matrix

    spec = AutocorrelationSpec(d_max=D_MAX, sigma=SIGMA)
    out = {"counts": count_kernel(mols, names)}
    for key, probes, phys in (("fields", (), FIELDS), ("fields+water", ("water",), FIELDS),
                              ("water", ("water",), [])):
        fs = FieldSet.create(physchem=phys, alpha=ALPHA, probes=probes, charge_model="gasteiger",
                             param_scheme="rdkit")
        mf = [build_fields(m, fs, n) for m, n in zip(mols, names)]
        X = feature_matrix(mf, spec, fieldset=fs)
        out[key] = autocorrelation_kernel(X, n_bins=spec.n_bins)
        log(f"  kernel {key}: {X.shape[1]} features")
    return out


def krr(K, rows_train, rows_test, resid, lam):
    """Kernel ridge prediction of the residuals `resid` (aligned with rows_train)."""
    Ktt = K[np.ix_(rows_train, rows_train)]
    alpha = np.linalg.solve(Ktt + lam * np.eye(len(rows_train)), resid)
    return K[np.ix_(rows_test, rows_train)] @ alpha


def loo(model, y, host, heavy, K, lam, within):
    """Leave-one-guest-out predictions for one model."""
    n = len(y)
    pred = np.zeros(n)
    for i in range(n):
        if within:
            train = np.array([j for j in range(n) if host[j] == host[i] and j != i])
        else:
            train = np.array([j for j in range(n) if j != i])
        base = {h: float(np.mean(y[train][host[train] == h])) for h in np.unique(host[train])}
        resid = y[train] - np.array([base[h] for h in host[train]])
        if host[i] not in base:                 # a host with one guest: no mean to give
            pred[i] = float(np.mean(y[train]))
            continue
        if model == "mean":
            pred[i] = base[host[i]]
        elif model == "size":
            x = heavy[train]
            xm = x.mean()
            # the offsets are removed per host, so the size is centred per host in the same way
            xc = x - np.array([np.mean(x[host[train] == h]) for h in host[train]])
            slope = float(xc @ resid / max(xc @ xc, 1e-9))
            xi = heavy[i] - float(np.mean(heavy[train][host[train] == host[i]]))
            pred[i] = base[host[i]] + slope * xi
        else:
            pred[i] = base[host[i]] + float(krr(K[model], train, np.array([i]), resid, lam)[0])
    return pred


def bootstrap_mean(d, draws=DRAWS, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"mean": float(d.mean()), "low": float(lo), "high": float(hi)}


def measure():
    t0 = time.time()
    mols, names, y, host, heavy = load_guests()
    log(f"{len(y)} guests in {len(SETS)} hosts")
    K = kernels(mols, names)
    out = {"n": int(len(y)), "hosts": [s[1] for s in SETS], "host": host.tolist(),
           "names": names, "y": y.tolist(), "lam": LAM, "settings": {
               "fields": FIELDS, "alpha": ALPHA, "d_max": D_MAX, "sigma": SIGMA},
           "predictions": {}}
    for lam in (LAM,) + LAM_SENSITIVITY:
        for within in (False, True):
            tag = f"{'within' if within else 'pooled'}_lam{lam:g}"
            out["predictions"][tag] = {m: loo(m, y, host, heavy, K, lam, within).tolist()
                                       for m in MODELS}
            log(f"  {tag} done ({time.time() - t0:.0f} s)")
    out["seconds"] = time.time() - t0
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "hostguest.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    log(f"written ({out['seconds']:.0f} s)")
    return out


def load_result():
    with open(os.path.join(RESULTS, "hostguest.json"), encoding="utf-8") as fh:
        return json.load(fh)


def verdict_water(diff, base_mse):
    if diff["high"] < 0:
        return "helps"
    if diff["low"] > -MARGIN * base_mse and diff["high"] < MARGIN * base_mse:
        return "does not help"
    return "not resolved"


def analyse(res, tag):
    y = np.asarray(res["y"])
    host = np.asarray(res["host"])
    P = {m: np.asarray(v) for m, v in res["predictions"][tag].items()}
    se = {m: (P[m] - y) ** 2 for m in MODELS}
    mse = {m: float(se[m].mean()) for m in MODELS}
    removed = {m: 1.0 - mse[m] / mse["mean"] for m in MODELS}
    water = bootstrap_mean(se["fields+water"] - se["fields"], seed=1)
    size = bootstrap_mean(se["fields"] - se["size"], seed=2)
    counts = bootstrap_mean(se["fields"] - se["counts"], seed=3)
    return {"mse": mse, "removed": removed, "water": water, "water_verdict": verdict_water(
        water, mse["fields"]), "vs_size": size, "vs_counts": counts, "se": se, "P": P}


def write_table():
    res = load_result()
    y = np.asarray(res["y"])
    host = np.asarray(res["host"])
    a = analyse(res, f"pooled_lam{LAM:g}")
    w = analyse(res, f"within_lam{LAM:g}")
    L = []
    L.append("# Guests of synthetic cavity hosts (plan item SC4)\n")
    L.append(f"{res['n']} guests of {len(res['hosts'])} hosts, from the SAMPL6 to SAMPL9 answer "
             "sheets (`examples/hostguest/`). Each guest is held out once. The error is the "
             "squared difference in log10 K between the prediction and the measurement; the host "
             "level is removed first (the mean of the training guests of the same host). "
             f"Ridge {LAM:g}, fixed before the run.\n")
    L.append("## Result: all hosts together, one model\n")
    L.append("| Model | Mean squared error | Root mean squared error | Share of the error "
             "of the host mean removed |\n|---|---:|---:|---:|")
    names = {"mean": "Mean of the host (no model)", "size": "Heavy-atom count, one line",
             "counts": "Atom-type counts", "fields": "Five fields",
             "fields+water": "Five fields and water probe", "water": "Water probe alone"}
    for m in MODELS:
        L.append(f"| {names[m]} | {a['mse'][m]:.3f} | {np.sqrt(a['mse'][m]):.3f} | "
                 f"{100 * a['removed'][m]:+.0f} % |")
    d = a["water"]
    L.append("")
    L.append("## The gate\n")
    L.append("| Question | Difference in mean squared error (95 % interval) | Rule | Answer |\n"
             "|---|---:|---|---|")
    L.append(f"| Water probe added to the five fields | {d['mean']:+.3f} "
             f"[{d['low']:+.3f}, {d['high']:+.3f}] | helps: interval below zero; does not help: "
             f"interval inside +/-{100 * MARGIN:.0f} % of the error of the five fields "
             f"(+/-{MARGIN * a['mse']['fields']:.3f}) | **{a['water_verdict']}** |")
    d = a["vs_size"]
    L.append(f"| Five fields against the heavy-atom count | {d['mean']:+.3f} "
             f"[{d['low']:+.3f}, {d['high']:+.3f}] | better: interval below zero | "
             f"**{'better' if d['high'] < 0 else 'not shown better'}** |")
    d = a["vs_counts"]
    L.append(f"| Five fields against atom-type counts (not part of the gate) | {d['mean']:+.3f} "
             f"[{d['low']:+.3f}, {d['high']:+.3f}] | | |")
    L.append("")
    L.append("## One model for each host (no assumption about the other hosts)\n")
    L.append("| Model | Mean squared error | Share of the error of the host mean removed |\n"
             "|---|---:|---:|")
    for m in MODELS:
        L.append(f"| {names[m]} | {w['mse'][m]:.3f} | {100 * w['removed'][m]:+.0f} % |")
    d = w["water"]
    L.append(f"\nWater probe added to the five fields, within host: {d['mean']:+.3f} "
             f"[{d['low']:+.3f}, {d['high']:+.3f}], **{w['water_verdict']}** (reported; only the "
             "pooled measurement decides).\n")
    L.append("## Host by host (all hosts together, one model)\n")
    L.append("| Host | Guests | log K range | Error of the host mean | Error of the heavy-atom "
             "count | Error of the five fields | Error of the five fields and water probe |\n"
             "|---|---:|---|---:|---:|---:|---:|")
    for h, label in enumerate(res["hosts"]):
        s = host == h
        L.append(f"| {label} | {int(s.sum())} | {y[s].min():.2f} to {y[s].max():.2f} | "
                 + " | ".join(f"{a['se'][m][s].mean():.3f}"
                              for m in ("mean", "size", "fields", "fields+water")) + " |")
    L.append("")
    L.append("## Other ridge values (mean squared error, all hosts together)\n")
    L.append("| Ridge | Five fields | Five fields and water probe | Heavy-atom count |\n"
             "|---:|---:|---:|---:|")
    for lam in (LAM,) + LAM_SENSITIVITY:
        b = analyse(res, f"pooled_lam{lam:g}")
        L.append(f"| {lam:g} | {b['mse']['fields']:.3f} | {b['mse']['fields+water']:.3f} | "
                 f"{b['mse']['size']:.3f} |")
    L.append("")
    sd = float(np.std(a["se"]["fields+water"] - a["se"]["fields"], ddof=1))
    L.append(f"For scale: the paired differences between the two field models have a standard "
             f"deviation of {sd:.3f}, so with {res['n']} guests a difference of about "
             f"{1.96 * sd / np.sqrt(res['n']):.3f} in the mean squared error is the smallest that "
             "this set can resolve.")
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "table.md")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print(path)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true", help="write results/hostguest/table.md")
    args = ap.parse_args(argv)
    if args.report:
        write_table()
        return
    measure()
    write_table()


if __name__ == "__main__":
    main()

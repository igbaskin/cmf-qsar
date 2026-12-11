#!/usr/bin/env python
"""
What the five field totals know about the critical micelle concentration, and whether the field
kernel adds anything to them. A reference for ``benchmarks/run_cmc.py``, added with the tutorial
``docs/tutorials/33_micelle_concentrations.ipynb``.

In ``run_cmc.py``, a Gaussian kernel on the five field totals is the best model when every
homologous series is held out (q2 0.613, against 0.516 for the invariant field kernel). A field
total is the sum of one field's weights over the atoms of the surfactant. The cosine
normalisation of the field kernel divides out the length of each row, and with it much of what
the totals say about the size of the molecule. This script asks three questions, with the
folds, the selection rule and the bootstrap of ``run_cmc.py``:

* Which of the five totals carry the result? Each total is left out in turn, and the hydrophobic
  total (which equals the Wildman-Crippen clogP) is also tried alone.
* Does the field kernel add anything to its own totals? The model **invariant + field totals**
  is the cosine field kernel plus h times the Gaussian kernel on the totals. In each block the
  field width and the totals width are those the single models chose there; only h and the ridge
  are chosen here, as for the other sums of ``run_cmc.py``.
* Do the class of the surfactant and its counterion add to the totals? The model **field totals
  + Klevens descriptors** adds h times the linear kernel of the Klevens descriptors.
* Does the field kernel add anything to the totals and the Klevens descriptors together? The
  model **invariant + field totals + Klevens descriptors** adds h2 times the Klevens kernel to the
  sum that **invariant + field totals** chose in each block; only h2 and the ridge are chosen.

The field kernels are read from the feature cache of ``run_cmc.py``, so run it first.

Usage
-----
    python benchmarks/run_cmc_totals.py            # about 30 minutes with the feature cache
    python benchmarks/run_cmc_totals.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from rdkit import Chem  # noqa: E402

from cmfqsar.fields import FieldSet, build_fields  # noqa: E402
from cmfqsar.model import r2_score, rmse  # noqa: E402

import run_cmc as C  # noqa: E402  (sets the widened grids in run_logp)
import run_logp as L  # noqa: E402
import run_resolution as RS  # noqa: E402

RESULTS = os.path.join(HERE, "results", "cmc_totals")
FIELDS = tuple(L.FIELDS)
#: the models of this script, in the order of the table
MODELS = ("field totals", "hydrophobic total alone") + tuple(
    f"field totals without {f}" for f in FIELDS) + (
    "field totals + Klevens descriptors", "invariant, cosine", "invariant + field totals",
    "invariant + field totals + Klevens descriptors")
#: models of run_cmc.py that the comparisons use, read from its stored predictions
STORED = ("Klevens refitted", "eight counts", "invariant + eight counts")
PAIRS = [("invariant + field totals", "field totals"),
         ("invariant + field totals", "invariant, cosine"),
         ("invariant + field totals", "field totals + Klevens descriptors"),
         ("invariant + field totals + Klevens descriptors", "field totals + Klevens descriptors"),
         ("field totals", "invariant + eight counts"),
         ("field totals", "eight counts"),
         ("field totals", "Klevens refitted"),
         ("hydrophobic total alone", "field totals"),
         ("field totals + Klevens descriptors", "field totals")] + [
    (f"field totals without {f}", "field totals") for f in FIELDS]


def run() -> Dict[str, object]:
    t0 = time.time()
    L.selfcheck()
    C.klevens_selfcheck()
    mols, y, idx = C.load()
    heavy = [Chem.RemoveHs(m) for m in mols]
    names = np.array([m.GetProp("_Name") for m in mols])
    types = [m.GetProp("surfactant_type") for m in mols]
    ions = [m.GetProp("counterion") if m.HasProp("counterion") else "" for m in mols]
    groups = np.array([C.series_key(m) for m in heavy])
    blocks = C.splits(idx, groups)
    fs = FieldSet.create(physchem=list(FIELDS), alpha=1.0, charge_model="gasteiger",
                         param_scheme="rdkit")
    mfs = [build_fields(m, fs, str(n)) for m, n in zip(mols, names)]
    totals = np.array([mf.weights.sum(axis=0) for mf in mfs])
    L.log(f"{len(mols)} surfactants, fields built ({time.time() - t0:.0f} s)")

    # what each total is, in numbers a chemist knows
    charge = np.array([Chem.GetFormalCharge(m) for m in heavy], float)
    from rdkit.Chem import Crippen
    clogp = np.array([Crippen.MolLogP(m) for m in heavy])
    mr = np.array([Crippen.MolMR(m) for m in heavy])
    known = {"formal charge": charge, "clogP": clogp, "molar refractivity": mr,
             "heavy atoms": np.array([m.GetNumAtoms() for m in heavy], float)}
    corr = {f: {k: float(np.corrcoef(totals[:, i], v)[0, 1]) if totals[:, i].std() > 0 else None
                for k, v in known.items()} for i, f in enumerate(FIELDS)}
    spread = {f: {"mean": float(totals[:, i].mean()), "sd": float(totals[:, i].std())}
              for i, f in enumerate(FIELDS)}

    def gauss(cols):
        Z = L.standardise(totals[:, cols])
        Z = Z[:, totals[:, cols].std(axis=0) > 0]
        return list(L.gaussian_stack(Z))

    models = {k: C.Model(k) for k in MODELS}
    all_cols = list(range(len(FIELDS)))
    Kt = gauss(all_cols)
    for w, K in zip(L.COUNT_WIDTHS, Kt):
        models["field totals"].add(f"width {w:g}", K, y, blocks)
    for w, K in zip(L.COUNT_WIDTHS, gauss([FIELDS.index("hydrophobic")])):
        models["hydrophobic total alone"].add(f"width {w:g}", K, y, blocks)
    for i, f in enumerate(FIELDS):
        for w, K in zip(L.COUNT_WIDTHS, gauss([c for c in all_cols if c != i])):
            models[f"field totals without {f}"].add(f"width {w:g}", K, y, blocks)
    L.log(f"totals done ({time.time() - t0:.0f} s)")

    twidth = [models["field totals"].best_label(k) for k in range(len(blocks))]
    Zk = C.klevens(heavy, types, ions)
    Kkl = L.linear_block(L.standardise(Zk[:, Zk.std(axis=0) > 0]))
    for w, K in zip(L.COUNT_WIDTHS, Kt):
        only = {k for k, lab in enumerate(twidth) if lab == f"width {w:g}"}
        for h in C.HS:
            if only:
                models["field totals + Klevens descriptors"].add(f"width {w:g}, h {h:g}",
                                                                 K + h * Kkl, y, blocks, only)
    L.log(f"totals + Klevens done ({time.time() - t0:.0f} s)")

    n_f = len(fs.specs)
    for s in C.SIGMAS:
        Kc, _ = L.invariant_kernels(C.features(mfs, fs, s, names, use_cache=True), s, n_f)
        models["invariant, cosine"].add(f"sigma {s:g}", Kc, y, blocks)
        L.log(f"field kernel, sigma {s:g} ({time.time() - t0:.0f} s)")
    fwidth = [models["invariant, cosine"].best_label(k) for k in range(len(blocks))]
    for s in C.SIGMAS:
        here = {k for k, lab in enumerate(fwidth) if lab == f"sigma {s:g}"}
        if not here:
            continue
        Kc, _ = L.invariant_kernels(C.features(mfs, fs, s, names, use_cache=True), s, n_f)
        for w, K in zip(L.COUNT_WIDTHS, Kt):
            only = {k for k in here if twidth[k] == f"width {w:g}"}
            if not only:
                continue
            for h in C.HS:
                models["invariant + field totals"].add(f"sigma {s:g}, width {w:g}, h {h:g}",
                                                       Kc + h * K, y, blocks, only)
        L.log(f"sum at sigma {s:g}, {len(here)} blocks ({time.time() - t0:.0f} s)")
    pick = [models["invariant + field totals"].best_label(k) for k in range(len(blocks))]
    for s in C.SIGMAS:
        here = {k for k, lab in enumerate(pick) if lab.startswith(f"sigma {s:g}, ")}
        if not here:
            continue
        Kc, _ = L.invariant_kernels(C.features(mfs, fs, s, names, use_cache=True), s, n_f)
        for lab in sorted({pick[k] for k in here}):
            w, h1 = (float(part.split()[1]) for part in lab.split(", ")[1:])
            K = Kc + h1 * Kt[L.COUNT_WIDTHS.index(w)]
            only = {k for k in here if pick[k] == lab}
            for h in C.HS:
                models["invariant + field totals + Klevens descriptors"].add(
                    f"{lab}, h2 {h:g}", K + h * Kkl, y, blocks, only)
        L.log(f"sum with Klevens at sigma {s:g}, {len(here)} blocks ({time.time() - t0:.0f} s)")

    tr, te = idx["train"], idx["test"]
    res, preds = {}, {}
    for name in MODELS:
        cv, ext, chosen = models[name].select(y, blocks)
        r = {}
        for set_name in C.SETS:
            yy = y[tr]
            q2 = [float(r2_score(yy, cv[set_name][rep, tr])) for rep in range(L.REPEATS)]
            r[set_name] = {"q2_mean": float(np.mean(q2)), "q2_sd": float(np.std(q2)),
                           "rmse_mean": float(np.mean([rmse(yy, cv[set_name][rep, tr])
                                                       for rep in range(L.REPEATS)])),
                           "chosen": chosen[set_name]}
            preds[(name, set_name)] = cv[set_name][:, tr].mean(axis=0)
        r["external"] = {"r2": float(r2_score(y[te], ext)), "rmse": float(rmse(y[te], ext)),
                         "mae": float(np.mean(np.abs(y[te] - ext))), "chosen": chosen["external"]}
        preds[(name, "external")] = ext
        res[name] = r
        L.log(f"  {name:42s} " + "  ".join(
            f"{t} {r[t]['q2_mean'] if t in C.SETS else r[t]['r2']:+.3f}" for t in C.TESTS))

    stored = np.load(os.path.join(C.CACHE, "predictions.npz"))
    if not np.all(stored["names"] == names):
        raise SystemExit("the stored predictions of run_cmc.py are for other surfactants")
    for name in STORED:
        for t in C.TESTS:
            preds[(name, t)] = stored[f"{name}|{t}"]
    # the field totals are the same model as in run_cmc.py: its stored predictions must agree
    same = float(np.max(np.abs(preds[("field totals", "external")]
                               - stored["field totals|external"])))
    L.log(f"field totals against run_cmc.py: largest difference {same:.2e}")

    comps = []
    for a, b in PAIRS:
        for t in C.TESTS:
            if t == "external":
                g = RS.paired(y[te], preds[(a, t)], preds[(b, t)])
            elif t == "series":
                g = C.paired_by_series(y[tr], preds[(a, t)], preds[(b, t)], groups[tr])
            else:
                g = RS.paired(y[tr], preds[(a, t)], preds[(b, t)])
            comps.append({"model": a, "against": b, "test": t, **g})
            L.log(f"  {a} - {b} [{t}]: {g['mean']:+.3f} [{g['lo']:+.3f}, {g['hi']:+.3f}]")
    payload = {"surfactants": {k: int(len(v)) for k, v in idx.items()}, "fields": list(FIELDS),
               "totals": spread, "correlations": corr, "models": res, "comparisons": comps,
               "stored_agreement": same, "hs": list(C.HS), "count_widths": list(L.COUNT_WIDTHS),
               "sigmas": list(C.SIGMAS), "seconds": round(time.time() - t0, 1)}
    L.jdump(payload, os.path.join(RESULTS, "totals.json"))
    np.savez(os.path.join(C.CACHE, "predictions_totals.npz"), names=names, y=y, groups=groups,
             **{f"{m}|{t}": p for (m, t), p in preds.items()})
    report(payload)
    return payload


def report(payload: Optional[dict] = None) -> str:
    if payload is None:
        with open(os.path.join(RESULTS, "totals.json"), encoding="utf-8") as fh:
            payload = json.load(fh)
    lines = ["The five field totals of the CMC benchmark (`run_cmc.py`): what each one is, which "
             "ones the model needs, and whether the field kernel adds to them. Same data, folds, "
             "selection rule and bootstrap as `run_cmc.py`; the intervals of the series test draw "
             "whole series.", "",
             "| Field total | mean | standard deviation | correlation with formal charge | "
             "with clogP | with molar refractivity | with heavy atoms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for f in payload["fields"]:
        c, s = payload["correlations"][f], payload["totals"][f]
        cells = [("%+.3f" % c[k]) if c[k] is not None else "-"
                 for k in ("formal charge", "clogP", "molar refractivity", "heavy atoms")]
        lines.append(f"| {f} | {s['mean']:.2f} | {s['sd']:.2f} | " + " | ".join(cells) + " |")
    lines += ["", "| Model | " + " | ".join(C.TITLES[t] for t in C.TESTS) + " | MAE, test set |",
              "|---|" + "---:|" * (len(C.TESTS) + 1)]
    for name in MODELS:
        r = payload["models"][name]
        cells = [f"{r[t]['q2_mean']:+.3f} ({r[t]['rmse_mean']:.3f})" if t in C.SETS
                 else f"{r[t]['r2']:+.3f} ({r[t]['rmse']:.3f})" for t in C.TESTS]
        lines.append(f"| {name} | " + " | ".join(cells) + f" | {r['external']['mae']:.3f} |")
    lines += ["", "| Difference of q² or R² | Test | Mean [95 % interval] |", "|---|---|---|"]
    for c in payload["comparisons"]:
        lines.append(f"| {c['model']} minus {c['against']} | {C.TITLES[c['test']]} | "
                     f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] |")
    text = "\n".join(lines) + "\n"
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "table.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--report", action="store_true", help="print the table of the last run")
    a = ap.parse_args(argv)
    if a.report:
        print(report())
    else:
        run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

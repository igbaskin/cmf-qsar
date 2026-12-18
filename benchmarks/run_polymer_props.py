#!/usr/bin/env python
"""
The polymer infrared spectra against other properties than Tg (plan item SP1, half b, follow-up).

`run_polymer_ir.py` asked whether the infrared spectrum of a polymer carries its glass transition
temperature.  Here the same test is repeated for the other properties of the table of the same
set: the melting temperature (Tm), the decomposition temperature (Td), the tensile strength, the
Young's modulus and the permeability of CO2 and of O2.  Same data, same descriptions, same folds
(whole polymers held out, 5 folds, 20 repeats) and same models as in that script.

A fault of the table is known before the run.  Td, the tensile strength, the Young's modulus, the
permeabilities and Tm of 60 polymers carry a stated uncertainty, and some values are negative
(a tensile strength of -60 MPa, a modulus of -1650 MPa), which no measurement gives.  These
values look like the output of a model, not like measurements.  So for these properties the test
asks whether the spectrum carries what that model used, which is a weaker question than the one
of the item.  Tm is read twice: with all 127 polymers, and with the 67 polymers whose Tm has no
stated uncertainty (the closer to a literature value).  The permeabilities are read as their
decimal logarithm.  A set needs at least 40 polymers.

READING RULE AND EXPECTATIONS (written before the first run)
------------------------------------------------------------
For every set the mean absolute error (MAE) of the mean of the training part, of the spectrum, of
the fingerprint of the monomer, of the element counts and of the spectrum with the fingerprint is
read as in `run_polymer_ir.py`, with the difference as a share of the standard deviation (sd) of
the property, and a 95 % bootstrap interval over the polymers.
  * "reaches": spectrum minus element counts has an upper end not below 0 and a mean not above
    +0.04 sd (the 3 K of the Tg test, as a share of its sd of 81 K); "beats": the upper end is
    below 0;
  * "adds": the spectrum with the fingerprint minus the fingerprint has an upper end below 0;
  * "carries": the spectrum minus the mean of the training part has an upper end below 0.
Expectations (written down now; the run decides):
  1. The spectrum carries the property (below the mean) in at least 4 of the 7 sets.
  2. The spectrum reaches or beats the element counts in at least 5 of the 7 sets.
  3. The spectrum adds to the fingerprint in at most 1 of the 7 sets.
  4. The fingerprint has the smallest error of the three single descriptions in at least 5 of 7.
  5. For the permeabilities of CO2 and O2 (60 polymers) the spectrum does not carry the property.

Usage
-----
    python benchmarks/run_polymer_props.py            # about 8 minutes, then the table
    python benchmarks/run_polymer_props.py --report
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

import prepare_polymer_ir as PREP             # noqa: E402
import run_polymer_ir as R                    # noqa: E402

RESULTS = os.path.join(HERE, "results", "polymer_props")
REACH = 0.04                                  # of the sd
MIN_POLYMERS = 40
SETS = ("Tm", "Tm without an uncertainty", "Td", "tensile strength", "Young's modulus",
        "CO2 permeability (log10)", "O2 permeability (log10)")


def log(msg: str) -> None:
    print(msg, flush=True)


def targets(d: dict) -> dict:
    """{set name: (index of the polymers, values)}."""
    p = PREP.properties(d["labels"])
    out = {}
    for name in SETS:
        if name == "Tm without an uncertainty":
            ok = ~np.isnan(p["Tm"]) & ~p["Tm has an uncertainty"]
            v = p["Tm"]
        elif name.endswith("(log10)"):
            raw = p[name.split(" (")[0]]
            ok = ~np.isnan(raw) & (raw > 0)
            v = np.log10(np.where(ok, raw, 1.0))
        else:
            ok = ~np.isnan(p[name])
            v = p[name]
        idx = np.where(ok)[0]
        out[name] = (idx, v[idx])
    return out


def run(results: str = RESULTS, repeats: int = R.REPEATS) -> dict:
    t0 = time.time()
    d = PREP.load()
    spec = R.spectrum_pool(d["mean_spectra"])
    fp = R.fingerprint_kernel(d["smiles"])
    comp = R.composition_pool(R.element_counts(d["smiles"]))
    mixed = {f"{n} + fingerprint {w:g}": w * K + (1.0 - w) * fp
             for n, K in spec.items() for w in R.MIX}
    pools = {"spectrum": spec, "fingerprint": {"fingerprint": fp}, "composition": comp,
             "spectrum and fingerprint": mixed}
    out = {"repeats": repeats, "sets": {}}
    for name, (idx, y) in targets(d).items():
        if len(idx) < MIN_POLYMERS:
            out["sets"][name] = {"polymers": int(len(idx)), "skipped": True}
            continue
        sub = {m: {k: K[np.ix_(idx, idx)] for k, K in pool.items()} for m, pool in pools.items()}
        pred = R.predictions(sub, y, repeats)
        mae = {m: np.abs(p - y[None, :]).mean(axis=0) for m, p in pred.items()}
        sd = float(y.std())
        pairs = {"spectrum_minus_mean": ("spectrum", "mean"),
                 "spectrum_minus_fingerprint": ("spectrum", "fingerprint"),
                 "spectrum_minus_composition": ("spectrum", "composition"),
                 "spectrum_with_fingerprint_minus_fingerprint": ("spectrum and fingerprint",
                                                                "fingerprint")}
        out["sets"][name] = {
            "polymers": int(len(idx)), "sd": sd,
            "mae": {m: float(v.mean()) for m, v in mae.items()},
            "differences": {k: R.interval(mae[a] / sd, mae[b] / sd) for k, (a, b) in pairs.items()}}
        log(f"  {name}: {len(idx)} polymers, {time.time() - t0:.0f} s")
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "polymer_props.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def reading(s: dict) -> dict:
    """The three readings of one set."""
    dif = s["differences"]
    carries = dif["spectrum_minus_mean"]["high"] < 0
    sc = dif["spectrum_minus_composition"]
    reach = "beats" if sc["high"] < 0 else "reaches" if sc["mean"] <= REACH else "does not reach"
    adds = dif["spectrum_with_fingerprint_minus_fingerprint"]["high"] < 0
    singles = {m: s["mae"][m] for m in ("spectrum", "fingerprint", "composition")}
    return {"carries": bool(carries), "versus_composition": reach, "adds": bool(adds),
            "best_single": min(singles, key=singles.get)}


def summary(o: dict) -> dict:
    ran = {n: reading(s) for n, s in o["sets"].items() if not s.get("skipped")}
    return {"sets_run": len(ran), "carries": sum(r["carries"] for r in ran.values()),
            "reaches": sum(r["versus_composition"] in ("beats", "reaches") for r in ran.values()),
            "adds": sum(r["adds"] for r in ran.values()),
            "fingerprint_best": sum(r["best_single"] == "fingerprint" for r in ran.values()),
            "readings": ran}


def _iv(v: dict) -> str:
    return f"{v['mean']:+.3f} [{v['low']:+.3f}, {v['high']:+.3f}]"


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "polymer_props.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    sm = summary(o)
    L = ["# Polymers: infrared spectrum and other properties than Tg (SP1, half b, follow-up)", "",
         f"Whole polymers are held out (5 folds, {o['repeats']} repeats). Differences are in units of "
         "the standard deviation (sd) of the property, with a 95 % interval over the polymers. "
         "Several values of the table look like model output and not like measurements "
         "(a stated uncertainty, negative strengths).", "",
         "## Error of every description (mean absolute error as a share of the sd)", "",
         "| Property | Polymers | sd | Mean of the training part | Spectrum | Fingerprint | "
         "Element counts | Spectrum and fingerprint |", "|---|---|---|---|---|---|---|---|"]
    for n, s in o["sets"].items():
        if s.get("skipped"):
            L.append(f"| {n} | {s['polymers']} | skipped: fewer than {MIN_POLYMERS} | | | | | |")
            continue
        m = s["mae"]
        L.append(f"| {n} | {s['polymers']} | {s['sd']:.3g} | " + " | ".join(
            f"{m[k] / s['sd']:.3f}" for k in ("mean", "spectrum", "fingerprint", "composition",
                                              "spectrum and fingerprint")) + " |")
    L += ["", "## Differences (first minus second, as a share of the sd)", "",
          "| Property | Spectrum minus mean | Spectrum minus element counts | "
          "Spectrum with fingerprint minus fingerprint | Reading |", "|---|---|---|---|---|"]
    for n, s in o["sets"].items():
        if s.get("skipped"):
            continue
        d = s["differences"]
        r = sm["readings"][n]
        L.append(f"| {n} | {_iv(d['spectrum_minus_mean'])} | {_iv(d['spectrum_minus_composition'])} | "
                 f"{_iv(d['spectrum_with_fingerprint_minus_fingerprint'])} | "
                 f"{'carries' if r['carries'] else 'does not carry'}; {r['versus_composition']} "
                 f"the counts; {'adds' if r['adds'] else 'does not add'} to the fingerprint |")
    L += ["", "## Over all sets", "",
          f"Of {sm['sets_run']} sets: the spectrum carries the property in {sm['carries']}; it "
          f"reaches or beats the element counts in {sm['reaches']}; it adds to the fingerprint in "
          f"{sm['adds']}; the fingerprint is the best single description in "
          f"{sm['fingerprint_best']}.", "", f"Run time {o['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--repeats", type=int, default=R.REPEATS)
    a = ap.parse_args(argv)
    if not a.report:
        run(repeats=a.repeats)
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

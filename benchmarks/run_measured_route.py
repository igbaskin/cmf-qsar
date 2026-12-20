#!/usr/bin/env python
"""
The salt diffusion coefficient from measured data only (plan item BT9, a route without simulation).

The question
------------
Item BT9 needs the salt diffusion coefficient D of an electrolyte.  The simulations of the item
did not reach it.  Measured conductivities exist for many electrolytes (CALiSol-23: 13,825 points,
38 solvents, 14 lithium salts), measured diffusion coefficients for about ten.  Can D of one
electrolyte be written from its measured conductivity, with a ratio that is calibrated on another
electrolyte whose D is measured?

The ratio is  q(c, T) = D F^2 c / (R T kappa)  (D in m2/s, c in mol/m3, kappa in S/m).  For an ideal
solution of free ions it is 2 t (1 - t), with t the cation transference number (the Nernst-Einstein
relation).  Two electrolytes of LiPF6 have all functions on this machine, in PyBaMM:

  A  EC:EMC 3:7 by weight   Landesfeind and Gasteiger (2019), the electrolyte of the reference cell
  B  PC:EC:DMC 10:27:63     Valoen and Reimers (2005)

Each one is predicted from the other ("A from B" and "B from A"), in four variants:

  ne     no calibration: q = 2 t (1 - t) with t = 0.3, which is 0.42
  const  q is one number: that of the other electrolyte at 1 mol/L and 298.15 K
  c      q of the other electrolyte at the same concentration and 298.15 K
  cT     q of the other electrolyte at the same concentration and temperature; this is
         D = D_other x kappa / kappa_other

The predicted D is divided by the measured D on a grid: 0.5, 1.0, 1.5 and 2.0 mol/L at 263.15, 283.15,
298.15 and 313.15 K.  Both studies measured in these ranges.

Two more checks:
  * Conductivity from other papers.  For A, CALiSol-23 holds conductivities of the same electrolyte
    from papers other than the diffusion study (in mol/L, 0.5 to 2 mol/L, 263 to 313 K).  They are
    compared with the conductivity function of the diffusion study at the same points.  (For B the
    only CALiSol-23 points are those of the diffusion study itself.)
  * The cell.  The reference cell (Chen 2020, the DFN model, the other three electrolyte functions
    as measured) is discharged with D of A as predicted from B, at 298.15 K at 1, 1.5, 2 and 2.5 C
    and at 263.15 K at 1 C, and its capacity is compared with that of the measured D.

READING RULE AND EXPECTATIONS (written before any number was computed)
----------------------------------------------------------------------
A variant is "tolerated at room temperature" for one direction when all four ratios at 298.15 K
are between 0.67 and 1.6.  The limit 0.67 is what the cell tolerates on the low side at 2 C (the
tolerance stage of BT9); 1.6 is the factor by which two measurements of electrolyte A differ at
1 mol/L.  It is "tolerated cold" when all four ratios at 263.15 K are between 0.93 and 1.10 (the
tolerance of the cold cells).  The route passes at a temperature when the variant is tolerated in
both directions.  The cell check passes when the capacity changes by at most 5 %.
  1. "ne" is too low for both electrolytes at 1 mol/L and 298.15 K (ratio below 0.67).
  2. "const" is between 0.67 and 1.6 at 1 mol/L and 298.15 K in both directions.
  3. "c" and "cT" are tolerated at room temperature in both directions; "const" is not.
  4. No variant is tolerated cold in both directions.
  5. For A, the conductivity from other papers differs from that of the diffusion study by less
     than 15 % (median of the absolute differences).
  6. The cell: with "cT" the capacity is within 5 % at 298.15 K at all four rates, and not at
     263.15 K.

This is a pilot with two electrolytes of one salt in carbonate solvents.  Whatever it shows, it
says nothing about another salt or another class of solvent.

Result of the run
-----------------
All six expectations held.  At 298.15 K, with the ratio of the other electrolyte at the same
concentration, the predicted coefficient is 0.79 to 0.90 (A) and 1.11 to 1.26 (B) of the measured one,
and the capacity of the reference cell changes by at most -1.9 % up to 2.5 C.  At 263.15 K it is 0.12
to 0.24 (A) and 4.2 to 8.1 (B): the route fails in the cold.  The conductivities of A from two other
papers (11 points) differ from the diffusion study by 4.1 %.

Usage
-----
    python benchmarks/prepare_calisol.py --fetch      # 2.9 MB, CC BY 4.0, once
    python benchmarks/run_measured_route.py           # about 1 minute, then the table
    python benchmarks/run_measured_route.py --report
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

RESULTS = os.path.join(HERE, "results", "measured_route")
CALISOL = os.path.join(HERE, "cache", "calisol23", "download", "calisol23.csv")
STUDY_DOI = "10.1149/2.0571912jes"            # the diffusion study of electrolyte A
GAS, FARADAY = 8.314462618, 96485.33212
ROOM, COLD = 298.15, 263.15
MOLARITIES = (0.5, 1.0, 1.5, 2.0)
TEMPERATURES = (263.15, 283.15, 298.15, 313.15)
VARIANTS = ("ne", "const", "c", "cT")
T_IDEAL = 0.3
ROOM_LIMITS = (0.67, 1.6)
COLD_LIMITS = (0.93, 1.10)
CELL_SHARE = 0.05
CELL_COLD_RATE = 1.0
NAMES = {"A": "LiPF6 in EC:EMC 3:7 (Landesfeind and Gasteiger 2019)",
         "B": "LiPF6 in PC:EC:DMC 10:27:63 (Valoen and Reimers 2005)"}


def log(msg: str) -> None:
    print(msg, flush=True)


def functions() -> dict:
    """The measured conductivity and diffusivity functions of the two electrolytes, of (c, T) with
    c in mol/m3; they take numbers or PyBaMM symbols."""
    import pybamm
    import run_cellmodel as RC
    from cmfqsar import cellmodel as CM
    four = CM.measured_electrolyte(coldest=None)
    xu = pybamm.ParameterValues("Xu2019")
    return {"A": {"kappa": four[RC.CONDUCTIVITY], "D": four[RC.DIFFUSIVITY]},
            "B": {"kappa": xu[RC.CONDUCTIVITY], "D": xu[RC.DIFFUSIVITY]}}


def predicted(variant: str, kappa, other: dict, floor: float = 1.0):
    """D(c, T) of an electrolyte with the conductivity function `kappa`, from the ratio q of the
    electrolyte `other` (its "kappa" and "D" functions)."""
    from cmfqsar import cellmodel as CM

    def q_other(c, T):
        return other["D"](c, T) * FARADAY ** 2 * c / (GAS * T * other["kappa"](c, T))

    def diffusivity(c_e, T):
        c = CM._at_least(c_e, float(floor))
        if variant == "ne":
            q = 2.0 * T_IDEAL * (1.0 - T_IDEAL)
        elif variant == "const":
            q = q_other(1000.0, ROOM)
        elif variant == "c":
            q = q_other(c, ROOM)
        elif variant == "cT":
            q = q_other(c, T)
        else:
            raise KeyError(variant)
        return q * kappa(c, T) * GAS * T / (FARADAY ** 2 * c)
    return diffusivity


def number(v) -> float:
    return float(v.evaluate()) if hasattr(v, "evaluate") else float(v)


def grid(F: dict) -> dict:
    """Predicted over measured D, for both directions, every variant and every grid point."""
    out = {}
    for target, source in (("A", "B"), ("B", "A")):
        for v in VARIANTS:
            f = predicted(v, F[target]["kappa"], F[source])
            rows = {}
            for T in TEMPERATURES:
                rows[f"{T:g}"] = [number(f(1000.0 * m, T)) / number(F[target]["D"](1000.0 * m, T))
                                  for m in MOLARITIES]
            out[f"{target} from {source}|{v}"] = rows
    return out


def other_papers(F: dict, path: str = CALISOL) -> dict:
    """Conductivities of electrolyte A in CALiSol-23 from papers other than the diffusion study,
    against the conductivity function of the study at the same points."""
    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        solvents = [n for n in reader.fieldnames[8:]]
        for r in reader:
            if r["salt"].strip() != "LiPF6" or r["solvent ratio type"] != "w" \
                    or r["c units"] != "mol/l" or r["doi"] == STUDY_DOI or r["k"] in ("", "nan"):
                continue
            share = {s: float(r[s] or 0.0) for s in solvents}
            if abs(share["EC"] - 0.3) > 1e-6 or abs(share["EMC"] - 0.7) > 1e-6 \
                    or sum(v for s, v in share.items() if s not in ("EC", "EMC")) > 0:
                continue
            c, T, k = float(r["c"]), float(r["T"]), 0.1 * float(r["k"])      # mS/cm to S/m
            if MOLARITIES[0] <= c <= MOLARITIES[-1] and COLD - 0.5 <= T <= TEMPERATURES[-1] + 0.5:
                own = number(F["A"]["kappa"](1000.0 * c, T))
                rows.append({"doi": r["doi"], "molarity": c, "temperature": T,
                             "conductivity": k, "study": own, "ratio": k / own})
    ratios = np.array([r["ratio"] for r in rows])
    return {"points": rows, "papers": sorted({r["doi"] for r in rows}),
            "median_absolute_difference": float(np.median(np.abs(ratios - 1.0))) if len(rows)
            else float("nan"),
            "median_ratio": float(np.median(ratios)) if len(rows) else float("nan")}


def cell(F: dict) -> list:
    """The reference cell with D of A as predicted from B, against the measured D."""
    import run_cellmodel as RC
    from cmfqsar import cellmodel as CM
    four = CM.measured_electrolyte(coldest=None)
    p = CM.published_parameters(RC.BASE)
    out = []
    for T, rates in ((ROOM, RC.STRESS_RATES), (COLD, (CELL_COLD_RATE,))):
        for rate in rates:
            common = dict(cycles=1, base=RC.BASE, kind=RC.STRESS_MODEL, cycle=CM.discharge(rate),
                          temperature=T, parameters=p, details=True)
            ref = CM.run_cell(four, **common)
            entry = {"temperature": T, "rate": float(rate), "reference": float(ref.final),
                     "runs": {}}
            for v in VARIANTS:
                changed = dict(four)
                changed[RC.DIFFUSIVITY] = predicted(v, F["A"]["kappa"], F["B"])
                run = CM.run_cell(changed, **common)
                usable = bool(run.ok and run.at_cutoff and np.isfinite(run.final))
                change = float(run.final / ref.final - 1.0) if usable else float("nan")
                entry["runs"][v] = {"usable": usable, "ended": run.termination, "change": change,
                                    "concentration": list(run.concentration),
                                    "inside": bool(usable and abs(change) <= CELL_SHARE)}
                log(f"{T:g} K, {rate:g}C, {v}: {100 * change:+.1f} %")
            out.append(entry)
    return out


def run(results: str = RESULTS) -> dict:
    t0 = time.time()
    F = functions()
    second = None
    try:                                     # the second measurement of A (Nyman 2008), 298 K
        import run_diffusion as RD
        second = [RD.second_reference(m, ROOM)["diffusivity"] / number(F["A"]["D"](1000.0 * m, ROOM))
                  for m in MOLARITIES]
    except Exception as exc:                 # noqa: BLE001
        log(f"the second measurement was not read: {exc}")
    out = {"molarities": list(MOLARITIES), "temperatures": list(TEMPERATURES),
           "ratios": grid(F), "second_measurement_of_A": second,
           "other_papers": other_papers(F), "cell": cell(F)}
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "measured_route.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def inside(values, limits) -> bool:
    return all(limits[0] <= v <= limits[1] for v in values)


def read(o: dict) -> dict:
    res = {}
    for v in VARIANTS:
        room = {d: inside(o["ratios"][f"{d}|{v}"][f"{ROOM:g}"], ROOM_LIMITS)
                for d in ("A from B", "B from A")}
        cold = {d: inside(o["ratios"][f"{d}|{v}"][f"{COLD:g}"], COLD_LIMITS)
                for d in ("A from B", "B from A")}
        res[v] = {"room": room, "cold": cold, "passes_room": all(room.values()),
                  "passes_cold": all(cold.values())}
    return res


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "measured_route.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    verdict = read(o)
    label = {"ne": "no calibration (ideal solution, t = 0.3)",
             "const": "one number from the other electrolyte",
             "c": "ratio of the other electrolyte at the same concentration, 298 K",
             "cT": "ratio of the other electrolyte at the same concentration and temperature"}
    L = ["# The salt diffusion coefficient from measured data only (BT9, a route without "
         "simulation)", "",
         "Two electrolytes with a measured diffusion coefficient: A = " + NAMES["A"] + "; B = "
         + NAMES["B"] + ". Each is predicted from its own measured conductivity and the ratio "
         "q = D F^2 c / (R T conductivity) of the other one. The numbers are the predicted "
         "coefficient divided by the measured one; 1 is exact.", ""]
    for T, limits, key in ((ROOM, ROOM_LIMITS, "room"), (COLD, COLD_LIMITS, "cold")):
        L += [f"## Predicted over measured at {T:g} K (tolerated between {limits[0]:g} and "
              f"{limits[1]:g})", "",
              "| Direction | How the ratio q is set | " + " | ".join(f"{m:g} mol/L" for m in
                                                                     o["molarities"])
              + " | Tolerated |", "|---|---|" + "---|" * (len(o["molarities"]) + 1)]
        for d in ("A from B", "B from A"):
            for v in VARIANTS:
                r = o["ratios"][f"{d}|{v}"][f"{T:g}"]
                L.append(f"| {d} | {label[v]} | " + " | ".join(f"{x:.2f}" for x in r)
                         + f" | {'yes' if verdict[v][key][d] else 'no'} |")
        L.append("")
    L += ["## All temperatures, the ratio of the other electrolyte at the same concentration "
          "and temperature", "",
          "| Direction | Temperature, K | " + " | ".join(f"{m:g} mol/L" for m in o["molarities"])
          + " |", "|---|---|" + "---|" * len(o["molarities"])]
    for d in ("A from B", "B from A"):
        for T in o["temperatures"]:
            L.append(f"| {d} | {T:g} | " + " | ".join(
                f"{x:.2f}" for x in o["ratios"][f"{d}|cT"][f"{T:g}"]) + " |")
    if o.get("second_measurement_of_A"):
        L += ["", "For comparison, the second measurement of A (Nyman and others 2008) divided by "
              "the first, at 298.15 K: " + ", ".join(f"{x:.2f}" for x in
                                                     o["second_measurement_of_A"])
              + " at " + ", ".join(f"{m:g}" for m in o["molarities"]) + " mol/L."]
    p = o["other_papers"]
    L += ["", "## Conductivity of A from other papers (CALiSol-23)", "",
          f"{len(p['points'])} points from {len(p['papers'])} papers other than the diffusion "
          f"study, between {MOLARITIES[0]:g} and {MOLARITIES[-1]:g} mol/L and {COLD:g} and "
          f"{TEMPERATURES[-1]:g} K. Divided by the conductivity function of the diffusion study "
          f"at the same points: median {p['median_ratio']:.3f}, median absolute difference "
          f"{100 * p['median_absolute_difference']:.1f} %.", "",
          "## The reference cell with the predicted coefficient of A", "",
          "Change of the discharge capacity against the measured coefficient (Chen 2020 cell, "
          f"DFN model; within {100 * CELL_SHARE:g} % passes).", "",
          "| Temperature, K | Rate, C | " + " | ".join(label[v] for v in VARIANTS) + " |",
          "|---|---|" + "---|" * len(VARIANTS)]
    for e in o["cell"]:
        cells = []
        for v in VARIANTS:
            r = e["runs"][v]
            cells.append(f"{100 * r['change']:+.1f} %" if r["usable"] else
                         f"no capacity ({r['ended'] or 'the discharge did not end at the cutoff'})")
        L.append(f"| {e['temperature']:g} | {e['rate']:g} | " + " | ".join(cells) + " |")
    L += ["", f"Run time {o['seconds']:.0f} s.", ""]
    text = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if not a.report:
        run()
    print(report())
    return 0


if __name__ == "__main__":
    sys.exit(main())

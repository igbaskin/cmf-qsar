#!/usr/bin/env python
"""
The electrolyte properties from a theory of ionic solutions (plan item BT14).

The question
------------
Items BT9, BT10 and BT11 need the salt diffusion coefficient, the cation transference number and
the thermodynamic factor of an electrolyte.  Simulations did not reach them.  Measured
conductivities exist for many electrolytes, the other three properties for about ten.  A theory
of ionic solutions computes all four from the same few ion parameters.  If the parameters can be
fixed by the conductivity, the theory gives the other three without a simulation and without a
measurement of them.

The theory is the mean spherical approximation (MSA): the ions are charged hard spheres in a
continuous solvent.  `cmfqsar/msa.py` holds the equations and says which of them are published and
which are added here (ion pairs, a viscosity factor, the application to diffusion).  It has seven
quantities for one electrolyte at one temperature: the two diffusion coefficients of the ions at
infinite dilution, the mean ion diameter, the constant of ion pairing, the viscosity coefficient,
the Bjerrum length of the solvent and its viscosity.

The same two electrolytes of LiPF6 as in run_measured_route.py have measured functions in PyBaMM:

  A  EC:EMC 3:7 by weight   Landesfeind and Gasteiger (2019): all four properties
  B  PC:EC:DMC 10:27:63     Valoen and Reimers (2005): conductivity and diffusion coefficient as
                            functions, the transference number as one constant (0.38)

Three ways to set the seven quantities, each separately at 263.15, 283.15, 298.15 and 313.15 K:

  own    all seven are fitted to all measured properties of the electrolyte itself, at 0.25 to
         2 mol/L in steps of 0.25.  This is a fit, not a prediction.  It shows whether the theory
         can describe the data at all.
  two    the seven quantities are those of the OTHER electrolyte ("own" fit, same temperature).
         Two are then fitted to the conductivity of the target: one factor for the viscosity of
         the solvent (it scales both ion diffusion coefficients) and the viscosity coefficient.
         The diffusion coefficient, the transference number and the thermodynamic factor of the
         target are predictions.
  three  as "two", and the constant of ion pairing is fitted to the conductivity as well.

The predicted diffusion coefficient is divided by the measured one on the grid of
run_measured_route.py: 0.5, 1, 1.5 and 2 mol/L at the four temperatures.

The cell: the reference cell (Chen 2020, the DFN model, the other three electrolyte functions as
measured) is discharged with the diffusion coefficient of A from "two" and from "own", at 298.15 K
at 1, 1.5, 2 and 2.5 C and at 263.15 K at 1 C.

READING RULE AND EXPECTATIONS (written before any measured value was read by this script)
----------------------------------------------------------------------------------------
The limits are those of run_measured_route.py.  A variant is "tolerated at room temperature" for
one direction when all four ratios at 298.15 K are between 0.67 and 1.6, and "tolerated cold" when
all four ratios at 263.15 K are between 0.93 and 1.10.  The theory passes at a temperature when
"two" is tolerated in both directions (A from B, B from A).  The cell check passes when the
capacity changes by at most 5 %.
  1. "own" describes the conductivity and the diffusion coefficient of both electrolytes at
     298.15 K within 10 % at every fitted concentration.
  2. "own" does not describe all four properties of A at 263.15 K: at some concentration one of
     them misses by more than 20 % (the transference number by more than 0.1).
  3. "two" is tolerated at room temperature in both directions.
  4. "two" is not closer than the route of run_measured_route.py with the ratio of the other
     electrolyte at the same concentration (0.79 to 1.26): its largest deviation at 298.15 K,
     as a factor, is not below 1.26.
  5. Neither "two" nor "three" is tolerated cold in both directions.
  6. "three" gives the same four verdicts as "two".
  7. The seven quantities are not fixed by the data: in at least four of the eight "own" fits,
     starts whose misfit is within 10 % of the best differ by more than a factor 1.5 in the ion
     diameter, the pairing constant or the Bjerrum length.
  8. The cell with "two": the capacity is within 5 % at 298.15 K at all four rates, and not at
     263.15 K.

Two electrolytes of one salt in carbonate solvents: whatever this shows, it says nothing about
another salt or another class of solvent.

Result of the run (22 December 2026)
------------------------------------
The theory does not pass.  Expectations 4, 5 and 8 held; 1, 2, 3, 6 and 7 did not.
  * "two" at 298.15 K: A from the ions of B is 0.78 to 0.90 of the measured coefficient
    (tolerated), B from the ions of A is 0.88 to 1.85 (not tolerated).  For A this is the same
    as the route with a measured ratio (0.79 to 0.90); for B it is worse (1.11 to 1.26 there).
  * At 263.15 K: 0.15 to 0.22 (A) and 4.0 to 7.7 (B).
  * "three" is worse than "two" for A (0.37 to 0.45 at 298.15 K).
  * The transference number of A from the ions of B is 0.08 to 0.27 too high at 298.15 K, and
    the thermodynamic factor is 0.38 to 0.45 of the measured one.
  * "own": the fit misses the conductivity and the diffusion coefficient of A by up to a factor
    1.2 at 298.15 K, and describes A at 263.15 K better than expected (within a factor 1.19).
    All eight starts find the same values, so the data fix the seven quantities.  But in every
    fit one or two of them end at a limit of their allowed range: for A the pairing constant at
    the lowest value and the Bjerrum length at 1 nm (a permittivity of 56; 18.7 is measured
    for the solvent), for B the solvent viscosity at the highest value, which removes the electrophoretic
    term.  The fitted quantities are not physical values.
  * The cell with "two": -0.1 to -3.2 % at 298.15 K up to 2.5 C, -95 % at 263.15 K.
The first run had a fault in the fitting tool: four of the eight random starts of each fit lay
where the theory has no value and did not move.  The starts are now drawn where it has one.  No
number of the table changed.
run_msa_solvent.py repeats the test with the two solvent quantities set from measurements.

Usage
-----
    python benchmarks/run_msa_transport.py           # about 2 minutes, then the table
    python benchmarks/run_msa_transport.py --report
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from cmfqsar import msa as M                                      # noqa: E402

RESULTS = os.path.join(HERE, "results", "msa_transport")
ROUTE = os.path.join(HERE, "results", "measured_route", "measured_route.json")
ROOM, COLD = 298.15, 263.15
MOLARITIES = (0.5, 1.0, 1.5, 2.0)
FIT_MOLARITIES = tuple(0.25 * i for i in range(1, 9))
TEMPERATURES = (263.15, 283.15, 298.15, 313.15)
ROOM_LIMITS = (0.67, 1.6)
COLD_LIMITS = (0.93, 1.10)
CELL_SHARE = 0.05
CELL_COLD_RATE = 1.0
STARTS = 8
SEED = 20261222
NEAR_BEST = 1.10                 # a start counts as equally good up to this multiple of the misfit
SPREAD = 1.5                     # ... and the quantity as not fixed above this factor
OWN_SHARE, OWN_COLD_SHARE, OWN_COLD_NUMBER = 0.10, 0.20, 0.10
ROUTE_FACTOR = 1.26
TRANSFERS = ("two", "three")
PROPERTIES = ("conductivity", "diffusivity", "transference", "thermodynamic_factor")
NAMES = {"A": "LiPF6 in EC:EMC 3:7 (Landesfeind and Gasteiger 2019)",
         "B": "LiPF6 in PC:EC:DMC 10:27:63 (Valoen and Reimers 2005)"}


def log(msg: str) -> None:
    print(msg, flush=True)


def number(v) -> float:
    return float(v.evaluate()) if hasattr(v, "evaluate") else float(v)


def functions() -> dict:
    """The measured functions of the two electrolytes, of (c in mol/m3, T).  B has no measured
    thermodynamic factor in PyBaMM and one constant for the transference number."""
    import pybamm
    import run_cellmodel as RC
    from cmfqsar import cellmodel as CM
    four = CM.measured_electrolyte(coldest=None)
    xu = pybamm.ParameterValues("Xu2019")
    t_b = float(xu[RC.TRANSFERENCE])
    return {"A": {"conductivity": four[RC.CONDUCTIVITY], "diffusivity": four[RC.DIFFUSIVITY],
                  "transference": four[RC.TRANSFERENCE],
                  "thermodynamic_factor": four[RC.THERMODYNAMIC]},
            "B": {"conductivity": xu[RC.CONDUCTIVITY], "diffusivity": xu[RC.DIFFUSIVITY],
                  "transference": lambda c, T: t_b}}


def table(F: dict, which: str, T: float, molarities, names=None) -> dict:
    """Measured values as {property: {c in mol/m3: value}}."""
    return {name: {1000.0 * m: number(F[which][name](1000.0 * m, T)) for m in molarities}
            for name in (names or F[which])}


def transfer(source: M.Ions, T: float, conductivity: dict, with_association: bool):
    """The ions of another electrolyte, with the solvent viscosity factor and the viscosity
    coefficient (and the pairing constant) fitted to the conductivity of the target."""
    from scipy.optimize import least_squares
    low_b, high_b, _ = M.BOUNDS["viscosity_b"]
    low_k, high_k, _ = M.BOUNDS["association"]

    def ions(x):
        p = replace(source.scaled(float(np.exp(x[0]))), viscosity_b=float(x[1]))
        return replace(p, association=float(np.exp(x[2]))) if with_association else p

    lower = [np.log(0.05), low_b] + ([np.log(low_k)] if with_association else [])
    upper = [np.log(20.0), high_b] + ([np.log(high_k)] if with_association else [])
    best = None
    for b0 in (source.viscosity_b, 0.3e-3, 1.0e-3):
        x0 = [0.0, min(max(b0, low_b + 1e-6), high_b - 1e-6)]
        if with_association:
            x0.append(np.log(min(max(source.association, 2 * low_k), high_k / 2)))
        res = least_squares(lambda x: M.residuals(ions(x), T, {"conductivity": conductivity}),
                            x0, bounds=(lower, upper), x_scale=[0.3, 3e-4] + [1.0] *
                            int(with_association), max_nfev=300)
        if best is None or res.cost < best[0]:
            best = (float(res.cost), ions(res.x))
    return 2.0 * best[0], best[1]


def compare(p: M.Ions, F: dict, which: str, T: float, molarities) -> dict:
    """The theory against the measured functions at `molarities`: computed over measured for the
    conductivity, the diffusion coefficient and the thermodynamic factor, computed minus measured
    for the transference number."""
    out = {name: [] for name in F[which]}
    for m in molarities:
        got = M.properties(1000.0 * m, T, p)
        for name in F[which]:
            ref = number(F[which][name](1000.0 * m, T))
            out[name].append(got[name] - ref if name == "transference" else got[name] / ref)
    return out


def spread(found: list) -> dict:
    """Largest over smallest value of each quantity among the starts that fit equally well."""
    near = [M.from_ions(p) for cost, p in found if cost <= NEAR_BEST * found[0][0] + 1e-9]
    out = {"starts": len(near)}
    for name in ("sigma", "association", "bjerrum"):
        values = [v[name] for v in near]
        out[name] = float(max(values) / min(values))
    return out


SHORT = {"d_sum": "ion diffusion coefficients", "t0": "share of the cation in them",
         "sigma": "ion diameter", "association": "pairing constant",
         "viscosity_b": "viscosity coefficient", "bjerrum": "Bjerrum length",
         "eta0": "solvent viscosity"}


def at_edge(p: dict) -> list:
    """The fitted quantities that ended at a limit of their allowed range."""
    values = M.from_ions(M.Ions(**p))
    out = []
    for name in M.NAMES:
        x = M._encode(name, values[name])
        if x < 0.01 or x > 0.99:
            out.append(SHORT[name] + (" (lowest allowed)" if x < 0.5 else " (highest allowed)"))
    return out


def diffusivity_function(p: M.Ions, T: float):
    """D(c_e, T) for the cell model at the temperature `T`: a polynomial of ln D in the
    concentration, fitted to the theory between 0.02 and 3.5 mol/L.  Returns the function and the
    largest relative error of the polynomial, or (None, nan) when the theory has no value."""
    import pybamm
    from cmfqsar import cellmodel as CM
    x = np.linspace(0.02, 3.5, 88)
    d = np.array([M.properties(1000.0 * xi, T, p)["diffusivity"] for xi in x])
    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        return None, float("nan")
    coefficients = np.polyfit(x, np.log(d), 8)
    error = float(np.max(np.abs(np.exp(np.polyval(coefficients, x)) / d - 1.0)))

    def diffusivity(c_e, temperature):
        c = pybamm.minimum(CM._at_least(c_e, 20.0), 3500.0) / 1000.0
        value = float(coefficients[0])
        for k in coefficients[1:]:
            value = value * c + float(k)
        return pybamm.exp(value)
    return diffusivity, error


def cell(F: dict, ions: dict) -> list:
    """The reference cell with the diffusion coefficient of A from the theory."""
    import run_cellmodel as RC
    from cmfqsar import cellmodel as CM
    four = CM.measured_electrolyte(coldest=None)
    p = CM.published_parameters(RC.BASE)
    out = []
    for T, rates in ((ROOM, RC.STRESS_RATES), (COLD, (CELL_COLD_RATE,))):
        made = {v: diffusivity_function(ions[f"A|{v}|{T:g}"], T) for v in ("own", "two")}
        for rate in rates:
            common = dict(cycles=1, base=RC.BASE, kind=RC.STRESS_MODEL, cycle=CM.discharge(rate),
                          temperature=T, parameters=p, details=True)
            ref = CM.run_cell(four, **common)
            entry = {"temperature": T, "rate": float(rate), "reference": float(ref.final),
                     "runs": {}}
            for v, (f, error) in made.items():
                if f is None:
                    entry["runs"][v] = {"usable": False, "ended": "the theory has no value",
                                        "change": float("nan"), "inside": False,
                                        "polynomial_error": error}
                    continue
                changed = dict(four)
                changed[RC.DIFFUSIVITY] = f
                run = CM.run_cell(changed, **common)
                usable = bool(run.ok and run.at_cutoff and np.isfinite(run.final))
                change = float(run.final / ref.final - 1.0) if usable else float("nan")
                entry["runs"][v] = {"usable": usable, "ended": run.termination, "change": change,
                                    "inside": bool(usable and abs(change) <= CELL_SHARE),
                                    "polynomial_error": error}
                log(f"cell {T:g} K, {rate:g}C, {v}: {100 * change:+.1f} %")
            out.append(entry)
    return out


def run(results: str = RESULTS, with_cell: bool = True) -> dict:
    t0 = time.time()
    F = functions()
    ions, fits = {}, {}
    for which in ("A", "B"):
        for T in TEMPERATURES:
            found = M.fit(T, table(F, which, T, FIT_MOLARITIES), starts=STARTS, seed=SEED)
            key = f"{which}|own|{T:g}"
            ions[key] = found[0][1]
            fits[key] = {"misfit": found[0][0], "spread": spread(found),
                         "at_fit": compare(found[0][1], F, which, T, FIT_MOLARITIES)}
            log(f"{key}: misfit {found[0][0]:.4f} ({time.time() - t0:.0f} s)")
    for target, source in (("A", "B"), ("B", "A")):
        for T in TEMPERATURES:
            kappa = table(F, target, T, FIT_MOLARITIES, ("conductivity",))["conductivity"]
            for v in TRANSFERS:
                cost, p = transfer(ions[f"{source}|own|{T:g}"], T, kappa, v == "three")
                key = f"{target}|{v}|{T:g}"
                ions[key] = p
                fits[key] = {"misfit": cost}
    out = {"molarities": list(MOLARITIES), "fit_molarities": list(FIT_MOLARITIES),
           "temperatures": list(TEMPERATURES), "fits": fits,
           "ions": {k: asdict(p) for k, p in ions.items()},
           "grid": {k: compare(p, F, k.split("|")[0], float(k.split("|")[2]), MOLARITIES)
                    for k, p in ions.items()}}
    if os.path.exists(ROUTE):
        with open(ROUTE, encoding="utf-8") as fh:
            route = json.load(fh)["ratios"]
        out["route"] = {"A": route["A from B|c"], "B": route["B from A|c"]}
    out["cell"] = cell(F, ions) if with_cell else []
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "msa_transport.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def inside(values, limits) -> bool:
    return all(np.isfinite(v) and limits[0] <= v <= limits[1] for v in values)


def factor(values) -> float:
    """The largest deviation from 1 of a list of ratios, as a factor."""
    v = np.asarray(values, float)
    if not np.all(np.isfinite(v)) or np.any(v <= 0.0):
        return float("inf")
    return float(np.exp(np.max(np.abs(np.log(v)))))


def read(o: dict) -> dict:
    """The verdicts of the reading rule and the eight expectations."""
    g = o["grid"]
    verdict = {}
    for v in TRANSFERS:
        room = {t: inside(g[f"{t}|{v}|{ROOM:g}"]["diffusivity"], ROOM_LIMITS) for t in "AB"}
        cold = {t: inside(g[f"{t}|{v}|{COLD:g}"]["diffusivity"], COLD_LIMITS) for t in "AB"}
        verdict[v] = {"room": room, "cold": cold, "passes_room": all(room.values()),
                      "passes_cold": all(cold.values())}
    own = o["fits"]
    e1 = all(abs(x - 1.0) <= OWN_SHARE for t in "AB" for name in ("conductivity", "diffusivity")
             for x in own[f"{t}|own|{ROOM:g}"]["at_fit"][name])
    cold_a = own[f"A|own|{COLD:g}"]["at_fit"]
    e2 = any(abs(x - 1.0) > OWN_COLD_SHARE for name in ("conductivity", "diffusivity",
                                                        "thermodynamic_factor")
             for x in cold_a[name]) or any(abs(x) > OWN_COLD_NUMBER
                                           for x in cold_a["transference"])
    worst = max(factor(g[f"{t}|two|{ROOM:g}"]["diffusivity"]) for t in "AB")
    loose = sum(max(s["spread"][n] for n in ("sigma", "association", "bjerrum")) > SPREAD
                for k, s in own.items() if "|own|" in k)
    cells = o.get("cell") or []
    room_cells = [e["runs"]["two"]["inside"] for e in cells if e["temperature"] == ROOM]
    cold_cells = [e["runs"]["two"]["inside"] for e in cells if e["temperature"] == COLD]
    expectations = {
        "1": bool(e1), "2": bool(e2), "3": verdict["two"]["passes_room"],
        "4": bool(worst >= ROUTE_FACTOR),
        "5": not verdict["two"]["passes_cold"] and not verdict["three"]["passes_cold"],
        "6": all(verdict["two"][k] == verdict["three"][k] for k in ("room", "cold")),
        "7": bool(loose >= 4),
        "8": bool(cells and all(room_cells) and not any(cold_cells)) if cells else None}
    return {"verdict": verdict, "expectations": expectations, "worst_room_factor": worst,
            "loose_fits": int(loose)}


LABEL = {"own": "fitted to the electrolyte itself (a fit, not a prediction)",
         "two": "ions of the other electrolyte, two quantities fitted to the conductivity",
         "three": "ions of the other electrolyte, three quantities fitted to the conductivity"}
HEAD = {"conductivity": "Conductivity", "diffusivity": "Diffusion coefficient",
        "transference": "Transference number (difference)",
        "thermodynamic_factor": "Thermodynamic factor"}


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "msa_transport.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    r = read(o)
    g, ms = o["grid"], o["molarities"]
    cols = " | ".join(f"{m:g} mol/L" for m in ms)
    rule = "---|" * len(ms)
    L = ["# The electrolyte properties from the mean spherical approximation (BT14)", "",
         "A = " + NAMES["A"] + "; B = " + NAMES["B"] + ". The theory (`cmfqsar/msa.py`) computes "
         "the conductivity, the salt diffusion coefficient, the cation transference number and "
         "the thermodynamic factor from seven quantities of the ions and the solvent. Unless a "
         "heading says otherwise, a number is the computed value divided by the measured one; "
         "1 is exact.", ""]
    for T, limits, key in ((ROOM, ROOM_LIMITS, "room"), (COLD, COLD_LIMITS, "cold")):
        L += [f"## Predicted diffusion coefficient over the measured one at {T:g} K (tolerated "
              f"between {limits[0]:g} and {limits[1]:g})", "",
              f"| Electrolyte | How the seven quantities are set | {cols} | Tolerated |",
              "|---|---|" + rule + "---|"]
        for t in "AB":
            for v in ("own",) + TRANSFERS:
                x = g[f"{t}|{v}|{T:g}"]["diffusivity"]
                ok = inside(x, limits)
                L.append(f"| {t} | {LABEL[v]} | " + " | ".join(f"{a:.2f}" for a in x)
                         + f" | {'yes' if ok else 'no'} |")
            if "route" in o:
                x = o["route"][t][f"{T:g}"]
                L.append(f"| {t} | for comparison: measured conductivity and the ratio of the "
                         "other electrolyte at the same concentration and 298.15 K "
                         "(run_measured_route.py) | "
                         + " | ".join(f"{a:.2f}" for a in x)
                         + f" | {'yes' if inside(x, limits) else 'no'} |")
        L.append("")
    L += ["## Predicted diffusion coefficient over the measured one at all temperatures (two "
          "quantities fitted to the conductivity)", "",
          f"| Electrolyte | Temperature, K | {cols} |", "|---|---|" + rule]
    for t in "AB":
        for T in o["temperatures"]:
            L.append(f"| {t} | {T:g} | " + " | ".join(
                f"{a:.2f}" for a in g[f"{t}|two|{T:g}"]["diffusivity"]) + " |")
    L += ["", "## The other two properties of A, predicted from the ions of B (two quantities "
          "fitted to the conductivity)", "",
          f"| Property | Temperature, K | {cols} |", "|---|---|" + rule]
    for name, text in (("transference", "Transference number, predicted minus measured"),
                       ("thermodynamic_factor", "Thermodynamic factor, predicted over measured")):
        for T in o["temperatures"]:
            L.append(f"| {text} | {T:g} | " + " | ".join(
                f"{a:+.2f}" if name == "transference" else f"{a:.2f}"
                for a in g[f"A|two|{T:g}"][name]) + " |")
    L += ["", "## How well the theory describes an electrolyte when all seven quantities are "
          "fitted to it", "",
          "Largest deviation over the eight fitted concentrations (0.25 to 2 mol/L): as a "
          "factor for the conductivity, the diffusion coefficient and the thermodynamic factor, "
          "as a difference for the transference number. B has no measured thermodynamic factor "
          "here.", "",
          "| Electrolyte | Temperature, K | Conductivity | Diffusion coefficient | Transference "
          "number | Thermodynamic factor |", "|---|---|---|---|---|---|"]
    for t in "AB":
        for T in o["temperatures"]:
            a = o["fits"][f"{t}|own|{T:g}"]["at_fit"]
            tdf = f"{factor(a['thermodynamic_factor']):.2f}" if "thermodynamic_factor" in a \
                else "not measured"
            L.append(f"| {t} | {T:g} | {factor(a['conductivity']):.2f} | "
                     f"{factor(a['diffusivity']):.2f} | "
                     f"{max(abs(x) for x in a['transference']):.2f} | {tdf} |")
    L += ["", "## The fitted quantities", "",
          "| Electrolyte | Temperature, K | Cation diffusion coefficient at infinite dilution, "
          "1e-10 m2/s | Anion diffusion coefficient at infinite dilution, 1e-10 m2/s | Ion "
          "diameter, nm | Pairing constant, L/mol | Viscosity coefficient, L/mol | Bjerrum "
          "length, nm | Solvent viscosity, mPa s | Quantities at a limit of their allowed range |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for t in "AB":
        for T in o["temperatures"]:
            p = o["ions"][f"{t}|own|{T:g}"]
            L.append(f"| {t} | {T:g} | {1e10 * p['d_cation']:.2f} | {1e10 * p['d_anion']:.2f} | "
                     f"{1e9 * p['sigma']:.2f} | {1e3 * p['association']:.3g} | "
                     f"{1e3 * p['viscosity_b']:.2f} | {1e9 * p['bjerrum']:.2f} | "
                     f"{1e3 * p['eta0']:.2f} | {'; '.join(at_edge(p)) or 'none'} |")
    L += ["", "Allowed ranges: sum of the two ion diffusion coefficients 0.1 to 100 (1e-10 m2/s), "
          "share of the cation 0.1 to 0.6, ion diameter 0.3 to 1.2 nm, pairing constant 0.001 "
          "to 1000 L/mol, viscosity coefficient 0 to 3 L/mol, Bjerrum length 1 to 6 nm, solvent "
          "viscosity 0.2 to 20 mPa s.",
          "", "## Are the seven quantities fixed by the data?", "",
          f"Of {STARTS} starts of each fit, those whose misfit is within "
          f"{100 * (NEAR_BEST - 1):.0f} % of the best. For three quantities, the largest value "
          "among them divided by the smallest; 1 means that every such start found the same "
          "value.", "",
          "| Electrolyte | Temperature, K | Starts that fit equally well | Ion diameter | Pairing "
          "constant | Bjerrum length |", "|---|---|---|---|---|---|"]
    for t in "AB":
        for T in o["temperatures"]:
            s = o["fits"][f"{t}|own|{T:g}"]["spread"]
            L.append(f"| {t} | {T:g} | {s['starts']} | {s['sigma']:.2f} | "
                     f"{s['association']:.3g} | {s['bjerrum']:.2f} |")
    if o.get("cell"):
        L += ["", "## The reference cell with the diffusion coefficient of A from the theory", "",
              "Change of the discharge capacity against the measured coefficient (Chen 2020 "
              f"cell, DFN model; within {100 * CELL_SHARE:g} % passes).", "",
              "| Temperature, K | Rate, C | " + " | ".join(LABEL[v] for v in ("own", "two"))
              + " |", "|---|---|---|---|"]
        for e in o["cell"]:
            cells = []
            for v in ("own", "two"):
                c = e["runs"][v]
                cells.append(f"{100 * c['change']:+.1f} %" if c["usable"] else
                             f"no capacity ({c['ended'] or 'the discharge did not end at the cutoff'})")
            L.append(f"| {e['temperature']:g} | {e['rate']:g} | " + " | ".join(cells) + " |")
    L += ["", "## The expectations written before the run", ""]
    text = {"1": "the fit describes the conductivity and the diffusion coefficient at 298.15 K "
                 "within 10 %",
            "2": "the fit does not describe all four properties of A at 263.15 K",
            "3": "two fitted quantities: tolerated at room temperature in both directions",
            "4": "not closer than the route with a measured ratio (largest deviation "
                 f"{r['worst_room_factor']:.2f} as a factor, against 1.26)",
            "5": "no transfer is tolerated cold in both directions",
            "6": "three fitted quantities give the same verdicts as two",
            "7": f"the quantities are not fixed by the data ({r['loose_fits']} of 8 fits)",
            "8": "the cell is within 5 % at 298.15 K and not at 263.15 K"}
    for k, held in r["expectations"].items():
        L.append(f"{k}. {text[k]}: " + ("not run" if held is None else "held" if held
                                         else "did not hold"))
    L += ["", f"Run time {o['seconds']:.0f} s.", ""]
    out = "\n".join(L)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(out)
    return out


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

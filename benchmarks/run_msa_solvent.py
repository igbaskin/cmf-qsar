#!/usr/bin/env python
"""
The theory of ionic solutions with the solvent quantities set from measurements (item BT14).

The question
------------
run_msa_transport.py fitted all seven quantities of the mean spherical approximation
(`cmfqsar/msa.py`).  The fits moved the two quantities of the solvent, its Bjerrum length and
its viscosity, to the limits of their allowed ranges, and the fitted ions did not transfer from
one electrolyte to the other.  Two readings were open: the theory fails, or the fitted solvent
values spoil it.  Here the two solvent quantities are not fitted.  They are set from measured
values of the solvent without salt.

The solvent values
------------------
  A  LiPF6 in EC:EMC 3:7 by weight.
     Relative permittivity 18.7 +- 0.4, measured at 21 C by dielectric relaxation spectroscopy
     (Self, Hahn and Persson, Energy Environ. Mater. 7 (2024) e12494).  One temperature only:
     the same value is used at all four temperatures.  This is an assumption.
     Viscosity 1.30, 1.11, 0.97 and 0.87 mPa s at 10, 20, 30 and 40 C (Logan and co-workers,
     J. Electrochem. Soc. 165 (2018) A21, tables II to V, the rows without salt).
  B  LiPF6 in PC:EC:DMC 10:27:63.  No measured value of this solvent was found.
     Viscosity: that of EC:DMC 30:70 by weight, the nearest measured blend (same tables):
     1.11, 0.95, 0.83 and 0.73 mPa s.  This is a substitute, not a measurement of B.
     Relative permittivity: an estimate, 25.  The sum of the permittivities of the pure
     solvents weighted by volume gives 33 for B and 24 for A, where 18.7 is measured; 33 times
     18.7 / 24 is 25.  The test is repeated with 20 and with 33.
The viscosity at a temperature is read from the line of ln(viscosity) against 1 / T through the
four measured points.  298.15 and 283.15 K lie between the points; 263.15 K lies 20 K below
the coldest point and is an extrapolation.

The variants, each at 263.15, 283.15, 298.15 and 313.15 K
---------------------------------------------------------
  own5   the Bjerrum length and the solvent viscosity are set as above.  The other five
         quantities (the two ion diffusion coefficients, the ion diameter, the pairing constant
         and the viscosity coefficient) are fitted to all measured properties of the electrolyte
         itself, at 0.25 to 2 mol/L in steps of 0.25.  A fit, not a prediction.
  one    the ions of the OTHER electrolyte (its "own5" fit at the same temperature) are placed
         in the solvent of the target: its Bjerrum length, and the ion diffusion coefficients
         multiplied by the ratio of the two solvent viscosities.  One quantity, the viscosity
         coefficient, is fitted to the conductivity of the target.
  onek   as "one", and the pairing constant is fitted to the conductivity as well.
The predicted properties are compared with the measured ones at 0.5, 1, 1.5 and 2 mol/L.

READING RULE AND EXPECTATIONS (written before any fit of this script was run)
---------------------------------------------------------------------------
The limits are those of run_measured_route.py: "tolerated at room temperature" when all four
ratios of the diffusion coefficient at 298.15 K are between 0.67 and 1.6, "tolerated cold" when
all four at 263.15 K are between 0.93 and 1.10.  The theory with measured solvent values passes
at a temperature when "one" is tolerated in both directions (A from B, B from A) with the
permittivity 25 for B, and the verdict is the same with 20 and with 33.
  1. "own5" describes A worse than the fit of all seven quantities: at 298.15 K its misfit is
     more than twice as large, and one of the four properties misses by more than 20 % (the
     transference number by more than 0.1) at some fitted concentration.
  2. In at least three of the four "own5" fits of A, one of the five fitted quantities ends at
     a limit of its allowed range.
  3. "one" is not tolerated at room temperature in both directions.
  4. "one" is not tolerated cold in either direction.
  5. "one" is not closer than the route with a measured ratio: its largest deviation at
     298.15 K, as a factor, is not below 1.26.
  6. The four verdicts of "one" (A and B, room and cold) are the same for the three
     permittivities of B.
  7. The thermodynamic factor of A from the ions of B ("one", 298.15 K) is not within 20 % of
     the measured one at all four concentrations.
  8. "onek" gives the same four verdicts as "one".
  9. The cell with the diffusion coefficient of A from "one": the capacity is within 5 % at
     298.15 K at all four rates, and not at 263.15 K.
If expectations 3 to 5 hold, the failure of run_msa_transport.py does not come from the fitted
solvent values.

Result of the run (22 December 2026)
------------------------------------
The theory does not pass, and it is worse than with fitted solvent values.  Expectations 3 to 8
held; 1, 2 and 9 did not.
  * "one" at 298.15 K: A from the ions of B is 0.42 to 0.45 of the measured coefficient (0.78
    to 0.90 with seven fitted quantities), B from the ions of A is 1.17 to 1.89 (0.88 to 1.85).
    Neither direction is tolerated.  At 263.15 K: 0.19 to 0.20 (A) and 3.9 to 65 (B).
  * The verdicts are the same with the permittivity 20 and 33 for B.  With 20, A at 298.15 K
    is 0.64 to 0.74, which is still outside at 2 mol/L.
  * "onek" is not better: A 0.48 to 0.51, B 1.66 to 5.49 at 298.15 K.
  * The thermodynamic factor of A from the ions of B is 0.13 to 0.21 of the measured one, and
    the transference number is 0.08 to 0.23 too high at 298.15 K.
  * "own5": with the measured solvent values the fit of A is about twice as far from the data
    as with seven quantities at 298.15 K (misfit 1.20 against 0.63, so expectation 1, which
    asked for more than twice, did not hold) and 15 times as far at 263.15 K.  It misses the
    conductivity and the thermodynamic factor of A by up to a factor 1.36 at 298.15 K.  The
    pairing constant of A is at its lowest value at 298.15 and 313.15 K only (two of four
    fits).  The ion diameter of B is at its lowest value (0.3 nm) at three temperatures.
    Six to eight of the eight starts reach the best fit.
  * The cell with "one": -0.7 and -3.9 % at 1 and 1.5 C, -30 and -50 % at 2 and 2.5 C at
    298.15 K; -93 % at 263.15 K.
So the failure of run_msa_transport.py does not come from the fitted solvent values.  The
fitted values compensated a part of what the theory lacks.

Usage
-----
    python benchmarks/run_msa_solvent.py           # about 1 minute, then the table
    python benchmarks/run_msa_solvent.py --report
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
import run_msa_transport as T7                                    # noqa: E402

RESULTS = os.path.join(HERE, "results", "msa_solvent")
SEVEN = os.path.join(T7.RESULTS, "msa_transport.json")
ROOM, COLD = T7.ROOM, T7.COLD
MOLARITIES, FIT_MOLARITIES, TEMPERATURES = T7.MOLARITIES, T7.FIT_MOLARITIES, T7.TEMPERATURES
STARTS, SEED = 8, 20261223
FIVE = ("d_sum", "t0", "sigma", "association", "viscosity_b")
#: temperatures (K) and viscosities (Pa s) of the solvent without salt
VISCOSITY_AT = (283.15, 293.15, 303.15, 313.15)
VISCOSITY = {"A": (1.30e-3, 1.11e-3, 0.97e-3, 0.87e-3),          # EC:EMC 30:70, measured
             "B": (1.11e-3, 0.95e-3, 0.83e-3, 0.73e-3)}          # EC:DMC 30:70, a substitute
PERMITTIVITY_A = 18.7
PERMITTIVITY_B = (25.0, 20.0, 33.0)                              # the first is the main value
TRANSFERS = ("one", "onek")
MISFIT_FACTOR, OWN_SHARE, OWN_NUMBER, TDF_SHARE = 2.0, 0.20, 0.10, 0.20


def log(msg: str) -> None:
    print(msg, flush=True)


def viscosity(which: str, temperature: float) -> float:
    """The viscosity of the solvent: the line of ln(viscosity) against 1 / T."""
    slope, level = np.polyfit(1.0 / np.asarray(VISCOSITY_AT), np.log(VISCOSITY[which]), 1)
    return float(np.exp(level + slope / temperature))


def solvent(which: str, temperature: float, permittivity_b: float):
    """The Bjerrum length and the viscosity of the solvent of electrolyte `which`."""
    eps = PERMITTIVITY_A if which == "A" else permittivity_b
    return M.bjerrum_length(eps, temperature), viscosity(which, temperature)


def own5(F: dict, which: str, temperature: float, permittivity_b: float):
    """The fit of the five ion quantities with the solvent quantities set."""
    bjerrum, eta0 = solvent(which, temperature, permittivity_b)
    stokes = 1.0e-3 / eta0
    first = M.Ions(d_cation=2.0e-10 * stokes, d_anion=5.0e-10 * stokes, sigma=0.6e-9,
                   association=1.0e-3, viscosity_b=0.5e-3, bjerrum=bjerrum, eta0=eta0)
    return M.fit(temperature, T7.table(F, which, temperature, FIT_MOLARITIES), free=FIVE,
                 fixed=first, starts=STARTS, seed=SEED)


def transfer(source: M.Ions, bjerrum: float, eta0: float, temperature: float,
             conductivity: dict, with_association: bool):
    """The ions of `source` in a solvent with `bjerrum` and `eta0`; the viscosity coefficient
    (and the pairing constant) fitted to the conductivity of the target."""
    from scipy.optimize import least_squares
    low_b, high_b, _ = M.BOUNDS["viscosity_b"]
    low_k, high_k, _ = M.BOUNDS["association"]
    placed = replace(source.scaled(source.eta0 / eta0), bjerrum=bjerrum)

    def ions(x):
        p = replace(placed, viscosity_b=float(x[0]))
        return replace(p, association=float(np.exp(x[1]))) if with_association else p

    lower = [low_b] + ([np.log(low_k)] if with_association else [])
    upper = [high_b] + ([np.log(high_k)] if with_association else [])
    best = None
    for b0 in (source.viscosity_b, 0.3e-3, 1.0e-3, 2.0e-3):
        x0 = [min(max(b0, low_b + 1e-6), high_b - 1e-6)]
        if with_association:
            x0.append(np.log(min(max(source.association, 2 * low_k), high_k / 2)))
        res = least_squares(
            lambda x: M.residuals(ions(x), temperature, {"conductivity": conductivity}), x0,
            bounds=(lower, upper), x_scale=[3e-4] + [1.0] * int(with_association), max_nfev=300)
        if best is None or res.cost < best[0]:
            best = (float(res.cost), ions(res.x))
    return 2.0 * best[0], best[1]


def cell(ions: dict) -> list:
    """The reference cell with the diffusion coefficient of A from "own5" and from "one"."""
    import run_cellmodel as RC
    from cmfqsar import cellmodel as CM
    four = CM.measured_electrolyte(coldest=None)
    p = CM.published_parameters(RC.BASE)
    eps = f"{PERMITTIVITY_B[0]:g}"
    out = []
    for T, rates in ((ROOM, RC.STRESS_RATES), (COLD, (T7.CELL_COLD_RATE,))):
        made = {v: T7.diffusivity_function(ions[f"A|{v}|{T:g}|{eps}"], T)
                for v in ("own5", "one")}
        for rate in rates:
            common = dict(cycles=1, base=RC.BASE, kind=RC.STRESS_MODEL, cycle=CM.discharge(rate),
                          temperature=T, parameters=p, details=True)
            ref = CM.run_cell(four, **common)
            entry = {"temperature": T, "rate": float(rate), "runs": {}}
            for v, (f, error) in made.items():
                if f is None:
                    entry["runs"][v] = {"usable": False, "ended": "the theory has no value",
                                        "change": float("nan"), "inside": False}
                    continue
                changed = dict(four)
                changed[RC.DIFFUSIVITY] = f
                run = CM.run_cell(changed, **common)
                usable = bool(run.ok and run.at_cutoff and np.isfinite(run.final))
                change = float(run.final / ref.final - 1.0) if usable else float("nan")
                entry["runs"][v] = {"usable": usable, "ended": run.termination, "change": change,
                                    "inside": bool(usable and abs(change) <= T7.CELL_SHARE),
                                    "polynomial_error": error}
                log(f"cell {T:g} K, {rate:g}C, {v}: {100 * change:+.1f} %")
            out.append(entry)
    return out


def run(results: str = RESULTS, with_cell: bool = True) -> dict:
    t0 = time.time()
    F = T7.functions()
    ions, fits = {}, {}
    for eps in PERMITTIVITY_B:
        for which in ("A", "B"):
            for T in TEMPERATURES:
                key = f"{which}|own5|{T:g}|{eps:g}"
                if which == "A" and eps != PERMITTIVITY_B[0]:      # A does not depend on it
                    first = f"A|own5|{T:g}|{PERMITTIVITY_B[0]:g}"
                    ions[key], fits[key] = ions[first], fits[first]
                    continue
                found = own5(F, which, T, eps)
                ions[key] = found[0][1]
                near = [c for c, _ in found if c <= T7.NEAR_BEST * found[0][0] + 1e-9]
                fits[key] = {"misfit": found[0][0], "starts_at_best": len(near),
                             "at_fit": T7.compare(found[0][1], F, which, T, FIT_MOLARITIES)}
                log(f"{key}: misfit {found[0][0]:.4f} ({time.time() - t0:.0f} s)")
        for target, source in (("A", "B"), ("B", "A")):
            for T in TEMPERATURES:
                kappa = T7.table(F, target, T, FIT_MOLARITIES, ("conductivity",))["conductivity"]
                bjerrum, eta0 = solvent(target, T, eps)
                for v in TRANSFERS:
                    cost, p = transfer(ions[f"{source}|own5|{T:g}|{eps:g}"], bjerrum, eta0, T,
                                       kappa, v == "onek")
                    key = f"{target}|{v}|{T:g}|{eps:g}"
                    ions[key], fits[key] = p, {"misfit": cost}
    out = {"molarities": list(MOLARITIES), "temperatures": list(TEMPERATURES),
           "permittivities_b": list(PERMITTIVITY_B), "permittivity_a": PERMITTIVITY_A,
           "solvent": {f"{w}|{T:g}": {"viscosity": viscosity(w, T)} for w in "AB"
                       for T in TEMPERATURES},
           "fits": fits, "ions": {k: asdict(p) for k, p in ions.items()},
           "grid": {k: T7.compare(p, F, k.split("|")[0], float(k.split("|")[2]), MOLARITIES)
                    for k, p in ions.items()}}
    if os.path.exists(SEVEN):
        with open(SEVEN, encoding="utf-8") as fh:
            seven = json.load(fh)
        out["seven"] = {"misfit": {f"{w}|{T:g}": seven["fits"][f"{w}|own|{T:g}"]["misfit"]
                                   for w in "AB" for T in TEMPERATURES},
                        "two": {f"{w}|{T:g}": seven["grid"][f"{w}|two|{T:g}"]["diffusivity"]
                                for w in "AB" for T in (ROOM, COLD)},
                        "route": seven.get("route")}
    out["cell"] = cell(ions) if with_cell else []
    out["seconds"] = round(time.time() - t0, 1)
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, "msa_solvent.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def edges(p: dict) -> list:
    """The fitted quantities (of the five) that ended at a limit of their allowed range."""
    values = M.from_ions(M.Ions(**p))
    out = []
    for name in FIVE:
        x = M._encode(name, values[name])
        if x < 0.01 or x > 0.99:
            out.append(T7.SHORT[name] + (" (lowest allowed)" if x < 0.5 else " (highest allowed)"))
    return out


def verdicts(o: dict, variant: str, eps: float) -> dict:
    g = o["grid"]
    return {f"{t} {name}": T7.inside(g[f"{t}|{variant}|{T:g}|{eps:g}"]["diffusivity"], limits)
            for t in "AB" for name, T, limits in (("room", ROOM, T7.ROOM_LIMITS),
                                                  ("cold", COLD, T7.COLD_LIMITS))}


def read(o: dict) -> dict:
    """The verdict of the reading rule and the nine expectations."""
    g, f = o["grid"], o["fits"]
    main = o["permittivities_b"][0]
    v = {eps: verdicts(o, "one", eps) for eps in o["permittivities_b"]}
    same = all(v[eps] == v[main] for eps in v)
    a = f[f"A|own5|{ROOM:g}|{main:g}"]
    miss = any(abs(x - 1.0) > OWN_SHARE for name in ("conductivity", "diffusivity",
                                                     "thermodynamic_factor")
               for x in a["at_fit"][name]) or any(abs(x) > OWN_NUMBER
                                                  for x in a["at_fit"]["transference"])
    seven = o.get("seven", {}).get("misfit", {}).get(f"A|{ROOM:g}")
    e1 = None if seven is None else bool(a["misfit"] > MISFIT_FACTOR * seven and miss)
    at_limit = sum(bool(edges(o["ions"][f"A|own5|{T:g}|{main:g}"])) for T in o["temperatures"])
    worst = max(T7.factor(g[f"{t}|one|{ROOM:g}|{main:g}"]["diffusivity"]) for t in "AB")
    tdf = g[f"A|one|{ROOM:g}|{main:g}"]["thermodynamic_factor"]
    cells = o.get("cell") or []
    room = [e["runs"]["one"]["inside"] for e in cells if e["temperature"] == ROOM]
    cold = [e["runs"]["one"]["inside"] for e in cells if e["temperature"] == COLD]
    expectations = {
        "1": e1, "2": bool(at_limit >= 3),
        "3": not (v[main]["A room"] and v[main]["B room"]),
        "4": not v[main]["A cold"] and not v[main]["B cold"],
        "5": bool(worst >= T7.ROUTE_FACTOR), "6": bool(same),
        "7": not all(np.isfinite(x) and abs(x - 1.0) <= TDF_SHARE for x in tdf),
        "8": verdicts(o, "onek", main) == v[main],
        "9": bool(all(room) and not any(cold)) if cells else None}
    return {"verdicts": {f"{eps:g}": v[eps] for eps in v}, "same": same,
            "passes_room": bool(same and v[main]["A room"] and v[main]["B room"]),
            "passes_cold": bool(same and v[main]["A cold"] and v[main]["B cold"]),
            "expectations": expectations, "worst_room_factor": worst,
            "fits_at_limit": int(at_limit)}


LABEL = {"own5": "five ion quantities fitted to the electrolyte itself (a fit, not a prediction)",
         "one": "ions of the other electrolyte, one quantity fitted to the conductivity",
         "onek": "ions of the other electrolyte, two quantities fitted to the conductivity"}


def report(results: str = RESULTS) -> str:
    with open(os.path.join(results, "msa_solvent.json"), encoding="utf-8") as fh:
        o = json.load(fh)
    r = read(o)
    g, ms = o["grid"], o["molarities"]
    main = o["permittivities_b"][0]
    cols = " | ".join(f"{m:g} mol/L" for m in ms)
    rule = "---|" * len(ms)

    def row(values, sign=False):
        return " | ".join((f"{a:+.2f}" if sign else f"{a:.2f}") for a in values)

    L = ["# The mean spherical approximation with the solvent quantities set from measurements "
         "(BT14)", "",
         "A = " + T7.NAMES["A"] + "; B = " + T7.NAMES["B"] + ". The Bjerrum length and the "
         "viscosity of the solvent are not fitted. For A they come from a measured permittivity "
         f"({o['permittivity_a']:g}, at 21 C, used at every temperature) and measured viscosities "
         "of the solvent without salt. For B no measured value was found: the viscosity is that "
         "of the nearest measured blend (EC:DMC 30:70) and the permittivity is an estimate "
         f"({main:g}; repeated with " + " and ".join(f"{e:g}" for e in o["permittivities_b"][1:])
         + "). Unless a heading says otherwise, a number is the computed value divided by the "
         "measured one; 1 is exact.", "",
         "## The solvent values used", "",
         "| Electrolyte | Temperature, K | Solvent viscosity, mPa s | Bjerrum length, nm |",
         "|---|---|---|---|"]
    for t in "AB":
        for T in o["temperatures"]:
            eps = o["permittivity_a"] if t == "A" else main
            L.append(f"| {t} | {T:g} | {1e3 * o['solvent'][f'{t}|{T:g}']['viscosity']:.2f} | "
                     f"{1e9 * M.bjerrum_length(eps, T):.2f} |")
    L += ["", "The viscosity at 263.15 K is an extrapolation: the coldest measured point is "
          "283.15 K.", ""]
    for T, limits in ((ROOM, T7.ROOM_LIMITS), (COLD, T7.COLD_LIMITS)):
        L += [f"## Predicted diffusion coefficient over the measured one at {T:g} K (tolerated "
              f"between {limits[0]:g} and {limits[1]:g})", "",
              f"| Electrolyte | How the quantities are set | {cols} | Tolerated |",
              "|---|---|" + rule + "---|"]
        for t in "AB":
            for v in ("own5",) + TRANSFERS:
                x = g[f"{t}|{v}|{T:g}|{main:g}"]["diffusivity"]
                L.append(f"| {t} | {LABEL[v]} | {row(x)} | "
                         f"{'yes' if T7.inside(x, limits) else 'no'} |")
            if "seven" in o:
                x = o["seven"]["two"][f"{t}|{T:g}"]
                L.append(f"| {t} | for comparison: all seven quantities fitted, ions of the other "
                         f"electrolyte, two fitted to the conductivity (run_msa_transport.py) | "
                         f"{row(x)} | {'yes' if T7.inside(x, limits) else 'no'} |")
                if o["seven"].get("route"):
                    x = o["seven"]["route"][t][f"{T:g}"]
                    L.append(f"| {t} | for comparison: measured conductivity and the ratio of "
                             "the other electrolyte at the same concentration and 298.15 K "
                             f"(run_measured_route.py) | {row(x)} | "
                             f"{'yes' if T7.inside(x, limits) else 'no'} |")
        L.append("")
    L += ["## The prediction with one fitted quantity, for the three permittivities of B", "",
          f"| Electrolyte | Temperature, K | Permittivity of B | {cols} | Tolerated |",
          "|---|---|---|" + rule + "---|"]
    for t in "AB":
        for T, limits in ((ROOM, T7.ROOM_LIMITS), (COLD, T7.COLD_LIMITS)):
            for eps in o["permittivities_b"]:
                x = g[f"{t}|one|{T:g}|{eps:g}"]["diffusivity"]
                L.append(f"| {t} | {T:g} | {eps:g} | {row(x)} | "
                         f"{'yes' if T7.inside(x, limits) else 'no'} |")
    L += ["", "## The prediction with one fitted quantity at all temperatures", "",
          f"| Electrolyte | Temperature, K | {cols} |", "|---|---|" + rule]
    for t in "AB":
        for T in o["temperatures"]:
            L.append(f"| {t} | {T:g} | {row(g[f'{t}|one|{T:g}|{main:g}']['diffusivity'])} |")
    L += ["", "## The other properties of A, predicted from the ions of B (one fitted quantity)",
          "", f"| Property | Temperature, K | {cols} |", "|---|---|" + rule]
    for name, text in (("conductivity", "Conductivity after the fit, computed over measured"),
                       ("transference", "Transference number, predicted minus measured"),
                       ("thermodynamic_factor", "Thermodynamic factor, predicted over measured")):
        for T in o["temperatures"]:
            L.append(f"| {text} | {T:g} | "
                     f"{row(g[f'A|one|{T:g}|{main:g}'][name], name == 'transference')} |")
    L += ["", "## How well the theory describes an electrolyte when five quantities are fitted "
          "to it", "",
          "Largest deviation over the eight fitted concentrations (0.25 to 2 mol/L): as a "
          "factor, for the transference number as a difference. The misfit is the sum of the "
          "squared differences of the fit; the column after it is the same sum when all seven "
          "quantities are fitted.", "",
          "| Electrolyte | Temperature, K | Conductivity | Diffusion coefficient | Transference "
          "number | Thermodynamic factor | Misfit | Misfit with seven fitted quantities | Starts "
          f"of {STARTS} that reach the best fit |", "|---|---|---|---|---|---|---|---|---|"]
    for t in "AB":
        for T in o["temperatures"]:
            s = o["fits"][f"{t}|own5|{T:g}|{main:g}"]
            a = s["at_fit"]
            tdf = f"{T7.factor(a['thermodynamic_factor']):.2f}" if "thermodynamic_factor" in a \
                else "not measured"
            seven = o.get("seven", {}).get("misfit", {}).get(f"{t}|{T:g}")
            L.append(f"| {t} | {T:g} | {T7.factor(a['conductivity']):.2f} | "
                     f"{T7.factor(a['diffusivity']):.2f} | "
                     f"{max(abs(x) for x in a['transference']):.2f} | {tdf} | {s['misfit']:.3f} | "
                     + ("not run" if seven is None else f"{seven:.3f}")
                     + f" | {s['starts_at_best']} |")
    L += ["", "## The fitted ion quantities", "",
          "| Electrolyte | Temperature, K | Cation diffusion coefficient at infinite dilution, "
          "1e-10 m2/s | Anion diffusion coefficient at infinite dilution, 1e-10 m2/s | Ion "
          "diameter, nm | Pairing constant, L/mol | Viscosity coefficient, L/mol | Quantities at "
          "a limit of their allowed range |", "|---|---|---|---|---|---|---|---|"]
    for t in "AB":
        for T in o["temperatures"]:
            p = o["ions"][f"{t}|own5|{T:g}|{main:g}"]
            L.append(f"| {t} | {T:g} | {1e10 * p['d_cation']:.2f} | {1e10 * p['d_anion']:.2f} | "
                     f"{1e9 * p['sigma']:.2f} | {1e3 * p['association']:.3g} | "
                     f"{1e3 * p['viscosity_b']:.2f} | {'; '.join(edges(p)) or 'none'} |")
    L += ["", "Allowed ranges: sum of the two ion diffusion coefficients 0.1 to 100 (1e-10 m2/s), "
          "share of the cation 0.1 to 0.6, ion diameter 0.3 to 1.2 nm, pairing constant 0.001 "
          "to 1000 L/mol, viscosity coefficient 0 to 3 L/mol."]
    if o.get("cell"):
        L += ["", "## The reference cell with the diffusion coefficient of A from the theory", "",
              "Change of the discharge capacity against the measured coefficient (Chen 2020 "
              f"cell, DFN model; within {100 * T7.CELL_SHARE:g} % passes).", "",
              "| Temperature, K | Rate, C | " + " | ".join(LABEL[v] for v in ("own5", "one"))
              + " |", "|---|---|---|---|"]
        for e in o["cell"]:
            cells = []
            for v in ("own5", "one"):
                c = e["runs"][v]
                cells.append(f"{100 * c['change']:+.1f} %" if c["usable"] else
                             f"no capacity ({c['ended'] or 'the discharge did not end at the cutoff'})")
            L.append(f"| {e['temperature']:g} | {e['rate']:g} | " + " | ".join(cells) + " |")
    L += ["", "## The reading rule", "",
          "With measured solvent values the theory "
          + ("passes" if r["passes_room"] else "does not pass") + " at 298.15 K and "
          + ("passes" if r["passes_cold"] else "does not pass") + " at 263.15 K.",
          "", "## The expectations written before the run", ""]
    text = {"1": "the fit of five quantities describes A worse than the fit of seven (misfit "
                 "more than twice as large, one property off by more than 20 %)",
            "2": f"a fitted quantity of A ends at a limit in at least three of four fits "
                 f"({r['fits_at_limit']} of 4)",
            "3": "one fitted quantity: not tolerated at room temperature in both directions",
            "4": "one fitted quantity: not tolerated cold in either direction",
            "5": "not closer than the route with a measured ratio (largest deviation "
                 f"{r['worst_room_factor']:.2f} as a factor, against 1.26)",
            "6": "the verdicts are the same for the three permittivities of B",
            "7": "the thermodynamic factor of A is not predicted within 20 %",
            "8": "two fitted quantities give the same verdicts as one",
            "9": "the cell is within 5 % at 298.15 K and not at 263.15 K"}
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

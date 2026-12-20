#!/usr/bin/env python
"""
An all-solid-state cell as the target of plan item MS9.

What this benchmark does
------------------------
``run_cellmodel.py`` passes predicted material parameters to a cell with a liquid electrolyte.
This benchmark passes them to a cell with a solid electrolyte:

    lithium metal | solid electrolyte | positive electrode with solid electrolyte in its pores

The cell model is the same one (the Doyle-Fuller-Newman model of PyBaMM), built with a
lithium-metal negative electrode. A solid electrolyte is a single-ion conductor: only the
lithium ions move. In the cell model this is an electrolyte with a cation transference number
of 1. Its lithium concentration then stays uniform, it obeys Ohm's law, and of the four
transport parameters of a liquid electrolyte only the conductivity is left
(``cmfqsar.cellmodel.solid_state_parameters``).

The cell is constructed, not measured. The positive electrode is the one of the published set
Chen2020. The layer of solid electrolyte between the electrodes is dense and 30 micrometres
thick, which is an assumed design value. The cell has no resistance of the interfaces beyond
the exchange-current densities, no loss of contact and no lithium filaments. No published
discharge belongs to it, so every statement here is about what the cell model does with its
inputs, and none is a comparison with a measured cell.

The solid electrolytes are the three of ``run_conductivity.py`` (plan item MS8) that have a
measured conductivity: a garnet (Li6.5La3Zr1.5Ta0.5O12), a perovskite (La0.56Li0.33TiO3) and a
sulfide (Li10GeP2S12). The three cells differ in one number, the conductivity.

Stages
------
* ``reference``: every cell at four discharge rates, with the measured conductivity. Beside
  them the same cell with the liquid electrolyte of Chen2020, and a cell whose electrolyte
  conducts 100 times better than the best of the three. An audit: the salt diffusion
  coefficient and the thermodynamic factor must change nothing.
* ``scan``: one input at a time is changed, as in the scan stage of ``run_cellmodel.py``.
  Reading A changes every input by a factor of 2 (a shift of 0.05 V for the open-circuit
  voltage). Reading B changes an input by its stated deviation.
* ``conductivity``: the response of the cell to the conductivity, and what the prediction of
  MS8 gives: its point, the two ends of its 95 % interval, and two simpler values (the
  bond-valence landscape, and the mean of the other measured conductivities). And how far the
  conductivity may be from the measured value before the capacity changes by 5 %.
* ``channels``: the parameters of MS9 that belong to the positive electrode (its diffusion
  coefficient, the shift of its voltage, its Bruggeman exponent, its exchange-current density)
  are drawn from their deviations, one at a time, and the solid-state cell is run per draw.

Expectations, written before the first run
------------------------------------------
1. The lithium concentration in the electrolyte is one value in every run (relative range
   below 1e-6), and a factor of 10 on the salt diffusion coefficient or of 3 on the
   thermodynamic factor changes the capacity by less than 1e-6 A.h.
2. At one tenth of the one-hour rate the three cells give the same capacity to 1 %.
3. At the one-hour rate the sulfide cell is within 1 % of the cell that conducts 100 times
   better. At twice that rate each oxide cell loses more than 5 % against it.
4. In reading A at twice the one-hour rate, the conductivity or the Bruggeman exponent is the
   largest input for the two oxide cells, and the diffusion coefficient in the particles is
   the largest for the sulfide cell.
5. The interval of MS8 holds the capacity of the measured conductivity for 3 of 3 cells, and
   its lower end gives no discharge for 3 of 3. The point of MS8 gives no discharge for the
   two oxides and a capacity within 5 % for the sulfide.
6. At the one-hour rate the conductivity of each oxide may be too low by less than one decade
   before the capacity changes by 5 %.

Usage
-----
    python benchmarks/run_cellmodel.py            # once: the parameter set of MS9
    python benchmarks/run_conductivity.py         # once: the conductivities of MS8
    python benchmarks/run_cellmodel_solid.py      # this benchmark, then the table
    python benchmarks/run_cellmodel_solid.py --stage scan
    python benchmarks/run_cellmodel_solid.py --report

Every stage writes its own file under ``benchmarks/results/cellmodel_solid``, and a stage whose
file is there is not run again.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import run_cellmodel as RC                                                    # noqa: E402

RESULTS = os.path.join(HERE, "results", "cellmodel_solid")
#: the parameter set of ``run_cellmodel.py`` and the conductivities of ``run_conductivity.py``
PARAMETERS = RC.RESULTS
CONDUCTIVITIES = os.path.join(HERE, "results", "conductivity", "conductivity.json")
STAGES = ("reference", "scan", "conductivity", "channels", "finish")

#: the discharge rates, in multiples of the one-hour rate, and the one the text names first
RATES = (0.1, 0.5, 1.0, 2.0)
FOCUS = 1.0
FASTEST = 2.0
TEMPERATURE = 298.15
#: an input limits the cell when it moves the capacity by more than this share
LIMIT = 0.05
#: the cell that the conductivity does not limit: this many times the best measured value
AMPLE = 100.0
#: the audit: these two entries must have no effect in a single-ion conductor
NULL_FACTORS = (("Electrolyte diffusivity [m2.s-1]", 10.0), ("Thermodynamic factor", 3.0))
NULL_TOLERANCE = 1e-6
#: the response curve: the conductivity as the measured value times 10 to these powers
DECADES = tuple(round(-3.0 + 0.25 * k, 2) for k in range(21))
#: how many times each parameter of the positive electrode is drawn
DRAWS = 100
SEED = 0
#: one siemens per centimetre in siemens per metre
PER_CM = 100.0

CONDUCTIVITY = "Electrolyte conductivity [S.m-1]"
METAL_EXCHANGE = "Exchange-current density for lithium metal electrode [A.m-2]"
#: the parameters of MS9 that the solid-state cell reads. The conductivity of the liquid
#: electrolyte is not among them: the model behind it describes mixtures of liquid solvents
CHANNEL_NAMES = ("Positive particle diffusivity [m2.s-1]", "Positive electrode OCP [V]",
                 "Positive electrode Bruggeman coefficient (electrolyte)",
                 "Positive electrode exchange-current density [A.m-2]")

SCAN_INPUTS = (
    {"key": "conductivity", "label": "conductivity of the solid electrolyte",
     "name": CONDUCTIVITY, "kind": "scale", "deviation": "others",
     "source": "MS8, the distance of the mean of the other measured conductivities"},
    {"key": "bruggeman_positive", "label": "Bruggeman exponent of the solid electrolyte in the "
     "positive electrode", "name": "Positive electrode Bruggeman coefficient (electrolyte)",
     "kind": "scale", "deviation": ("factor", RC.SCAN_BRUGGEMAN_RATIO),
     "source": "MS9, 1.91 against 1.5"},
    {"key": "separator_thickness", "label": "thickness of the solid-electrolyte layer",
     "name": "Separator thickness [m]", "kind": "scale", "deviation": None, "source": ""},
    {"key": "particle_positive", "label": "diffusion coefficient in the particles of the "
     "positive electrode", "name": "Positive particle diffusivity [m2.s-1]", "kind": "scale",
     "deviation": None, "source": ""},
    {"key": "exchange_positive", "label": "exchange-current density, positive electrode",
     "name": "Positive electrode exchange-current density [A.m-2]", "kind": "scale",
     "deviation": ("factor", RC.EXCHANGE_SPREAD),
     "source": f"MS9, a stated spread of a factor of {RC.EXCHANGE_SPREAD:g}"},
    {"key": "exchange_metal", "label": "exchange-current density, lithium metal",
     "name": METAL_EXCHANGE, "kind": "scale", "deviation": ("factor", RC.EXCHANGE_SPREAD),
     "source": f"the same factor of {RC.EXCHANGE_SPREAD:g}, assumed here"},
    {"key": "electronic_positive", "label": "electronic conductivity of the positive electrode",
     "name": "Positive electrode conductivity [S.m-1]", "kind": "scale", "deviation": None,
     "source": ""},
    {"key": "ocp_positive", "label": "open-circuit voltage, positive electrode",
     "name": "Positive electrode OCP [V]", "kind": "shift", "deviation": None, "source": ""},
)

log = RC.log


# --------------------------------------------------------------------------- #
# The solid electrolytes and one run of the cell
# --------------------------------------------------------------------------- #
def electrolytes(path: str = CONDUCTIVITIES) -> List[dict]:
    """The solid electrolytes of plan item MS8 that have a measured conductivity, with the
    conductivities in S/m: the measured one, the point and the 95 % interval of MS8, the one of
    the bond-valence landscape, and the mean of the other measured values."""
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is missing: run benchmarks/run_conductivity.py first")
    with open(path, encoding="utf-8") as fh:
        record = json.load(fh)
    others = {row["structure"]: row for row in record["comparison"]["rows"]}
    out = []
    for s in record["structures"]:
        if not s.get("measured") or s["structure"] not in others:
            continue
        row = others[s["structure"]]
        measured = float(s["measured"]["sigma"])
        low, median, high = (float(v) for v in s["log10_sigma_interval"])

        def per_metre(log10_per_cm: float) -> float:
            return float(PER_CM * 10.0 ** float(log10_per_cm))

        out.append({
            "key": s["structure"], "compound": s["compound"],
            "measured": PER_CM * measured, "what": s["measured"].get("what", ""),
            "source": s["measured"].get("source", ""),
            "point": per_metre(s["log10_sigma_point"]),
            "interval": [per_metre(low), per_metre(high)], "median": per_metre(median),
            "bond_valence": per_metre(s["log10_sigma_bond_valence"]),
            "others": per_metre(np.log10(measured) + float(row["others_mean_minus_measured"])),
        })
    if not out:
        raise SystemExit(f"{path} holds no structure with a measured conductivity")
    return sorted(out, key=lambda e: e["measured"])


def short_name(compound: str) -> str:
    """The name of a solid electrolyte without the formula in brackets."""
    return compound.split(" (")[0].strip()


def capacity_of(run) -> Tuple[float, str]:
    """The capacity of one run in A.h, and how the discharge ended.

    A discharge that could not start delivers nothing: its capacity is zero, and that is a
    result. This is the cell whose voltage is below the lower limit at the first instant, and
    the cell whose positive electrode is full of lithium when it is fully charged. A set of
    parameters that the cell model refuses, and a run that failed in the solver, have no
    capacity; the first is called "refused".
    """
    if RC._usable(run):
        return float(run.final), "voltage limit"
    if not getattr(run, "started", True):
        return 0.0, "no discharge"
    message = run.message or run.termination or "failed"
    return float("nan"), ("refused" if message.startswith("refused") else message[:120])


def uniform(run) -> float:
    """The relative range of the lithium concentration in the electrolyte during one run."""
    lo, hi = run.concentration
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi == 0:
        return float("nan")
    return float((hi - lo) / hi)


def one_run(conductivity: float, rate: float, overrides: Optional[dict] = None,
            parameters=None):
    """One discharge of the solid-state cell with this conductivity."""
    from cmfqsar import cellmodel as CM
    p = CM.solid_state_parameters(conductivity) if parameters is None else parameters
    return CM.run_solid_cell({CONDUCTIVITY: float(conductivity), **dict(overrides or {})},
                             rate=rate, parameters=p, temperature=TEMPERATURE)


def capacity_at(conductivity: float, rate: float, parameters, dead_below: float = 0.0
                ) -> Tuple[float, str]:
    """The capacity of the cell with this conductivity, and how the discharge ended.

    `dead_below` is a conductivity at which the cell already gave no discharge. A smaller
    conductivity is not run, because less conductivity cannot give more capacity: the answer
    is no discharge. This matters for the lower ends of the intervals of MS8, which are more
    than twenty decades below the measured values; there the cell model cannot find its first
    state and fails, where the right answer is that the cell delivers nothing.
    """
    if float(conductivity) <= float(dead_below):
        return 0.0, "no discharge"
    return capacity_of(one_run(conductivity, rate, parameters=parameters))


def liquid_parameters():
    """The cell with lithium metal and the liquid electrolyte of the published set: the
    published separator and the published transport parameters."""
    from cmfqsar import cellmodel as CM
    import pybamm
    p = CM.published_parameters(RC.BASE)
    metal = pybamm.ParameterValues(CM.SOLID_METAL_SOURCE)
    for name in CM.SOLID_METAL_ENTRIES:
        p.update({name: metal[name]}, check_already_exists=False)
    return p


def write(results: str, name: str, record: dict) -> str:
    path = os.path.join(results, name)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(record, fh, indent=1)
    return path


def read(results: str, name: str) -> Optional[dict]:
    path = os.path.join(results, name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Stage 1: the cells at their measured conductivities
# --------------------------------------------------------------------------- #
def stage_reference(results: str) -> dict:
    from cmfqsar import cellmodel as CM
    t0 = time.time()
    cells = electrolytes()
    p = CM.solid_state_parameters(1.0)
    rows, worst = [], 0.0
    ample = AMPLE * max(e["measured"] for e in cells)
    for label, sigma in [(e["key"], e["measured"]) for e in cells] + [("ample", ample)]:
        caps, ended = [], []
        for rate in RATES:
            run = one_run(sigma, rate, parameters=p)
            c, how = capacity_of(run)
            caps.append(c)
            ended.append(how)
            if how == "voltage limit":
                worst = max(worst, uniform(run))
        rows.append({"key": label, "conductivity": float(sigma), "capacity": caps,
                     "ended": ended})
        log(f"  {label}: {sigma:.3g} S/m, " + ", ".join(
            f"{c:.3f} A.h at {r:g}C" for r, c in zip(RATES, caps)))
    lp = liquid_parameters()
    liquid = []
    for rate in RATES:
        run = CM.run_solid_cell(rate=rate, parameters=lp, temperature=TEMPERATURE)
        liquid.append(capacity_of(run)[0])
    log("  liquid electrolyte: " + ", ".join(f"{c:.3f}" for c in liquid))
    # the audit: two entries that a single-ion conductor does not read
    middle = cells[0]["measured"]
    base = capacity_of(one_run(middle, FASTEST, parameters=p))[0]
    audit = []
    for name, factor in NULL_FACTORS:
        entry = p[name]
        changed = ((lambda *a, _f=entry, _v=factor: _v * _f(*a)) if callable(entry)
                   else factor * float(entry))
        c = capacity_of(one_run(middle, FASTEST, {name: changed}, parameters=p))[0]
        audit.append({"name": name, "factor": factor, "change": float(c - base)})
        log(f"  audit: {name} times {factor:g} changes the capacity by {c - base:+.2e} A.h")
    out = {"rates": list(RATES), "temperature": TEMPERATURE, "cells": rows,
           "liquid": liquid, "ample": float(ample),
           "electrolytes": cells, "audit": audit, "audit_rate": FASTEST,
           "audit_conductivity": float(middle), "largest_concentration_range": float(worst),
           "design": design_of(p), "seconds": round(time.time() - t0, 1)}
    write(results, "reference.json", out)
    return out


def design_of(p) -> dict:
    """The numbers of the constructed cell that the table states."""
    width, height = float(p["Electrode width [m]"]), float(p["Electrode height [m]"])
    nominal = float(p["Nominal cell capacity [A.h]"])
    return {"separator_thickness": float(p["Separator thickness [m]"]),
            "separator_fraction": float(p["Separator porosity"]),
            "positive_thickness": float(p["Positive electrode thickness [m]"]),
            "electrolyte_fraction": float(p["Positive electrode porosity"]),
            "active_fraction": float(p["Positive electrode active material volume fraction"]),
            "bruggeman": float(p["Positive electrode Bruggeman coefficient (electrolyte)"]),
            "nominal_capacity": nominal, "area": width * height,
            "current_density_1c": nominal / (width * height),
            "concentration": float(p["Initial concentration in electrolyte [mol.m-3]"])}


# --------------------------------------------------------------------------- #
# Stage 2: which inputs the capacity depends on most
# --------------------------------------------------------------------------- #
def scan_levels(spec: dict, cell: dict) -> dict:
    """The two values of one input that each reading runs. Reading B is None for an input
    without a stated deviation. For the conductivity it is the distance of the mean of the
    other measured conductivities from the measured one, as a factor, in both directions."""
    a = ((1.0 / RC.SCAN_FACTOR, RC.SCAN_FACTOR) if spec["kind"] == "scale"
         else (-RC.SCAN_SHIFT, RC.SCAN_SHIFT))
    b = None
    if spec["deviation"] == "others":
        f = max(cell["others"] / cell["measured"], cell["measured"] / cell["others"])
        b = (1.0 / f, f)
    elif spec["deviation"] is not None:
        size = float(spec["deviation"][1])
        b = (1.0 / size, size)
    return {"a": a, "b": b}


def largest_change(rec: dict, base: float, reading: str) -> float:
    """The largest change of the capacity over the two runs of one reading, as a share of the
    base capacity; not a number when the input has no such reading or a run failed."""
    if reading not in rec:
        return float("nan")
    shares = [abs(RC.scan_share(base, c)) for c in rec[reading]["capacity"]]
    return float(max(shares)) if all(np.isfinite(shares)) else float("nan")


def stage_scan(results: str) -> dict:
    from cmfqsar import cellmodel as CM
    from cmfqsar.interfaces import CellParameter
    t0 = time.time()
    p = CM.solid_state_parameters(1.0)
    conditions = []
    for cell in electrolytes():
        for rate in RATES:
            base, how = capacity_of(one_run(cell["measured"], rate, parameters=p))
            if how != "voltage limit":
                raise SystemExit(f"{cell['key']} at {rate:g}C: the cell with the measured "
                                 f"conductivity gave no usable discharge ({how})")
            entry = {"key": cell["key"], "rate": float(rate), "reference": base, "inputs": {}}
            for spec in SCAN_INPUTS:
                parameter = CellParameter(name=spec["name"], kind=spec["kind"],
                                          value=1.0 if spec["kind"] == "scale" else 0.0)
                start = cell["measured"] if spec["name"] == CONDUCTIVITY else p[spec["name"]]
                levels = scan_levels(spec, cell)
                rec = {"label": spec["label"], "source": spec["source"]}
                for reading in ("a", "b"):
                    if levels[reading] is None:
                        continue
                    runs = [capacity_of(one_run(cell["measured"], rate, {
                        spec["name"]: parameter.apply(start, float(v))}, parameters=p))
                        for v in levels[reading]]
                    rec[reading] = {"levels": [float(v) for v in levels[reading]],
                                    "capacity": [r[0] for r in runs],
                                    "ended": [r[1] for r in runs]}
                entry["inputs"][spec["key"]] = rec
            first = max(entry["inputs"], key=lambda k: np.nan_to_num(
                largest_change(entry["inputs"][k], base, "a"), nan=-1.0))
            log(f"  {cell['key']} at {rate:g}C: {base:.3f} A.h; the largest input of reading A "
                f"is the {entry['inputs'][first]['label']} "
                f"({100 * largest_change(entry['inputs'][first], base, 'a'):.1f} %)")
            conditions.append(entry)
    out = {"conditions": conditions, "factor": RC.SCAN_FACTOR, "shift": RC.SCAN_SHIFT,
           "seconds": round(time.time() - t0, 1)}
    write(results, "scan.json", out)
    return out


# --------------------------------------------------------------------------- #
# Stage 3: the conductivity that MS8 predicts, and the one the cell needs
# --------------------------------------------------------------------------- #
def stage_conductivity(results: str) -> dict:
    from cmfqsar import cellmodel as CM
    t0 = time.time()
    p = CM.solid_state_parameters(1.0)
    rows = []
    for cell in electrolytes():
        for rate in RATES:
            factors = [10.0 ** d for d in DECADES]
            curve = [capacity_of(one_run(cell["measured"] * f, rate, parameters=p))
                     for f in factors]
            caps = [c for c, _ in curve]
            base = caps[DECADES.index(0.0)]
            tol = CM.tolerated_range(factors, caps, 1.0, LIMIT * base, log=True)
            dead = max([cell["measured"] * f for f, (_, how) in zip(factors, curve)
                        if how == "no discharge"], default=0.0)
            named = {}
            for what in ("point", "median", "bond_valence", "others"):
                c, how = capacity_at(cell[what], rate, p, dead)
                named[what] = {"conductivity": cell[what], "capacity": c, "ended": how}
            ends = [capacity_at(s, rate, p, dead) for s in cell["interval"]]
            finite = [c for c, _ in ends if np.isfinite(c)]
            holds = bool(len(finite) == 2 and min(finite) <= base <= max(finite))
            rows.append({
                "key": cell["key"], "rate": float(rate), "reference": base,
                "decades": list(DECADES), "capacity": caps, "ended": [h for _, h in curve],
                "tolerated_factor": [tol["low"], tol["high"]],
                "tolerated_ends": [tol["low_ends"], tol["high_ends"]],
                "decades_too_low": float(-np.log10(tol["low"])),
                "no_discharge_below": float(dead),
                "named": named,
                "interval": {"conductivity": cell["interval"],
                             "capacity": [c for c, _ in ends], "ended": [h for _, h in ends],
                             "holds_the_reference": holds},
            })
            log(f"  {cell['key']} at {rate:g}C: the conductivity may be "
                f"{rows[-1]['decades_too_low']:.2f} decades too low; the point of MS8 gives "
                f"{named['point']['capacity']:.3f} of {base:.3f} A.h")
    with open(CONDUCTIVITIES, encoding="utf-8") as fh:
        ms8 = json.load(fh)
    out = {"rows": rows, "limit": LIMIT,
           "interval_width_against_barrier_sd": [
               {"barrier_sd": float(s["barrier_sd"]), "width": float(s["width"])}
               for s in ms8["sensitivity"]],
           "width_attempt_frequency_only": float(ms8["width_attempt_frequency_only"]),
           "seconds": round(time.time() - t0, 1)}
    write(results, "conductivity.json", out)
    return out


def barrier_sd_for(width: float, table: Sequence[dict]) -> Optional[float]:
    """The standard deviation of a barrier, in eV, at which the 95 % interval of the predicted
    conductivity is `width` decades wide, read from the table of MS8 by linear interpolation in
    the logarithm of both. None when `width` is outside the table."""
    rows = sorted(table, key=lambda r: r["width"])
    w = np.log([r["width"] for r in rows])
    s = np.log([r["barrier_sd"] for r in rows])
    if not (rows[0]["width"] <= width <= rows[-1]["width"]):
        return None
    return float(np.exp(np.interp(np.log(width), w, s)))


# --------------------------------------------------------------------------- #
# Stage 4: the parameters of the positive electrode, drawn from their deviations
# --------------------------------------------------------------------------- #
def read_channels(parameters: str = PARAMETERS):
    from cmfqsar.interfaces import CellParameterSet
    path = os.path.join(parameters, "parameters.json")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is missing: run benchmarks/run_cellmodel.py first")
    pset = CellParameterSet.read(path)
    return [pset[name] for name in CHANNEL_NAMES]


def draw_channel(parameter, conductivity: float, rate: float, draws: int = DRAWS,
                 seed: int = SEED, parameters=None) -> dict:
    """One parameter drawn `draws` times, the solid-state cell run per draw."""
    from cmfqsar import cellmodel as CM
    p = CM.solid_state_parameters(conductivity) if parameters is None else parameters
    values = parameter.draw(int(draws), np.random.default_rng(int(seed)))
    caps, ended = [], []
    for v in values:
        c, how = capacity_of(one_run(conductivity, rate, {
            parameter.name: parameter.apply(p[parameter.name], float(v))}, parameters=p))
        caps.append(c)
        ended.append(how)
    return summarise_draws(caps, ended)


def summarise_draws(caps: Sequence[float], ended: Sequence[str]) -> dict:
    """The interval of the capacity over the draws that gave one. A draw with no discharge
    counts with a capacity of zero. A draw that the cell model refused or that failed in the
    solver is left out; `failed` is the share of both, and `refused` the share of the first."""
    c = np.asarray(caps, float)
    good = c[np.isfinite(c)]
    return {"draws": int(len(c)), "failed": float(np.mean(~np.isfinite(c))) if len(c) else 0.0,
            "refused": float(np.mean([h == "refused" for h in ended])) if len(ended) else 0.0,
            "no_discharge": float(np.mean([h == "no discharge" for h in ended]))
            if len(ended) else 0.0,
            "interval": [float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5))]
            if len(good) > 1 else [float("nan")] * 2,
            "median": float(np.median(good)) if len(good) else float("nan"),
            "variance": float(np.var(good)) if len(good) > 1 else float("nan")}


def stage_channels(results: str, draws: int = DRAWS) -> dict:
    from cmfqsar import cellmodel as CM
    t0 = time.time()
    p = CM.solid_state_parameters(1.0)
    channels = read_channels()
    # the rows are kept as they are finished, so that a run that stops is continued
    kept = read(results, "channels_partial.json") or {"draws": int(draws), "rows": []}
    if kept["draws"] != int(draws):
        kept = {"draws": int(draws), "rows": []}
    rows = kept["rows"]
    done = {(r["key"], r["name"]) for r in rows}
    for cell in electrolytes():
        base, _ = capacity_of(one_run(cell["measured"], FOCUS, parameters=p))
        for parameter in channels:
            if (cell["key"], parameter.name) in done:
                continue
            rec = draw_channel(parameter, cell["measured"], FOCUS, draws, parameters=p)
            at_value, how = capacity_of(one_run(cell["measured"], FOCUS, {
                parameter.name: parameter.apply(p[parameter.name], float(parameter.value))},
                parameters=p))
            lo, hi = rec["interval"]
            rec.update({"key": cell["key"], "name": parameter.name, "reference": base,
                        "predicted": bool(parameter.predicted),
                        "value": float(parameter.value), "units": parameter.units,
                        "at_the_value": at_value, "at_the_value_ended": how,
                        "holds_the_reference": bool(np.isfinite(lo) and lo <= base <= hi)})
            rows.append(rec)
            write(results, "channels_partial.json", kept)
            log(f"  {cell['key']}, {parameter.name}: {lo:.3f} to {hi:.3f} A.h around "
                f"{base:.3f}; the value itself gives {at_value:.3f}")
    for key in {r["key"] for r in rows}:
        mine = [r for r in rows if r["key"] == key]
        total = float(np.nansum([r["variance"] for r in mine]))
        for r in mine:
            r["share"] = float(r["variance"] / total) if total > 0 else float("nan")
    out = {"rows": rows, "rate": FOCUS, "draws": int(draws), "seed": SEED,
           "seconds": round(time.time() - t0, 1)}
    write(results, "channels.json", out)
    os.remove(os.path.join(results, "channels_partial.json"))
    return out


# --------------------------------------------------------------------------- #
# The expectations and the table
# --------------------------------------------------------------------------- #
def expectations(ref: dict, scan: dict, cond: dict) -> List[dict]:
    """The six expectations of the docstring, each with whether it held and the numbers."""
    rates = list(ref["rates"])
    cells = {c["key"]: c for c in ref["cells"]}
    solid = [e["key"] for e in ref["electrolytes"]]              # ordered by conductivity
    best, oxides = solid[-1], solid[:-1]
    names = {e["key"]: short_name(e["compound"]) for e in ref["electrolytes"]}

    def at(key: str, rate: float) -> float:
        return cells[key]["capacity"][rates.index(rate)]

    out = []
    worst = max(abs(a["change"]) for a in ref["audit"])
    out.append({"held": bool(ref["largest_concentration_range"] < NULL_TOLERANCE
                             and worst < NULL_TOLERANCE),
                "text": "The lithium concentration in the electrolyte is one value, and the "
                        "salt diffusion coefficient and the thermodynamic factor change nothing.",
                "found": f"largest relative range {ref['largest_concentration_range']:.1e}; "
                         f"largest change of the capacity {worst:.1e} A.h"})
    slow = [at(k, rates[0]) for k in solid]
    spread = (max(slow) - min(slow)) / max(slow)
    out.append({"held": bool(spread < 0.01),
                "text": f"At {rates[0]:g}C the three cells give the same capacity to 1 %.",
                "found": f"they differ by {100 * spread:.2f} %"})
    near = abs(at(best, FOCUS) - at("ample", FOCUS)) / at("ample", FOCUS)
    lost = [1.0 - at(k, FASTEST) / at("ample", FASTEST) for k in oxides]
    out.append({"held": bool(near < 0.01 and all(v > LIMIT for v in lost)),
                "text": f"At {FOCUS:g}C the sulfide cell is within 1 % of the cell that conducts "
                        f"{AMPLE:g} times better; at {FASTEST:g}C each oxide cell loses more "
                        f"than {100 * LIMIT:g} % against it.",
                "found": f"the sulfide cell is {100 * near:.2f} % away; the oxide cells lose "
                         + " and ".join(f"{100 * v:.1f} %" for v in lost)})
    first = {}
    for c in scan["conditions"]:
        if np.isclose(c["rate"], FASTEST):
            first[c["key"]] = max(c["inputs"], key=lambda k: np.nan_to_num(
                largest_change(c["inputs"][k], c["reference"], "a"), nan=-1.0))
    labels = {s["key"]: s["label"] for s in SCAN_INPUTS}
    ok = (all(first[k] in ("conductivity", "bruggeman_positive") for k in oxides)
          and first[best] == "particle_positive")
    out.append({"held": bool(ok),
                "text": f"In reading A at {FASTEST:g}C the conductivity or the Bruggeman exponent "
                        "is the largest input for the two oxide cells, and the diffusion "
                        "coefficient in the particles is the largest for the sulfide cell.",
                "found": "; ".join(f"{names[k]}: {labels[first[k]]}" for k in solid)})
    rows = {r["key"]: r for r in cond["rows"] if np.isclose(r["rate"], FOCUS)}
    holds = sum(rows[k]["interval"]["holds_the_reference"] for k in solid)
    dead = sum(rows[k]["interval"]["ended"][0] == "no discharge" for k in solid)
    point_dead = all(rows[k]["named"]["point"]["ended"] == "no discharge" for k in oxides)
    r = rows[best]
    point_near = abs(r["named"]["point"]["capacity"] - r["reference"]) <= LIMIT * r["reference"]
    out.append({"held": bool(holds == len(solid) and dead == len(solid) and point_dead
                             and point_near),
                "text": "The interval of MS8 holds the capacity of the measured conductivity "
                        "for 3 of 3 cells and its lower end gives no discharge for 3 of 3; the "
                        "point of MS8 gives no discharge for the two oxides and a capacity "
                        f"within {100 * LIMIT:g} % for the sulfide.",
                "found": f"holds {holds} of {len(solid)}; no discharge at the lower end for "
                         f"{dead} of {len(solid)}; the point gives "
                         + ", ".join(f"{rows[k]['named']['point']['capacity']:.3f} of "
                                     f"{rows[k]['reference']:.3f} A.h" for k in solid)})
    low = [rows[k]["decades_too_low"] for k in oxides]
    out.append({"held": bool(all(v < 1.0 for v in low)),
                "text": f"At {FOCUS:g}C the conductivity of each oxide may be too low by less "
                        f"than one decade before the capacity changes by {100 * LIMIT:g} %.",
                "found": " and ".join(f"{v:.2f} decades" for v in low)})
    return out


def summarise(results: str = RESULTS) -> dict:
    parts = {name: read(results, f"{name}.json")
             for name in ("reference", "scan", "conductivity", "channels")}
    missing = [k for k, v in parts.items() if v is None]
    if missing:
        raise SystemExit(f"the stages {', '.join(missing)} have not been run")
    out = dict(parts)
    out["expectations"] = expectations(parts["reference"], parts["scan"], parts["conductivity"])
    write(results, "cellmodel_solid.json", out)
    return out


def _n(v, digits: int = 3) -> str:
    return "none" if v is None or not np.isfinite(v) else f"{v:.{digits}f}"


def _g(v) -> str:
    return "none" if v is None or not np.isfinite(v) else f"{v:.2g}"


def _cap(c: float, how: str) -> str:
    if how in ("no discharge", "refused"):
        return how
    return _n(c) if np.isfinite(c) else "failed"


def table_lines(res: dict) -> List[str]:
    ref, scan, cond, chan = (res[k] for k in ("reference", "scan", "conductivity", "channels"))
    cells = ref["electrolytes"]
    names = {e["key"]: short_name(e["compound"]) for e in cells}
    d = ref["design"]
    out: List[str] = []
    w = out.append
    w("# An all-solid-state cell as the target of the cell-model scheme (plan item MS9)")
    w("")
    w("Written by `benchmarks/run_cellmodel_solid.py`. The cell is lithium metal | solid "
      "electrolyte | positive electrode with solid electrolyte in its pores, run with the "
      "Doyle-Fuller-Newman model of PyBaMM. A solid electrolyte is a single-ion conductor, so "
      "the cation transference number is 1 and the conductivity is the only transport "
      "parameter of the electrolyte that the cell reads.")
    w("")
    w("**The cell is constructed, not measured.** The positive electrode is the one of the "
      f"published set Chen2020 ({1e6 * d['positive_thickness']:.1f} micrometres thick, "
      f"{100 * d['active_fraction']:.1f} % active material and "
      f"{100 * d['electrolyte_fraction']:.1f} % solid electrolyte by volume, Bruggeman exponent "
      f"{d['bruggeman']:g}). The layer of solid electrolyte between the electrodes is dense and "
      f"{1e6 * d['separator_thickness']:g} micrometres thick, an assumed design value. The "
      f"one-hour rate (1C) is {d['current_density_1c'] / 10:.2f} mA/cm2. The cell has no "
      "resistance of the interfaces beyond the exchange-current densities, no loss of contact "
      "and no lithium filaments. No published discharge belongs to it.")
    w("")
    w("## The expectations, written before the first run")
    w("")
    w("| No. | Expectation | Held | Found |")
    w("|---:|---|---|---|")
    for i, e in enumerate(res["expectations"], 1):
        w(f"| {i} | {e['text']} | {'yes' if e['held'] else 'no'} | {e['found']} |")
    w("")
    w("## The cells at their measured conductivities")
    w("")
    w("Discharge capacity in A.h at 298 K. The three solid-state cells differ only in the "
      "conductivity of the electrolyte.")
    w("")
    w("| Electrolyte | Conductivity, S/m | " + " | ".join(f"{r:g}C" for r in ref["rates"]) + " |")
    w("|---|---:|" + "---:|" * len(ref["rates"]))
    for row in ref["cells"]:
        label = names.get(row["key"], f"a conductor {AMPLE:g} times better than the best")
        w(f"| {label} | {_g(row['conductivity'])} | "
          + " | ".join(_cap(c, h) for c, h in zip(row["capacity"], row["ended"])) + " |")
    w("| the liquid electrolyte of Chen2020, with its own separator | function of the "
      "concentration | " + " | ".join(_n(c) for c in ref["liquid"]) + " |")
    w("")
    w("The measured conductivities are those of plan item MS8: "
      + "; ".join(f"{names[e['key']]}, {e['what'] or 'as published'}" for e in cells) + ".")
    w("")
    w("## Which inputs the capacity depends on most")
    w("")
    w(f"One input at a time is changed. **Reading A** multiplies and divides every input by "
      f"{scan['factor']:g}; the open-circuit voltage is shifted by {scan['shift']:g} V up and "
      "down. The numbers are the largest change of the capacity, in per cent of the capacity "
      f"of the unchanged cell. An input limits the cell above {100 * LIMIT:g} %.")
    for cell in cells:
        rows = [c for c in scan["conditions"] if c["key"] == cell["key"]]
        w("")
        w(f"**{names[cell['key']]}, {_g(cell['measured'])} S/m. Reading A.**")
        w("")
        w("| Input | " + " | ".join(f"{c['rate']:g}C" for c in rows) + " |")
        w("|---|" + "---:|" * len(rows))
        keys = sorted((s["key"] for s in SCAN_INPUTS), key=lambda k: -np.nan_to_num(np.mean(
            [largest_change(c["inputs"][k], c["reference"], "a") for c in rows]), nan=1e9))
        for k in keys:
            vals = [largest_change(c["inputs"][k], c["reference"], "a") for c in rows]
            w(f"| {rows[0]['inputs'][k]['label']} | "
              + " | ".join("failed" if not np.isfinite(v) else f"{100 * v:.1f}" for v in vals)
              + " |")
    w("")
    w("**Reading B** changes an input by its stated deviation, in both directions: "
      + "; ".join(f"{s['label']}: {s['source']}" for s in SCAN_INPUTS if s["deviation"])
      + ". The numbers are again the largest change in per cent; 100 means that the cell "
        "delivers nothing.")
    w("")
    with_b = [s["key"] for s in SCAN_INPUTS if s["deviation"]]
    w("| Electrolyte | Rate | " + " | ".join(
        next(s["label"] for s in SCAN_INPUTS if s["key"] == k) for k in with_b) + " |")
    w("|---|---:|" + "---:|" * len(with_b))
    for c in scan["conditions"]:
        vals = [largest_change(c["inputs"][k], c["reference"], "b") for k in with_b]
        w(f"| {names[c['key']]} | {c['rate']:g}C | "
          + " | ".join("failed" if not np.isfinite(v) else f"{100 * v:.1f}" for v in vals) + " |")
    w("")
    w("## The conductivity that is predicted, and the one that the cell needs")
    w("")
    w(f"Capacity in A.h at {FOCUS:g}C when the conductivity of the solid electrolyte is not "
      "the measured one but a predicted one. The prediction of MS8 comes from hop barriers "
      "that a random forest predicts, through a hop network; its interval is the 95 % interval "
      "of the draws. The bond-valence landscape and the mean of the other measured "
      "conductivities are the two simpler values of MS8.")
    w("")
    w("| Electrolyte | Measured | Point of MS8 | Lower end of the interval | Upper end | "
      "Interval holds the measured cell | Bond-valence landscape | Mean of the others |")
    w("|---|---:|---:|---:|---:|---|---:|---:|")
    focus = [r for r in cond["rows"] if np.isclose(r["rate"], FOCUS)]
    for r in focus:
        n, iv = r["named"], r["interval"]
        w(f"| {names[r['key']]} | {_n(r['reference'])} | "
          f"{_cap(n['point']['capacity'], n['point']['ended'])} | "
          f"{_cap(iv['capacity'][0], iv['ended'][0])} | "
          f"{_cap(iv['capacity'][1], iv['ended'][1])} | "
          f"{'yes' if iv['holds_the_reference'] else 'no'} | "
          f"{_cap(n['bond_valence']['capacity'], n['bond_valence']['ended'])} | "
          f"{_cap(n['others']['capacity'], n['others']['ended'])} |")
    w("")
    w("The conductivities behind these columns, in S/m:")
    w("")
    w("| Electrolyte | Measured | Point of MS8 | Interval of MS8 | Bond-valence landscape | "
      "Mean of the others |")
    w("|---|---:|---:|---:|---:|---:|")
    for e in cells:
        w(f"| {names[e['key']]} | {_g(e['measured'])} | {_g(e['point'])} | "
          f"{_g(e['interval'][0])} to {_g(e['interval'][1])} | {_g(e['bond_valence'])} | "
          f"{_g(e['others'])} |")
    w("")
    w(f"**How far the conductivity may be from the measured value** before the capacity "
      f"changes by {100 * cond['limit']:g} %, in decades (powers of ten) below the measured "
      "value. A larger conductivity never changes the capacity by that much, so the upper "
      "side is open in every row.")
    w("")
    w("| Electrolyte | " + " | ".join(f"{r:g}C" for r in ref["rates"]) + " |")
    w("|---|" + "---:|" * len(ref["rates"]))
    for e in cells:
        mine = [r for r in cond["rows"] if r["key"] == e["key"]]
        w(f"| {names[e['key']]} | " + " | ".join(
            (_n(r["decades_too_low"], 2) + (" or more" if r["tolerated_ends"][0] == "open"
                                            else "")) for r in mine) + " |")
    w("")
    table = cond["interval_width_against_barrier_sd"]
    w("For comparison, the width of the 95 % interval of the conductivity that MS8 predicts, "
      "against the standard deviation of the predicted hop barrier: "
      + "; ".join(f"{t['barrier_sd']:.3f} eV gives {t['width']:.1f} decades"
                  for t in sorted(table, key=lambda t: -t["barrier_sd"]))
      + f". The attempt frequency alone gives {cond['width_attempt_frequency_only']:.1f} "
        "decades. An interval that is symmetric in the logarithm fits inside the tolerance "
        "when its width is at most twice the number in the table above.")
    needed = []
    smallest = min(table, key=lambda t: t["width"])
    for r in focus:
        width = 2.0 * r["decades_too_low"]
        sd = barrier_sd_for(width, table)
        if sd is not None:
            text = f"{sd:.3f} eV"
        elif width < smallest["width"]:
            text = (f"below {smallest['barrier_sd']:.3f} eV, the smallest value that MS8 "
                    f"tried (a width of {width:.2f} decades is asked for)")
        else:
            text = f"above the largest value that MS8 tried (a width of {width:.2f} decades)"
        needed.append(f"{names[r['key']]}: {text}")
    w("")
    w(f"The standard deviation of the barrier that this asks for at {FOCUS:g}C: "
      + "; ".join(needed) + ".")
    w("")
    w("## The parameters of the positive electrode, drawn from their deviations")
    w("")
    w(f"The parameters of MS9 that belong to the positive electrode, each drawn "
      f"{chan['draws']} times from its deviation with the others unchanged, at {chan['rate']:g}C. "
      "The interval is the 95 % interval of the capacity. A draw with no discharge counts "
      "with a capacity of zero. A draw that the cell model refuses is left out of the "
      "interval. The share is the share of the variance of the capacity among these four "
      "parameters. Where the interval does not hold the unchanged cell, the distance of "
      "the unchanged cell from the interval is given.")
    w("")
    w("A shift of the voltage curve changes how much lithium the positive electrode holds "
      "when the cell is fully charged, because the cell is charged to the same voltage limit. "
      "A curve shifted up by a volt leaves the electrode full, so nothing can be discharged. "
      "A curve shifted down leaves it emptier than the published curve does, so the cell "
      "delivers more than the unchanged cell; this is outside the range in which the curve was "
      "measured. A curve shifted down by about two volts gives less than no lithium, and the "
      "cell model refuses it.")
    w("")
    w("| Electrolyte | Parameter | Predicted | Capacity of the unchanged cell, A.h | Capacity "
      "at the predicted value | Interval | Holds the unchanged cell | Draws with no "
      "discharge, % | Draws the cell model refused, % | Draws that failed in the solver, % | "
      "Share of the variance, % |")
    w("|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for r in chan["rows"]:
        lo, hi = r["interval"]
        gap = max(lo - r["reference"], r["reference"] - hi, 0.0)
        holds = "yes" if r["holds_the_reference"] else f"no, by {gap:.1e} A.h"
        w(f"| {names[r['key']]} | {r['name']} | {'yes' if r['predicted'] else 'no'} | "
          f"{_n(r['reference'])} | {_cap(r['at_the_value'], r['at_the_value_ended'])} | "
          f"{_n(lo)} to {_n(hi)} | "
          f"{holds} | {100 * r['no_discharge']:.0f} | "
          f"{100 * r['refused']:.0f} | {100 * (r['failed'] - r['refused']):.0f} | "
          f"{_n(100 * r['share'], 1)} |")
    w("")
    w("## What this benchmark does not show")
    w("")
    w("- It does not compare the cell with a measured solid-state cell. There is no published "
      "parameter set with discharges for one in PyBaMM, and this benchmark does not add one.")
    w("- It does not describe the interfaces. In real solid-state cells the resistance of the "
      "interface between the electrolyte and the electrodes, the loss of contact on cycling "
      "and the growth of lithium filaments often limit the cell. The scan changes the two "
      "exchange-current densities, which is the only part of the interface in this model.")
    w("- The Bruggeman exponent of 1.5 is the value of the liquid cell. A pressed mixture of "
      "two solids can be much more winding, and the scan shows how strongly the cell responds.")
    w("- The exchange-current densities were fitted for liquid electrolytes. They are inputs "
      "here, not predictions.")
    return out


def report(results: str = RESULTS) -> str:
    """Write the table from the stored files. Returns the path of the table."""
    res = read(results, "cellmodel_solid.json")
    if res is None:
        raise SystemExit(f"{os.path.join(results, 'cellmodel_solid.json')} is missing: run "
                         "this benchmark first")
    out = os.path.join(results, "table.md")
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(table_lines(res)) + "\n")
    return out


def run(results: str = RESULTS, stages: Sequence[str] = STAGES, draws: int = DRAWS,
        force: bool = False) -> Optional[dict]:
    """The benchmark, in stages. Returns the summary when the last stage runs."""
    os.makedirs(results, exist_ok=True)
    todo = (("reference", lambda: stage_reference(results)),
            ("scan", lambda: stage_scan(results)),
            ("conductivity", lambda: stage_conductivity(results)),
            ("channels", lambda: stage_channels(results, draws)))
    for name, stage in todo:
        if name not in stages:
            continue
        if os.path.isfile(os.path.join(results, f"{name}.json")) and not force:
            log(f"{name}: there already; --force runs it again")
            continue
        log(f"{name}:")
        stage()
    if "finish" not in stages:
        return None
    return summarise(results)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    ap.add_argument("--report", action="store_true",
                    help="write the table from the stored result and stop")
    ap.add_argument("--draws", type=int, default=DRAWS,
                    help="how many times each parameter of the positive electrode is drawn")
    ap.add_argument("--results", default=RESULTS, help="where the result is written")
    ap.add_argument("--stage", action="append", choices=STAGES,
                    help="run only these stages; a stage whose file is there is not run again "
                         "(default: all of them)")
    ap.add_argument("--force", action="store_true",
                    help="run the stages again even where their files are there")
    args = ap.parse_args(argv)
    if not args.report:
        done = run(args.results, tuple(args.stage or STAGES), args.draws, args.force)
        if done is None:
            return 0
        for i, e in enumerate(done["expectations"], 1):
            log(f"expectation {i}: {'held' if e['held'] else 'did NOT hold'} ({e['found']})")
    log(f"the table: {report(args.results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

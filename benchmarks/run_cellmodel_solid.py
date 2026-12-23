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
thick, which is an assumed design value. The cell has no loss of contact and no lithium
filaments, and a resistance at the interfaces only in the last stage. No published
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
* ``interfaces``: a constant resistance at the interface of the solid electrolyte with the
  lithium metal, and one at the surface of the particles of the positive electrode, each
  scanned from 1 to 3000 ohm cm2. The capacity, the energy and the mean voltage of the
  discharge, and the resistance at which 5 % of the energy or of the capacity is lost.
* ``growth``: one of the two resistances grows with the square root of the time (the
  parabolic law), from zero. The resistance at which the energy falls to 95 % and to 80 % of
  the energy of the new cell, the number of cycles until then for six growth constants, and
  discharges of the cycled cell that check these numbers.
* ``lithium``: the lithium that the growing layers consume. A layer holds lithium in
  proportion to its resistance and its area. That lithium is taken from the lithium metal of
  the charged cell, and a discharge ends when the lithium metal is used up. The cycle life
  with this loss, for a cell built without a lithium foil and with foils of 5 and 20
  micrometres.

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

Expectations on the interface resistances, written after a first trial at the one-hour rate
and before the stage was run
----------------------------------------------------------------------------------------------
1. A resistance of 1e-12 ohm m2 at either interface changes the capacity and the energy by
   less than 1e-6 (A.h or W.h).
2. At the lithium metal, up to 100 ohm cm2, the mean voltage falls by the current density
   times the resistance, to 2 mV, in every run that keeps the capacity to 1 %.
3. At the particles, up to 1000 ohm cm2, it falls by the current density times the resistance
   divided by the ratio of the particle surface to the cell area, to 20 %.
4. At the one-hour rate, 100 ohm cm2 at the lithium metal loses more than 5 % of the energy
   and less than 5 % of the capacity, and 1000 ohm cm2 gives no discharge.
5. At the one-hour rate, 100 ohm cm2 at the particles loses less than 5 % of the energy.
6. The resistance at the lithium metal that loses 5 % of the energy is 3 to 5 times larger at
   0.5C than at 2C.

Expectations on the growth of the interface resistances, written from the results of the stage
``interfaces`` and before the stage ``growth`` was run
----------------------------------------------------------------------------------------------
The growth constant is in ohm cm2 per square root of an hour; the cell is the first electrolyte
at the one-hour rate unless another is named.
1. Without growth the cycles 1, 100 and 1000 have the same energy, to 1e-9 W.h.
2. At the lithium metal the fall of the mean voltage is twice as large after 400 cycles as
   after 100, to 2 %.
3. The resistance that loses 5 % of the energy, read between two points of the scan of the
   stage ``interfaces``, agrees to 5 % with the one found here by halving the interval, for
   every electrolyte, rate and interface where the scan found one.
4. A constant of 1 at the lithium metal keeps 95 % of the energy for 500 to 650 cycles.
5. The same constant at the particles loses less than 1 % of the energy in 1000 cycles.
6. A constant of 10 at the lithium metal keeps 80 % of the energy for 50 to 200 cycles.
7. A discharge run at the last cycle of each cycle life has at least the share of the energy,
   and the one run at the next cycle has less.

Expectations on the lithium that the layers consume, written after a trial of the model at the
one-hour rate (the layer on the particles with a constant of 10, up to 1000 cycles) and before
the stage ``lithium`` was run
----------------------------------------------------------------------------------------------
1. A layer that holds no lithium gives the cell of the stage ``growth``: the energy of the
   cycles 1, 100 and 1000 is the same to 1e-9 W.h.
2. A discharge that ends because the lithium is used up delivers the lithium that was there,
   to 1e-6 A.h.
3. The layer at the lithium metal never limits by its lithium: at the resistance that leaves
   80 % of the energy it has consumed less than 5 % of the spare lithium at every rate, and
   the cycle life with a constant of 10 at the one-hour rate is the one of the resistance
   alone.
4. Without a lithium foil the layer on the particles uses up the spare lithium before its
   resistance has cost 5 % of the energy at 0.5C and at 1C, and not at 2C.
5. At the one-hour rate, without a foil and with a constant of 30 on the particles, the cell
   keeps 80 % of its energy for 1000 to 3000 cycles, less than half of what the resistance
   alone allows.
6. A foil of 20 micrometres gives back the cycle life of the resistance alone, to one cycle.
7. A foil of 5 micrometres gives a cycle life between the two.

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
STAGES = ("reference", "scan", "conductivity", "channels", "interfaces", "growth", "lithium",
          "finish")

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

#: the resistances of an interface that the last stage runs, in ohm square centimetre. The
#: range is assumed: it is meant to reach from an interface that does not matter to one that
#: stops the cell
INTERFACE_GRID = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
#: the two interfaces: a name for the table, and the entry of the parameter set
INTERFACES = (("lithium metal", "Lithium metal interface resistance [Ohm.m2]"),
              ("particles", "Positive particle interface resistance [Ohm.m2]"))
#: the audit of that stage: a resistance this small, in ohm square metre, switches the
#: resistance on in the cell model and must change nothing
INTERFACE_TINY = 1e-12

#: the stage on the growth of the interface resistances. The growth constants of the
#: parabolic law, in ohm square centimetre per square root of an hour; the range is assumed
GROWTH_CONSTANTS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
#: the rates of that stage, and the shares of the energy of the new cell that define a cycle
#: life: 95 % is the limit used in the other stages, 80 % is the usual end of life of a cell
GROWTH_RATES = (0.5, 1.0, 2.0)
LIMIT_SHARE = 0.95
END_SHARE = 0.80
GROWTH_SHARES = (LIMIT_SHARE, END_SHARE)
#: the interval of resistance that is searched (ohm square centimetre) and how often it is
#: halved; 24 halvings of five decades leave a relative width of 7e-7
GROWTH_RANGE = (1.0, 1.0e5)
GROWTH_STEPS = 24
#: the cycles and the two constants of the discharges that the table shows, the cycles of
#: the audit without growth, and the longest cycle life that is checked by a discharge
GROWTH_CYCLES = (1, 10, 30, 100, 300, 1000)
GROWTH_SHOWN = (1.0, 10.0)
GROWTH_AUDIT = (1, 100, 1000)
GROWTH_MOST = 10000
#: the third expectation on the growth did not hold at the first run of that stage: the
#: resistance read from the scan differed by up to this share from the one found by halving
#: the interval. The scan was then read on a logarithmic axis of the resistance; the reading
#: was corrected to a linear axis afterwards. The number is kept here because the corrected
#: reading can no longer show it
FIRST_READING_GAP = 0.161

#: the stage on the lithium that the layers consume: the thickness of the lithium foil that
#: the cell is built with (micrometres; zero is a cell built without lithium metal), the
#: growth constants of the layer on the particles, the two constants whose discharges the
#: table shows, and the cycles of those discharges
LITHIUM_FOILS = (0.0, 5.0, 20.0)
LITHIUM_CONSTANTS = (3.0, 10.0, 30.0, 100.0)
LITHIUM_SHOWN = (10.0, 30.0)
LITHIUM_CYCLES = (1, 10, 100, 300, 1000, 3000)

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
# Stage 5: a resistance at each of the two interfaces of the solid electrolyte
# --------------------------------------------------------------------------- #
def discharge_of(run) -> dict:
    """The capacity, the energy and the mean voltage of one run, and how it ended. A cell with
    no discharge has a capacity and an energy of zero and no mean voltage."""
    capacity, how = capacity_of(run)
    if how == "no discharge":
        return {"capacity": 0.0, "energy": 0.0, "voltage": float("nan"), "ended": how}
    if not np.isfinite(capacity):
        return {"capacity": float("nan"), "energy": float("nan"), "voltage": float("nan"),
                "ended": how}
    return {"capacity": capacity, "energy": float(run.energy),
            "voltage": float(run.mean_voltage), "ended": how}


def resistance_for_loss(grid: Sequence[float], values: Sequence[float], base: float,
                        limit: float = LIMIT) -> Tuple[float, str]:
    """The smallest resistance at which a quantity has lost more than the share `limit` of its
    value `base` without a resistance, and how it was found.

    `values` are the quantity at the resistances `grid`, which rise. The answer is read by
    linear interpolation of the lost share between the two neighbouring points, in the
    resistance itself: by Ohm's law the voltage that is lost, and with it the energy, is
    proportional to the resistance. Below the first point the interpolation starts from no
    resistance and no loss. (Until the stage ``growth`` was run the axis was the logarithm of
    the resistance. That reading was up to 16 % too low; see :data:`FIRST_READING_GAP`.) ``"crossed"`` says that the limit was passed between two points,
    ``"open"`` that the largest resistance of the grid still loses less (the answer is then
    that resistance, and the true one is larger), ``"failed"`` that a run before the limit
    gave no value.
    """
    r = np.asarray(grid, float)
    lost = 1.0 - np.asarray(values, float) / float(base)
    for k in range(len(r)):
        if not np.isfinite(lost[k]):
            return float(r[k]), "failed"
        if lost[k] > limit:
            if k == 0:
                return float(r[0] * limit / lost[0]), "crossed"
            t = (limit - lost[k - 1]) / (lost[k] - lost[k - 1])
            return float(r[k - 1] + t * (r[k] - r[k - 1])), "crossed"
    return float(r[-1]), "open"


def stage_interfaces(results: str) -> dict:
    from cmfqsar import cellmodel as CM
    t0 = time.time()
    p = CM.solid_state_parameters(1.0)
    ratio = CM.particle_area_ratio(p)
    current = design_of(p)["current_density_1c"]
    rows, audit = [], []
    for cell in electrolytes():
        for rate in RATES:
            base = discharge_of(one_run(cell["measured"], rate, parameters=p))
            if base["ended"] != "voltage limit":
                raise SystemExit(f"{cell['key']} at {rate:g}C: the cell without a resistance "
                                 f"gave no usable discharge ({base['ended']})")
            for which, name in INTERFACES:
                tiny = discharge_of(one_run(cell["measured"], rate, {name: INTERFACE_TINY},
                                            parameters=p))
                audit.append({"key": cell["key"], "rate": float(rate), "interface": which,
                              "capacity": tiny["capacity"] - base["capacity"],
                              "energy": tiny["energy"] - base["energy"]})
                runs = [discharge_of(one_run(cell["measured"], rate,
                                             {name: r * CM.OHM_CM2}, parameters=p))
                        for r in INTERFACE_GRID]
                # the fall of the voltage that Ohm's law gives for a uniform current
                per_ohm_cm2 = rate * current * CM.OHM_CM2 / (ratio if which == "particles" else 1.0)
                tol_e, how_e = resistance_for_loss(INTERFACE_GRID, [x["energy"] for x in runs],
                                                   base["energy"])
                tol_c, how_c = resistance_for_loss(INTERFACE_GRID, [x["capacity"] for x in runs],
                                                   base["capacity"])
                rows.append({"key": cell["key"], "rate": float(rate), "interface": which,
                             "base": base, "grid": list(INTERFACE_GRID), "runs": runs,
                             "ohmic_volt_per_ohm_cm2": float(per_ohm_cm2),
                             "energy_tolerance": [tol_e, how_e],
                             "capacity_tolerance": [tol_c, how_c]})
            log(f"  {cell['key']} at {rate:g}C: 5 % of the energy is lost at "
                + " and ".join(f"{r['energy_tolerance'][0]:.3g} ohm cm2 ({r['interface']})"
                               for r in rows[-2:]))
    out = {"rows": rows, "audit": audit, "tiny": INTERFACE_TINY, "limit": LIMIT,
           "area_ratio": float(ratio), "current_density_1c": float(current),
           "seconds": round(time.time() - t0, 1)}
    write(results, "interfaces.json", out)
    return out


def interface_expectations(inter: dict) -> List[dict]:
    """The six expectations on the interface resistances, each with whether it held."""
    rows = inter["rows"]

    def falls(row):
        """(resistance, the fall of the mean voltage, the fall by Ohm's law) of the runs that
        kept the capacity to 1 %."""
        out = []
        for r, x in zip(row["grid"], row["runs"]):
            if (x["ended"] == "voltage limit"
                    and abs(x["capacity"] - row["base"]["capacity"]) < 0.01 * row["base"]["capacity"]):
                out.append((r, row["base"]["voltage"] - x["voltage"],
                            r * row["ohmic_volt_per_ohm_cm2"]))
        return out

    def at(row, resistance):
        return row["runs"][row["grid"].index(resistance)]

    out = []
    worst = max(max(abs(a["capacity"]), abs(a["energy"])) for a in inter["audit"])
    out.append({"held": bool(worst < NULL_TOLERANCE),
                "text": f"A resistance of {inter['tiny']:g} ohm m2 at either interface changes "
                        "neither the capacity nor the energy: switching the resistance on "
                        "changes nothing by itself.",
                "found": f"largest change {worst:.1e} (A.h or W.h)"})
    metal = [r for r in rows if r["interface"] == "lithium metal"]
    gaps = [abs(d - o) for r in metal for g, d, o in falls(r) if g <= 100.0]
    out.append({"held": bool(gaps and max(gaps) < 0.002),
                "text": "At the lithium metal, up to 100 ohm cm2, the mean voltage falls by the "
                        "current density times the resistance, to 2 mV.",
                "found": f"largest difference {1000 * max(gaps):.2f} mV over {len(gaps)} runs"
                if gaps else "no run to compare"})
    part = [r for r in rows if r["interface"] == "particles"]
    rel = [abs(d - o) / o for r in part for g, d, o in falls(r) if g <= 1000.0]
    out.append({"held": bool(rel and max(rel) < 0.20),
                "text": "At the particles, up to 1000 ohm cm2, the mean voltage falls by the "
                        "current density times the resistance divided by the ratio of the "
                        "particle surface to the cell area, to 20 %.",
                "found": f"largest relative difference {100 * max(rel):.1f} % over {len(rel)} "
                         f"runs; the ratio is {inter['area_ratio']:.1f}" if rel
                else "no run to compare"})
    focus = [r for r in metal if np.isclose(r["rate"], FOCUS)]
    e100 = [1.0 - at(r, 100.0)["energy"] / r["base"]["energy"] for r in focus]
    c100 = [1.0 - at(r, 100.0)["capacity"] / r["base"]["capacity"] for r in focus]
    dead = [at(r, 1000.0)["ended"] == "no discharge" for r in focus]
    out.append({"held": bool(all(e > LIMIT for e in e100) and all(c < LIMIT for c in c100)
                             and all(dead)),
                "text": f"At {FOCUS:g}C a resistance of 100 ohm cm2 at the lithium metal loses "
                        f"more than {100 * LIMIT:g} % of the energy and less than "
                        f"{100 * LIMIT:g} % of the capacity, and 1000 ohm cm2 gives no discharge.",
                "found": f"energy lost {100 * min(e100):.1f} to {100 * max(e100):.1f} %, "
                         f"capacity lost {100 * min(c100):.2f} to {100 * max(c100):.2f} %, no "
                         f"discharge at 1000 ohm cm2 in {sum(dead)} of {len(dead)} cells"})
    p100 = [1.0 - at(r, 100.0)["energy"] / r["base"]["energy"]
            for r in part if np.isclose(r["rate"], FOCUS)]
    out.append({"held": bool(all(e < LIMIT for e in p100)),
                "text": f"At {FOCUS:g}C a resistance of 100 ohm cm2 at the particles loses less "
                        f"than {100 * LIMIT:g} % of the energy.",
                "found": f"energy lost {100 * min(p100):.2f} to {100 * max(p100):.2f} %"})
    ratios = []
    for key in {r["key"] for r in metal}:
        tol = {r["rate"]: r["energy_tolerance"][0] for r in metal if r["key"] == key}
        ratios.append(tol[0.5] / tol[2.0])
    out.append({"held": bool(all(3.0 <= v <= 5.0 for v in ratios)),
                "text": "The resistance at the lithium metal that loses 5 % of the energy is 3 "
                        "to 5 times larger at 0.5C than at 2C: it falls as the current rises.",
                "found": f"{min(ratios):.2f} to {max(ratios):.2f} times"})
    return out


# --------------------------------------------------------------------------- #
# Stage 6: the interface resistances grow on cycling
# --------------------------------------------------------------------------- #
def resistance_at_share(energy_at, base: float, share: float, low: float = GROWTH_RANGE[0],
                        high: float = GROWTH_RANGE[1], steps: int = GROWTH_STEPS
                        ) -> Tuple[float, str]:
    """The resistance at which the energy of the discharge falls to `share` of `base`.

    `energy_at(resistance)` is the energy with that resistance; it falls as the resistance
    rises. The answer is found by halving the interval between `low` and `high` on a
    logarithmic axis, `steps` times, and it is the upper end of the last interval, so the
    energy at it is below the share. ``"open"`` says that the energy at `high` is still at
    or above the share (the answer is then `high`), ``"at once"`` that the energy at `low` is
    already below it, ``"failed"`` that a run gave no value.
    """
    def below(r):
        e = energy_at(r)
        if not np.isfinite(e):
            raise ArithmeticError
        return e < share * base

    try:
        if below(low):
            return float(low), "at once"
        if not below(high):
            return float(high), "open"
        a, b = np.log(low), np.log(high)
        for _ in range(int(steps)):
            mid = 0.5 * (a + b)
            if below(float(np.exp(mid))):
                b = mid
            else:
                a = mid
        return float(np.exp(b)), "found"
    except ArithmeticError:
        return float("nan"), "failed"


def life_in_cycles(threshold: Sequence, constant: float, rate: float) -> Optional[float]:
    """The number of cycles before the energy falls below a share, for a resistance that
    starts at zero and grows by the parabolic law with `constant` (ohm cm2 per square root of
    an hour). `threshold` is an answer of :func:`resistance_at_share`. None when the
    threshold was not found; infinite when it is beyond the range that was searched."""
    from cmfqsar import cellmodel as CM
    value, how = threshold
    if how == "open":
        return float("inf")
    if how != "found":
        return None
    return CM.cycles_to_resistance(value, 0.0, constant, rate)


def stage_growth(results: str) -> dict:
    from cmfqsar import cellmodel as CM
    t0 = time.time()
    p = CM.solid_state_parameters(1.0)
    rows = []
    for cell in electrolytes():
        for rate in GROWTH_RATES:
            base = discharge_of(one_run(cell["measured"], rate, parameters=p))
            if base["ended"] != "voltage limit":
                raise SystemExit(f"{cell['key']} at {rate:g}C: the cell without a resistance "
                                 f"gave no usable discharge ({base['ended']})")
            for which, name in INTERFACES:
                def energy_at(r, _name=name, _c=cell["measured"], _rate=rate):
                    return discharge_of(one_run(_c, _rate, {_name: r * CM.OHM_CM2},
                                                parameters=p))["energy"]
                thresholds = {f"{share:g}": list(resistance_at_share(energy_at, base["energy"],
                                                                     share))
                              for share in GROWTH_SHARES}
                rows.append({"key": cell["key"], "rate": float(rate), "interface": which,
                             "base": base, "thresholds": thresholds,
                             "hours_per_cycle": CM.cycle_hours(rate)})
            log(f"  {cell['key']} at {rate:g}C: " + "; ".join(
                f"{r['interface']} " + ", ".join(f"{100 * float(s):g} % at {t[0]:.4g} ({t[1]})"
                                                 for s, t in r["thresholds"].items())
                for r in rows[-2:]))
    # explicit cycling of the first electrolyte at the rate the text names first
    first = electrolytes()[0]
    q = CM.solid_state_parameters(first["measured"])
    grow = {"lithium metal": "metal_growth", "particles": "particle_growth"}

    def cycling(which, constant, cycles):
        c = CM.cycle_solid_cell(q, cycles, rate=FOCUS, temperature=TEMPERATURE,
                                **{grow[which]: constant * CM.OHM_CM2})
        resistance = c.metal_resistance if which == "lithium metal" else c.particle_resistance
        return {"cycles": [int(n) for n in c.cycles], "hours": c.hours.tolist(),
                "resistance": (resistance / CM.OHM_CM2).tolist(),
                "capacity": c.capacity.tolist(), "energy": c.energy.tolist(),
                "voltage": c.voltage.tolist(), "ended": list(c.ended)}

    still = cycling("lithium metal", 0.0, GROWTH_AUDIT)
    series, checks = [], []
    for which, _ in INTERFACES:
        for constant in GROWTH_SHOWN:
            series.append({"interface": which, "constant": float(constant),
                           **cycling(which, constant, GROWTH_CYCLES)})
        row = next(r for r in rows if r["key"] == first["key"] and r["interface"] == which
                   and np.isclose(r["rate"], FOCUS))
        for share in GROWTH_SHARES:
            for constant in GROWTH_CONSTANTS:
                life = life_in_cycles(row["thresholds"][f"{share:g}"], constant, FOCUS)
                if life is None or not np.isfinite(life) or not 1 <= life <= GROWTH_MOST:
                    continue
                two = cycling(which, constant, [int(life), int(life) + 1])
                checks.append({"interface": which, "share": float(share),
                               "constant": float(constant), "life": int(life),
                               "energy": two["energy"], "base": row["base"]["energy"]})
    root = cycling("lithium metal", GROWTH_SHOWN[0], [1, 101, 401])
    out = {"rows": rows, "first": first["key"], "still": still, "series": series,
           "checks": checks, "root": root, "constants": list(GROWTH_CONSTANTS),
           "shares": list(GROWTH_SHARES), "most": GROWTH_MOST,
           "seconds": round(time.time() - t0, 1)}
    write(results, "growth.json", out)
    return out


def growth_expectations(growth: dict, inter: dict) -> List[dict]:
    """The seven expectations on the growth of the interface resistances."""
    rows, first = growth["rows"], growth["first"]

    def row(which, rate=FOCUS, key=None):
        return next(r for r in rows if r["key"] == (key or first) and r["interface"] == which
                    and np.isclose(r["rate"], rate))

    out = []
    e = np.asarray(growth["still"]["energy"], float)
    spread = float(np.max(e) - np.min(e))
    out.append({"held": bool(spread < 1e-9),
                "text": "Without growth the cycles "
                        + ", ".join(str(n) for n in growth["still"]["cycles"])
                        + " have the same energy, to 1e-9 W.h.",
                "found": f"largest difference {spread:.1e} W.h"})
    v = growth["root"]["voltage"]
    ratio = (v[0] - v[2]) / (v[0] - v[1])
    out.append({"held": bool(abs(ratio - 2.0) < 0.04),
                "text": "At the lithium metal the fall of the mean voltage is twice as large "
                        "after 400 cycles as after 100, to 2 %: it follows the square root of "
                        "the time.",
                "found": f"{ratio:.4f} times"})
    gaps = []
    for r in rows:
        mine = [x for x in inter["rows"] if x["key"] == r["key"] and x["interface"] == r["interface"]
                and np.isclose(x["rate"], r["rate"])]
        found = r["thresholds"][f"{LIMIT_SHARE:g}"]
        if mine and mine[0]["energy_tolerance"][1] == "crossed" and found[1] == "found":
            gaps.append(abs(mine[0]["energy_tolerance"][0] / found[0] - 1.0))
    out.append({"held": False,
                "text": "The resistance that loses 5 % of the energy, read between two points "
                        "of the scan in the section above, agrees to 5 % with the one found "
                        "here by halving the interval.",
                "found": f"largest difference {100 * FIRST_READING_GAP:.1f} % at the first "
                         "run. The scan was read on a logarithmic axis of the resistance, but "
                         "the loss is proportional to the resistance. With the reading "
                         "corrected to a linear axis the largest difference is "
                         + (f"{100 * max(gaps):.1f} % over {len(gaps)} cells" if gaps
                            else "not known: nothing to compare"),
                "after_correction": float(max(gaps)) if gaps else float("nan")})
    life = life_in_cycles(row("lithium metal")["thresholds"][f"{LIMIT_SHARE:g}"], 1.0, FOCUS)
    out.append({"held": bool(life is not None and 500 <= life <= 650),
                "text": f"At {FOCUS:g}C a growth constant of 1 ohm cm2 per square root of an "
                        "hour at the lithium metal keeps 95 % of the energy for 500 to 650 "
                        "cycles.",
                "found": f"{_life(life)} cycles. The range came from the resistance of 34 "
                         "ohm cm2 that the first reading of the scan gave"})
    s = next(x for x in growth["series"] if x["interface"] == "particles"
             and np.isclose(x["constant"], 1.0))
    lost = 1.0 - s["energy"][s["cycles"].index(1000)] / s["energy"][0]
    out.append({"held": bool(lost < 0.01),
                "text": f"At {FOCUS:g}C the same constant at the particles loses less than 1 % "
                        "of the energy in 1000 cycles.",
                "found": f"{100 * lost:.2f} % lost"})
    life = life_in_cycles(row("lithium metal")["thresholds"][f"{END_SHARE:g}"], 10.0, FOCUS)
    out.append({"held": bool(life is not None and 50 <= life <= 200),
                "text": f"At {FOCUS:g}C a growth constant of 10 ohm cm2 per square root of an "
                        "hour at the lithium metal keeps 80 % of the energy for 50 to 200 "
                        "cycles.",
                "found": f"{_life(life)} cycles"})
    good = [c["energy"][0] >= c["share"] * c["base"] > c["energy"][1] for c in growth["checks"]]
    out.append({"held": bool(good and all(good)),
                "text": "A discharge run at the last cycle of each cycle life has at least the "
                        "share of the energy, and the one run at the next cycle has less.",
                "found": f"{sum(good)} of {len(good)} cycle lives"})
    return out


def _life(n, searched: bool = False) -> str:
    """A number of cycles for the table. An infinite number is a cycle life beyond the range
    of resistance that was searched; with `searched` it is one beyond the last cycle that
    was run."""
    if n is None:
        return "failed"
    if not np.isfinite(n):
        return f"above {GROWTH_MOST}" if searched else "no limit found"
    return f"above {GROWTH_MOST}" if n > GROWTH_MOST else f"{int(n)}"


# --------------------------------------------------------------------------- #
# Stage 7: the lithium that the growing layers consume
# --------------------------------------------------------------------------- #
def last_cycle_with(share_kept, most: int = GROWTH_MOST) -> float:
    """The last cycle for which `share_kept(cycle)` is true, when it is true for the first
    cycles and false for all later ones. Found by halving the interval of cycle numbers.
    Zero when it is false for cycle 1, and infinite when it is still true at cycle `most`."""
    if not share_kept(1):
        return 0.0
    if share_kept(int(most)):
        return float("inf")
    good, bad = 1, int(most)
    while bad - good > 1:
        mid = (good + bad) // 2
        if share_kept(mid):
            good = mid
        else:
            bad = mid
    return float(good)


def stage_lithium(results: str) -> dict:
    from cmfqsar import cellmodel as CM
    growth = read(results, "growth.json")
    if growth is None:
        raise SystemExit("the stage growth has to be run first")
    t0 = time.time()
    first = next(c for c in electrolytes() if c["key"] == growth["first"])
    p = CM.solid_state_parameters(first["measured"])
    grow = {"lithium metal": "metal_growth", "particles": "particle_growth"}
    per_ohm_cm2 = {"lithium metal": CM.lithium_in_layers(p, CM.OHM_CM2, 0.0),
                   "particles": CM.lithium_in_layers(p, 0.0, CM.OHM_CM2)}
    charged = CM.lithium_after_charge(p, 0.0)
    per_micrometre = CM.lithium_after_charge(p, 1e-6) - charged

    def cycling(which, constant, cycles, rate=FOCUS, **more):
        c = CM.cycle_solid_cell(p, cycles, rate=rate, temperature=TEMPERATURE,
                                **{grow[which]: constant * CM.OHM_CM2}, **more)
        resistance = c.metal_resistance if which == "lithium metal" else c.particle_resistance
        return {"cycles": [int(n) for n in c.cycles], "hours": c.hours.tolist(),
                "resistance": (resistance / CM.OHM_CM2).tolist(),
                "consumed": c.consumed.tolist(), "lithium": c.lithium.tolist(),
                "capacity": c.capacity.tolist(), "energy": c.energy.tolist(),
                "voltage": c.voltage.tolist(), "ended": list(c.ended)}

    # what the lithium balance is made of, per rate
    balance = []
    for rate in GROWTH_RATES:
        rows = {r["interface"]: r for r in growth["rows"]
                if r["key"] == first["key"] and np.isclose(r["rate"], rate)}
        base = rows["particles"]["base"]
        reserve = charged - base["capacity"]
        entry = {"rate": float(rate), "capacity": base["capacity"], "energy": base["energy"],
                 "reserve": float(reserve), "interfaces": {}}
        for which in grow:
            entry["interfaces"][which] = {
                "used_up_at": float(reserve / per_ohm_cm2[which]),
                "thresholds": rows[which]["thresholds"],
                "consumed_at_end": float(per_ohm_cm2[which]
                                         * rows[which]["thresholds"][f"{END_SHARE:g}"][0])}
        balance.append(entry)
        log(f"  {rate:g}C: {reserve:.3f} A.h more lithium than a discharge needs; used up at "
            + " and ".join(f"{entry['interfaces'][w]['used_up_at']:.4g} ohm cm2 ({w})"
                           for w in grow))
    # the audit: a layer without lithium is the cell of the stage growth
    plain = cycling("particles", LITHIUM_SHOWN[0], GROWTH_AUDIT)
    empty = cycling("particles", LITHIUM_SHOWN[0], GROWTH_AUDIT, metal_thickness=0.0,
                    layer_lithium=0.0)
    series = [{"interface": "particles", "constant": float(k), "foil": 0.0,
               **cycling("particles", k, LITHIUM_CYCLES, metal_thickness=0.0)}
              for k in LITHIUM_SHOWN]
    # the cycle life with the lithium followed
    lives, limited = [], []

    def life(which, constant, rate, foil):
        new = next(b for b in balance if np.isclose(b["rate"], rate))["energy"]

        def kept(n):
            c = cycling(which, constant, [int(n)], rate=rate, metal_thickness=foil * 1e-6)
            if c["ended"][0] == "lithium used up":
                limited.append(abs(c["capacity"][0] - c["lithium"][0]))
            if not np.isfinite(c["energy"][0]):
                raise SystemExit(f"cycle {n} failed: {c['ended'][0]}")
            return c["energy"][0] >= END_SHARE * new

        found = last_cycle_with(kept)
        row = next(r for r in growth["rows"] if r["key"] == first["key"]
                   and r["interface"] == which and np.isclose(r["rate"], rate))
        alone = life_in_cycles(row["thresholds"][f"{END_SHARE:g}"], constant, rate)
        lives.append({"interface": which, "constant": float(constant), "rate": float(rate),
                      "foil": float(foil), "life": found, "resistance_alone": alone})
        return found

    for rate in GROWTH_RATES:
        for foil in LITHIUM_FOILS:
            found = [life("particles", k, rate, foil) for k in LITHIUM_CONSTANTS]
            log(f"  particles, {rate:g}C, foil of {foil:g} micrometres: "
                + ", ".join(_life(n, True) for n in found) + " cycles")
    life("lithium metal", 10.0, FOCUS, 0.0)
    out = {"first": first["key"], "charged": float(charged),
           "per_micrometre": float(per_micrometre), "per_ohm_cm2": per_ohm_cm2,
           "layer": {"resistivity": float(p["SEI resistivity [Ohm.m]"]),
                     "lithium": float(p["Ratio of lithium moles to SEI moles"])
                     / float(p["SEI partial molar volume [m3.mol-1]"])},
           "area_ratio": CM.particle_area_ratio(p), "balance": balance,
           "audit": {"plain": plain["energy"], "empty": empty["energy"],
                     "cycles": list(GROWTH_AUDIT)},
           "series": series, "lives": lives, "foils": list(LITHIUM_FOILS),
           "constants": list(LITHIUM_CONSTANTS),
           "limited": {"runs": len(limited), "largest": float(max(limited)) if limited else 0.0},
           "share": END_SHARE, "most": GROWTH_MOST, "seconds": round(time.time() - t0, 1)}
    write(results, "lithium.json", out)
    return out


def lithium_expectations(lit: dict) -> List[dict]:
    """The seven expectations on the lithium that the layers consume."""
    def life(which, constant, rate, foil):
        return next(x for x in lit["lives"] if x["interface"] == which
                    and np.isclose(x["constant"], constant) and np.isclose(x["rate"], rate)
                    and np.isclose(x["foil"], foil))

    out = []
    gap = float(np.max(np.abs(np.asarray(lit["audit"]["plain"]) - np.asarray(lit["audit"]["empty"]))))
    out.append({"held": bool(gap < 1e-9),
                "text": "A layer that holds no lithium gives the cell of the section above: "
                        "the energy of the cycles "
                        + ", ".join(str(n) for n in lit["audit"]["cycles"])
                        + " is the same to 1e-9 W.h.",
                "found": f"largest difference {gap:.1e} W.h"})
    out.append({"held": bool(lit["limited"]["runs"] > 0 and lit["limited"]["largest"] < 1e-6),
                "text": "A discharge that ends because the lithium is used up delivers the "
                        "lithium that was there, to 1e-6 A.h.",
                "found": f"largest difference {lit['limited']['largest']:.1e} A.h over "
                         f"{lit['limited']['runs']} discharges"})
    shares = [b["interfaces"]["lithium metal"]["consumed_at_end"] / b["reserve"]
              for b in lit["balance"]]
    metal = life("lithium metal", 10.0, FOCUS, 0.0)
    out.append({"held": bool(max(shares) < 0.05 and metal["life"] == metal["resistance_alone"]),
                "text": "The layer at the lithium metal never limits by its lithium: at the "
                        "resistance that leaves 80 % of the energy it has consumed less than "
                        "5 % of the lithium that the cell has to spare, and the cycle life "
                        "with a constant of 10 is the one of the resistance alone.",
                "found": f"{100 * min(shares):.1f} to {100 * max(shares):.1f} % of the spare "
                         f"lithium; {_life(metal['life'])} cycles against "
                         f"{_life(metal['resistance_alone'])}"})
    order = {}
    for b in lit["balance"]:
        q = b["interfaces"]["particles"]
        order[b["rate"]] = q["used_up_at"] < q["thresholds"][f"{LIMIT_SHARE:g}"][0]
    out.append({"held": bool(order[0.5] and order[1.0] and not order[2.0]),
                "text": "Without a lithium foil the layer on the particles uses up the spare "
                        "lithium before its resistance has cost 5 % of the energy at 0.5C and "
                        "at 1C, and not at 2C.",
                "found": "; ".join(
                    f"{b['rate']:g}C: lithium at {b['interfaces']['particles']['used_up_at']:.0f}"
                    f" ohm cm2, 5 % at "
                    f"{b['interfaces']['particles']['thresholds'][f'{LIMIT_SHARE:g}'][0]:.0f}"
                    for b in lit["balance"])})
    bare = life("particles", 30.0, FOCUS, 0.0)
    out.append({"held": bool(1000 <= bare["life"] <= 3000
                             and bare["life"] < 0.5 * bare["resistance_alone"]),
                "text": f"At {FOCUS:g}C, without a foil and with a constant of 30 on the "
                        "particles, the cell keeps 80 % of its energy for 1000 to 3000 "
                        "cycles, less than half of what the resistance alone allows.",
                "found": f"{_life(bare['life'])} cycles against "
                         f"{_life(bare['resistance_alone'])}"})
    thick = life("particles", 30.0, FOCUS, 20.0)
    out.append({"held": bool(abs(thick["life"] - thick["resistance_alone"]) <= 1),
                "text": "A foil of 20 micrometres gives back the cycle life of the resistance "
                        "alone, to one cycle.",
                "found": f"{_life(thick['life'])} cycles against "
                         f"{_life(thick['resistance_alone'])}"})
    thin = life("particles", 30.0, FOCUS, 5.0)
    out.append({"held": bool(bare["life"] < thin["life"] < thick["life"]),
                "text": "A foil of 5 micrometres gives a cycle life between the two.",
                "found": f"{_life(thin['life'])} cycles"})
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
             for name in ("reference", "scan", "conductivity", "channels", "interfaces",
                          "growth", "lithium")}
    missing = [k for k, v in parts.items() if v is None]
    if missing:
        raise SystemExit(f"the stages {', '.join(missing)} have not been run")
    out = dict(parts)
    out["expectations"] = expectations(parts["reference"], parts["scan"], parts["conductivity"])
    out["interface_expectations"] = interface_expectations(parts["interfaces"])
    out["growth_expectations"] = growth_expectations(parts["growth"], parts["interfaces"])
    out["lithium_expectations"] = lithium_expectations(parts["lithium"])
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
      f"one-hour rate (1C) is {d['current_density_1c'] / 10:.2f} mA/cm2. Until the last "
      "section the cell has no resistance at the interfaces of the solid electrolyte beyond "
      "the exchange-current densities. It has no loss of contact and no lithium filaments "
      "anywhere. No published discharge belongs to it.")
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
    w("## A resistance at each interface of the solid electrolyte")
    w("")
    inter = res["interfaces"]
    w("The cells above have no resistance at the interfaces of the solid electrolyte. This "
      "stage adds one, at one interface at a time. Both are area-specific resistances in ohm "
      "cm2: the voltage lost at the interface per unit of current density through it. At the "
      "**lithium metal** the interface is flat, so its area is the area of the cell and the "
      "resistance acts in series with the whole cell. At the **particles** of the positive "
      "electrode the resistance is a layer on the particle surface, which is "
      f"{inter['area_ratio']:.1f} times the area of the cell. Both resistances are constant: "
      "they do not grow with time. The values are scanned from "
      f"{inter['rows'][0]['grid'][0]:g} to {inter['rows'][0]['grid'][-1]:g} ohm cm2. They are "
      "not measured values of these three electrolytes and not predictions.")
    w("")
    w("A resistance in series lowers the voltage of the cell and hardly changes the charge it "
      "delivers until the voltage limit is reached early. The capacity is therefore the wrong "
      "quantity to judge it by, and this stage also reports the energy of the discharge.")
    w("")
    w("These six expectations were written after a first trial of the model at 1C and before "
      "the stage was run.")
    w("")
    w("| No. | Expectation | Held | Found |")
    w("|---:|---|---|---|")
    for i, e in enumerate(res["interface_expectations"], 1):
        w(f"| {i} | {e['text']} | {'yes' if e['held'] else 'no'} | {e['found']} |")
    w("")
    first = cells[0]["key"]
    for which in ("lithium metal", "particles"):
        row = next(r for r in inter["rows"] if r["key"] == first and r["interface"] == which
                   and np.isclose(r["rate"], FOCUS))
        b = row["base"]
        w(f"**A resistance at the {which}, {names[first]}, {FOCUS:g}C.** Without a resistance: "
          f"{_n(b['capacity'])} A.h, {_n(b['energy'], 2)} W.h, mean voltage {_n(b['voltage'])} V.")
        w("")
        w("| Resistance, ohm cm2 | Capacity, A.h | Energy, W.h | Energy lost, % | Mean voltage, V "
          "| Fall of the mean voltage, V | Fall by Ohm's law, V |")
        w("|---:|---:|---:|---:|---:|---:|---:|")
        for r, x in zip(row["grid"], row["runs"]):
            if x["ended"] == "no discharge":
                w(f"| {r:g} | no discharge | 0 | 100.0 | none | none | "
                  f"{_n(r * row['ohmic_volt_per_ohm_cm2'])} |")
                continue
            w(f"| {r:g} | {_cap(x['capacity'], x['ended'])} | {_n(x['energy'], 2)} | "
              f"{_n(100 * (1 - x['energy'] / b['energy']), 1)} | {_n(x['voltage'])} | "
              f"{_n(b['voltage'] - x['voltage'])} | {_n(r * row['ohmic_volt_per_ohm_cm2'])} |")
        w("")
    w(f"**The resistance at which {100 * inter['limit']:g} % is lost**, in ohm cm2, for the "
      "energy and for the capacity. \"Above\" means that the largest resistance of the scan "
      "still loses less.")
    w("")
    w("| Electrolyte | Interface | Quantity | " + " | ".join(f"{r:g}C" for r in ref["rates"])
      + " |")
    w("|---|---|---|" + "---:|" * len(ref["rates"]))

    def tolerance(t):
        value, how = t
        return (f"above {value:g}" if how == "open" else "failed" if how == "failed"
                else f"{float(f'{value:.3g}'):g}")

    for e in cells:
        for which in ("lithium metal", "particles"):
            mine = [r for r in inter["rows"] if r["key"] == e["key"] and r["interface"] == which]
            for quantity, field in (("energy", "energy_tolerance"),
                                    ("capacity", "capacity_tolerance")):
                w(f"| {names[e['key']]} | {which} | {quantity} | "
                  + " | ".join(tolerance(r[field]) for r in mine) + " |")
    w("")
    w("## The interface resistances grow on cycling")
    w("")
    growth = res["growth"]
    w("In the section above the resistances are constant. Here one of them grows with the "
      "time, by the parabolic law: resistance = growth constant x square root of the time. "
      "This is the law of a layer that grows by a reaction whose reactants must diffuse "
      "through the layer that is already there. The resistance of the new cell is zero. The "
      "growth constant is in ohm cm2 per square root of an hour. It is an input with assumed "
      "values, not a measured value of these materials and not a prediction.")
    w("")
    w("What is cycled. One cycle is a charge and a discharge at the same rate, so it lasts "
      "2 hours divided by the rate. The resistance during a cycle is its value at the start "
      "of the cycle. Nothing but the resistance changes from cycle to cycle: the cell model "
      "loses no lithium and no active material, the charge is not simulated, and every "
      "discharge starts from the fully charged cell. A cycle therefore depends only on its "
      "own resistance. The cycle life follows from the resistance at which the energy falls "
      "to a share of the energy of the new cell, and that resistance is found by halving an "
      "interval with one discharge per step.")
    w("")
    w("These seven expectations were written from the results of the section above, before "
      "this stage was run.")
    w("")
    w("| No. | Expectation | Held | Found |")
    w("|---:|---|---|---|")
    for i, e in enumerate(res["growth_expectations"], 1):
        w(f"| {i} | {e['text']} | {'yes' if e['held'] else 'no'} | {e['found']} |")
    w("")
    w(f"**Discharges of the cycled cell, {names[growth['first']]}, {FOCUS:g}C.** The energy "
      "kept is the share of the energy of the first cycle.")
    w("")
    w("| Interface | Growth constant, ohm cm2 per square root of an hour | Cycle | Time, h "
      "| Resistance, ohm cm2 | Capacity, A.h | Energy, W.h | Energy kept, % | Mean voltage, V |")
    w("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in growth["series"]:
        for k, n in enumerate(s["cycles"]):
            dead = s["ended"][k] == "no discharge"
            w(f"| {s['interface']} | {s['constant']:g} | {n} | {s['hours'][k]:g} | "
              f"{_n(s['resistance'][k], 1)} | "
              f"{'no discharge' if dead else _cap(s['capacity'][k], s['ended'][k])} | "
              f"{_n(s['energy'][k], 2)} | {_n(100 * s['energy'][k] / s['energy'][0], 1)} | "
              f"{'none' if dead else _n(s['voltage'][k])} |")
    w("")
    w("**The resistance at which the energy falls to a share of the energy of the new cell**, "
      "in ohm cm2.")
    w("")
    rates = sorted({r["rate"] for r in growth["rows"]})
    w("| Electrolyte | Interface | Energy kept, % | " + " | ".join(f"{r:g}C" for r in rates) + " |")
    w("|---|---|---:|" + "---:|" * len(rates))

    def threshold(t):
        value, how = t
        return (f"above {value:g}" if how == "open" else f"below {value:g}" if how == "at once"
                else "failed" if how == "failed" else f"{float(f'{value:.3g}'):g}")

    for e in cells:
        for which in ("lithium metal", "particles"):
            mine = sorted((r for r in growth["rows"] if r["key"] == e["key"]
                           and r["interface"] == which), key=lambda r: r["rate"])
            for share in growth["shares"]:
                w(f"| {names[e['key']]} | {which} | {100 * share:g} | "
                  + " | ".join(threshold(r["thresholds"][f"{share:g}"]) for r in mine) + " |")
    w("")
    w(f"**The cycle life, {names[growth['first']]}:** the number of cycles before the energy "
      "falls below the share. One cycle lasts "
      + ", ".join(f"{2.0 / r:g} h at {r:g}C" for r in rates) + ".")
    w("")
    w("| Interface | Energy kept, % | Rate | "
      + " | ".join(f"constant {c:g}" for c in growth["constants"]) + " |")
    w("|---|---:|---:|" + "---:|" * len(growth["constants"]))
    for which in ("lithium metal", "particles"):
        for share in growth["shares"]:
            for rate in rates:
                r = next(x for x in growth["rows"] if x["key"] == growth["first"]
                         and x["interface"] == which and np.isclose(x["rate"], rate))
                w(f"| {which} | {100 * share:g} | {rate:g}C | "
                  + " | ".join(_life(life_in_cycles(r["thresholds"][f"{share:g}"], c, rate))
                               for c in growth["constants"]) + " |")
    w("")
    w("## The lithium that the growing layers consume")
    w("")
    lit = res["lithium"]
    w("A layer that grows at an interface is made of reaction products that hold lithium. "
      "That lithium no longer takes part in the discharge. This section follows it. A layer "
      "with the resistance R (per area) and the resistivity rho has the thickness R / rho, so "
      "the lithium in it is proportional to its resistance and to its area.")
    w("")
    w(f"- The material of both layers: resistivity {lit['layer']['resistivity']:g} ohm m and "
      f"{lit['layer']['lithium']:.0f} mol of lithium per cubic metre. These are the values of "
      "the layer on graphite in the published set of the cell with a liquid electrolyte. For "
      "a solid electrolyte they are assumed, not measured. A layer with a resistance of 100 "
      f"ohm cm2 is then {1e9 * 1e-2 / lit['layer']['resistivity']:.0f} nanometres thick.")
    w(f"- Per 100 ohm cm2 the layer at the lithium metal holds "
      f"{100 * lit['per_ohm_cm2']['lithium metal']:.4f} A.h, and the layer on the particles "
      f"{100 * lit['per_ohm_cm2']['particles']:.4f} A.h, because the surface of the particles "
      f"is {lit['area_ratio']:.1f} times the area of the cell.")
    w(f"- The lithium of the cell. The cell is built with a positive electrode in which every "
      "lithium site is filled. After the first charge to the upper voltage limit the lithium "
      f"metal holds {_n(lit['charged'])} A.h. A lithium foil that the cell is built with adds "
      f"{_n(lit['per_micrometre'])} A.h per micrometre of its thickness.")
    w("- A discharge moves lithium from the metal into the positive electrode. It ends at the "
      "lower voltage limit, or earlier when the lithium metal is used up. The lithium that "
      "the layers have consumed since the new cell is taken from the lithium metal.")
    w("")
    w("These seven expectations were written after a trial of the model at 1C and before the "
      "stage was run.")
    w("")
    w("| No. | Expectation | Held | Found |")
    w("|---:|---|---|---|")
    for i, e in enumerate(res["lithium_expectations"], 1):
        w(f"| {i} | {e['text']} | {'yes' if e['held'] else 'no'} | {e['found']} |")
    w("")
    w(f"**What limits first, {names[lit['first']]}, a cell built without a lithium foil.** "
      "The spare lithium is what the lithium metal of the charged cell holds beyond the "
      "capacity of the discharge. All resistances are in ohm cm2.")
    w("")
    w("| Rate | Capacity, A.h | Spare lithium, A.h | Interface | Resistance at which the "
      "spare lithium is used up | Resistance that loses 5 % of the energy | Resistance that "
      "loses 20 % of the energy |")
    w("|---:|---:|---:|---|---:|---:|---:|")
    for b in lit["balance"]:
        for which, q in b["interfaces"].items():
            # three significant digits; written without a quote inside a quote, which
            # Python 3.10 and 3.11 do not accept in an f-string
            used = float(format(q["used_up_at"], ".3g"))
            shares = [float(format(q["thresholds"][format(s, "g")][0], ".3g"))
                      for s in (LIMIT_SHARE, END_SHARE)]
            w(f"| {b['rate']:g}C | {_n(b['capacity'])} | {_n(b['reserve'])} | {which} | "
              f"{used:g} | " + " | ".join(f"{v:g}" for v in shares) + " |")
    w("")
    w(f"**Discharges of the cycled cell, {names[lit['first']]}, {FOCUS:g}C, no lithium foil, "
      "the layer on the particles grows.**")
    w("")
    w("| Growth constant, ohm cm2 per square root of an hour | Cycle | Resistance, ohm cm2 "
      "| Lithium consumed, A.h | Lithium in the metal, A.h | Capacity, A.h | Energy kept, % "
      "| The discharge ends at |")
    w("|---:|---:|---:|---:|---:|---:|---:|---|")
    for s in lit["series"]:
        for k, n in enumerate(s["cycles"]):
            w(f"| {s['constant']:g} | {n} | {_n(s['resistance'][k], 1)} | "
              f"{_n(s['consumed'][k])} | {_n(max(s['lithium'][k], 0.0))} | "
              f"{_n(s['capacity'][k])} | {_n(100 * s['energy'][k] / s['energy'][0], 1)} | "
              f"{'the voltage limit' if s['ended'][k] == 'voltage limit' else s['ended'][k]} |")
    w("")
    w(f"**The cycle life with the lithium followed, {names[lit['first']]}, the layer on the "
      f"particles grows:** the number of cycles before the energy falls below "
      f"{100 * lit['share']:g} % of the new cell. \"Resistance alone\" is the cycle life of "
      "the section above, where the layer consumes no lithium.")
    w("")
    w("| Rate | Lithium foil, micrometres | "
      + " | ".join(f"constant {c:g}" for c in lit["constants"]) + " |")
    w("|---:|---|" + "---:|" * len(lit["constants"]))
    rates = sorted({x["rate"] for x in lit["lives"] if x["interface"] == "particles"})
    for rate in rates:
        mine = [x for x in lit["lives"] if x["interface"] == "particles"
                and np.isclose(x["rate"], rate)]
        for foil in lit["foils"]:
            row = sorted((x for x in mine if np.isclose(x["foil"], foil)),
                         key=lambda x: x["constant"])
            w(f"| {rate:g}C | {foil:g} | "
              + " | ".join(_life(x["life"], True) for x in row) + " |")
        row = sorted((x for x in mine if np.isclose(x["foil"], lit["foils"][0])),
                     key=lambda x: x["constant"])
        w(f"| {rate:g}C | resistance alone | "
          + " | ".join(_life(x["resistance_alone"]) for x in row) + " |")
    w("")
    w("## What this benchmark does not show")
    w("")
    w("- It does not compare the cell with a measured solid-state cell. There is no published "
      "parameter set with discharges for one in PyBaMM, and this benchmark does not add one.")
    w("- The interface resistances and their growth constants are scanned. Which resistance "
      "a given pair of materials has, and how fast it grows, is not predicted here. The "
      "growth follows a stated law of the time only; it does not depend on the current or "
      "the voltage.")
    w("- The material of the layers is assumed. The lithium that a layer consumes is "
      "proportional to its lithium concentration divided by its resistivity, and so is every "
      "number of the last section. The layer on the particles takes no active material out "
      "of use, and the first charge of a real cell loses lithium that is not counted here.")
    w("- Loss of contact and the growth of lithium filaments are not in the model.")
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
            ("channels", lambda: stage_channels(results, draws)),
            ("interfaces", lambda: stage_interfaces(results)),
            ("growth", lambda: stage_growth(results)),
            ("lithium", lambda: stage_lithium(results)))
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
        for title, key in (("expectation", "expectations"),
                           ("expectation on the interfaces", "interface_expectations"),
                           ("expectation on the growth", "growth_expectations"),
                           ("expectation on the lithium", "lithium_expectations")):
            for i, e in enumerate(done[key], 1):
                log(f"{title} {i}: {'held' if e['held'] else 'did NOT hold'} ({e['found']})")
    log(f"the table: {report(args.results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

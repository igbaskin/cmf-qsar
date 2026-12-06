#!/usr/bin/env python
"""
How accurately the film on the negative electrode has to be known: the tolerance stage of plan
item BT13.

The question
------------
A cell model reads the solid electrolyte interphase (SEI), the film that the reduction products of
the electrolyte form on the negative electrode, as a few numbers.  Part (a) of BT13 predicts
which molecule is reduced first, which is a potential.  Part (b) predicts the barrier of a lithium
hop through the film, which is a rate.  Both are only worth more work if the capacity that the
cell loses over many cycles depends on them.  This stage measures that dependence and does not
predict anything.

What is run
-----------
The cell is the published ``Chen2020`` cell of item MS9 (graphite against a nickel manganese
cobalt oxide) with the film parameters of the published ``OKane2022`` set put in (the two that
differ are the ratio of lithium moles to film moles, 1 in place of 2, and the activation energy
of the film growth, 38 kJ/mol in place of 0).  It is run with PyBaMM's single-particle model with
electrolyte.  One cycle is
a discharge at the stated rate down to 2.5 V, a charge at the one-hour rate up to 4.2 V and a hold
at 4.2 V until 50 mA.  The cell is cycled ``CYCLES`` times under seven of the eight conditions
of the stress stage of item MS9: the discharge at 1, 1.5 and 2 times the one-hour rate at 298 K, and at 1 and
1.5 times that rate at 263 K and 253 K.  The eighth, 2.5 times the one-hour rate at 298 K, is not
run: the single-particle model ends its first discharge at 10 per cent of the capacity (MS9 used
the full model for it), and the full model takes 1 to 4 minutes for 300 cycles, which is 50 hours
for the whole stage.

PyBaMM has five models of the film, and each reads other parameters.  A parameter is therefore
changed only in a model that reads it (the table says which).  Each parameter is changed over a
fixed set of points around its published value, as a factor (a rate, a diffusivity, a
resistivity) or as a shift (a potential, an activation energy), and the cell is run once per
point.  The unchanged point is the published cell.

What is measured
----------------
The quantity is the capacity lost between the first and the last cycle, in ampere-hours.  The
capacity at the last cycle itself would be a poor measure, because the published cell loses
less than one per cent of it over the cycles that can be run here, and every parameter would
then be tolerated.  The **tolerated range** of a parameter is the connected range around the
published value inside which the lost capacity stays within a share of the lost capacity of the
published cell.  The shares are 10, 25 and 50 per cent.  The range is read from the response
curve by linear interpolation between neighbouring points (on the logarithm of a factor), with
the function ``tolerated_range`` of ``cmfqsar.cellmodel`` that the stages of items BT9 to BT12
use.  Its ends are marked as crossed (the loss left the limit between two points), refused
(the cell model gave no usable run at the next point) or open (the points ran out).

At 298 K and the one-hour rate the response curve is also checked: the cell is run at the two
ends of the range read at 25 per cent, and the lost capacity must lie within 5 points of 25 per
cent from the published one.

What the tolerated ranges are compared with
-------------------------------------------
* ``BARRIER_ERROR`` = 0.212 eV: the error of the forest on 1,652 density-functional hop barriers
  (item BT7, ``run_nebdft.py``), which is the model of part (b).  A factor ``r`` on a rate that
  depends on a barrier is a shift of the barrier by ``kT ln r``, with ``kT`` read at 298.15 K.
* ``POTENTIAL_ERROR`` = 0.390 V: the error of the best model of part (a) on the reduction
  potential of species whose formula was held out (``results/interphase/table.md``).
* ``LITERATURE_SPREAD`` = 10: the factor by which published values of one rate differ for one
  material, as in the stage of item BT12.

The gate, fixed before the cell was run
---------------------------------------
Each parameter gets one of three answers, read at the share ``VERDICT_SHARE`` = 25 per cent and at
the least tolerant of the conditions in which the published cell loses at least ``MIN_LOSS``:

* **a published value is enough**: the tolerated range holds the factor ``LITERATURE_SPREAD`` on
  both sides (a rate has no model that could be wrong by less);
* **the model is accurate enough**: the tolerated range is wider than the error of the model of
  that part, in the same unit (only for the parameters that have such a model);
* **the model is not accurate enough**: the tolerated range is narrower than that error.

The stage is **met** if all three hold:

1. the default film model (solvent-diffusion limited) gives a usable run, with a measurable loss,
   under all seven conditions that are run;
2. every parameter changes the lost capacity by at least 5 per cent of the published loss
   somewhere in its set of points, in at least one condition (a parameter that does not is not
   read by its film model, which would be a fault of this set-up);
3. for part (a) and for part (b) at least one parameter has a range that is crossed or refused
   (not open) on its nearer side at 298 K and the one-hour rate.

Two things were changed after a first run and before any result of the Chen2020 cell was seen.
The first run used the ``OKane2022`` cell itself, under all eight conditions.  It could not be
used: that cell discharges only 0.5 A.h at 2.5 times the one-hour rate and 0.14 to 0.8 A.h in the
cold, and the runs then fail within a few cycles, so five of the eight conditions had no
measurable loss.  The cell was therefore changed to the one MS9 uses, as the plan says ("the
published cell with the OKane2022 degradation parameters"), and the condition that the single-
particle model cannot discharge was dropped.  The thresholds of the gate were not changed.

The answers for part (a) and part (b) are the result.  The stage decides what follows in BT13: if
the parameters of part (b) get "a published value is enough", part (b) ends at its check; if the
rate of the film-forming reaction does, part (a) answers a question of chemistry and not of the
cell model.

Usage
-----
    python benchmarks/run_ageing.py                  # all jobs, then the table (about 1.5 hours)
    python benchmarks/run_ageing.py --workers 4      # how many cell runs at once
    python benchmarks/run_ageing.py --report         # the table from the stored jobs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

RESULTS = os.path.join(HERE, "results", "ageing")
JOBS = os.path.join(RESULTS, "jobs")

BASE = "Chen2020"
#: the set whose film parameters are put into the cell
FILM_SET = "OKane2022"
KIND = "SPMe"
CYCLES = 300
ROOM = 298.15
KB_EV = 8.617333262e-5
#: seven of the eight conditions of the stress stage of item MS9: (temperature in kelvin, rate)
CONDITIONS = tuple([(ROOM, r) for r in (1.0, 1.5, 2.0)]
                   + [(t, r) for t in (263.15, 253.15) for r in (1.0, 1.5)])
#: the condition of the stress stage that the single-particle model cannot discharge
NOT_RUN = (ROOM, 2.5)
CHECK_CONDITION = (ROOM, 1.0)
SHARES = (0.10, 0.25, 0.50)
VERDICT_SHARE = 0.25
#: a published cell that loses less than this, in ampere-hours, has no measurable loss
MIN_LOSS = 1e-4
#: the response must change the loss by at least this share of the published loss somewhere
READ_SHARE = 0.05
CHECK_TOLERANCE = 0.05
BARRIER_ERROR = 0.212
POTENTIAL_ERROR = 0.390
LITERATURE_SPREAD = 10.0

DEFAULT_FILM = "solvent-diffusion limited"
FACTORS = (0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 10.0, 30.0, 100.0)
VOLTS = (-0.1, -0.05, -0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1)
JOULES = (-20000.0, -10000.0, -5000.0, -2000.0, 0.0, 2000.0, 5000.0, 10000.0, 20000.0)

#: part "a" is the first electron transfer, part "b" the transport through the film, "-" neither.
#: ``model`` is how the parameter is compared: "potential", "barrier", "rate" or "" for none.
SPECS = (
    {"key": "solvent:resistivity", "film": "solvent-diffusion limited",
     "name": "SEI resistivity [Ohm.m]", "kind": "scale", "values": FACTORS, "part": "b",
     "model": "barrier", "label": "resistivity of the film (ion transport)"},
    {"key": "solvent:diffusivity", "film": "solvent-diffusion limited",
     "name": "SEI solvent diffusivity [m2.s-1]", "kind": "scale", "values": FACTORS, "part": "-",
     "model": "", "label": "diffusivity of the solvent in the film"},
    {"key": "solvent:volume", "film": "solvent-diffusion limited",
     "name": "SEI partial molar volume [m3.mol-1]", "kind": "scale", "values": FACTORS,
     "part": "-", "model": "", "label": "partial molar volume of the film"},
    {"key": "solvent:energy", "film": "solvent-diffusion limited",
     "name": "SEI growth activation energy [J.mol-1]", "kind": "shift", "values": JOULES,
     "part": "-", "model": "", "label": "activation energy of the film growth", "cold_only": True},
    {"key": "reaction:current", "film": "reaction limited",
     "name": "SEI reaction exchange current density [A.m-2]", "kind": "scale",
     "values": FACTORS, "part": "a", "model": "rate",
     "label": "rate of the film-forming reaction (exchange current density)"},
    {"key": "reaction:potential", "film": "reaction limited",
     "name": "SEI open-circuit potential [V]", "kind": "shift", "values": VOLTS, "part": "a",
     "model": "potential", "label": "potential of the film-forming reaction"},
    {"key": "reaction:resistivity", "film": "reaction limited",
     "name": "SEI resistivity [Ohm.m]", "kind": "scale", "values": FACTORS, "part": "b",
     "model": "barrier", "label": "resistivity of the film (ion transport)"},
    {"key": "reaction:volume", "film": "reaction limited",
     "name": "SEI partial molar volume [m3.mol-1]", "kind": "scale", "values": FACTORS,
     "part": "-", "model": "", "label": "partial molar volume of the film"},
    {"key": "electron:conductivity", "film": "electron-migration limited",
     "name": "SEI electron conductivity [S.m-1]", "kind": "scale", "values": FACTORS,
     "part": "-", "model": "", "label": "electron conductivity of the film"},
    {"key": "electron:potential", "film": "electron-migration limited",
     "name": "SEI open-circuit potential [V]", "kind": "shift", "values": VOLTS, "part": "a",
     "model": "potential", "label": "potential of the film-forming reaction"},
    {"key": "interstitial:diffusivity", "film": "interstitial-diffusion limited",
     "name": "SEI lithium interstitial diffusivity [m2.s-1]", "kind": "scale",
     "values": FACTORS, "part": "b", "model": "barrier",
     "label": "diffusivity of lithium in the film (ion transport)"},
    {"key": "ec:rate", "film": "ec reaction limited",
     "name": "SEI kinetic rate constant [m.s-1]", "kind": "scale", "values": FACTORS,
     "part": "a", "model": "rate", "label": "rate constant of the film-forming reaction"},
    {"key": "ec:resistivity", "film": "ec reaction limited",
     "name": "SEI resistivity [Ohm.m]", "kind": "scale", "values": FACTORS, "part": "b",
     "model": "barrier", "label": "resistivity of the film (ion transport)"},
)
FILMS = tuple(dict.fromkeys(s["film"] for s in SPECS))


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# One cell
# --------------------------------------------------------------------------- #
def cycle_for(rate: float) -> Tuple[str, str, str]:
    """One cycle of the ageing run at the discharge rate `rate`."""
    return (f"Discharge at {float(rate):g}C until 2.5 V", "Charge at 1C until 4.2 V",
            "Hold at 4.2 V until 50 mA")


def parameters_for():
    """The cell of item MS9 with every film parameter of the published OKane2022 set."""
    from cmfqsar import cellmodel as CM
    p = CM.published_parameters(BASE)
    film = CM.published_parameters(FILM_SET)
    for name in film.keys():
        if "SEI" in name and "cracks" not in name and name in p.keys():
            p[name] = film[name]
    return p


def spec_by_key(key: str) -> dict:
    for s in SPECS:
        if s["key"] == key:
            return s
    raise KeyError(key)


def centre_of(spec: dict) -> float:
    return 1.0 if spec["kind"] == "scale" else 0.0


def lost_capacity(run) -> float:
    """The capacity lost between the first and the last cycle, or not-a-number when the run did
    not complete or its last discharge did not end at the voltage limit."""
    c = np.asarray(run.capacity, float).ravel()
    if not (run.ok and run.at_cutoff and len(c) > 1 and np.all(np.isfinite(c))):
        return float("nan")
    return float(c[0] - c[-1])


def energy_of_factor(factor: float, temperature: float = ROOM) -> float:
    """The shift of a barrier, in eV, that puts `factor` on a rate at `temperature`."""
    return float(KB_EV * temperature * np.log(float(factor)))


def job_path(temperature: float, rate: float, key: str) -> str:
    return os.path.join(JOBS, f"{temperature:.0f}K_{rate:g}C_{key.replace(':', '-')}.json")


def run_job(job: Tuple[float, float, str, int]) -> dict:
    """The response curve of one parameter under one condition (a function of its own, so that it
    can run in another process)."""
    temperature, rate, key, cycles = job
    from cmfqsar import cellmodel as CM
    from cmfqsar.interfaces import CellParameter

    spec = spec_by_key(key)
    t0 = time.time()
    p = parameters_for()
    scale = spec["kind"] == "scale"
    parameter = CellParameter(name=spec["name"], value=centre_of(spec), kind=spec["kind"])
    common = dict(cycles=int(cycles), base=BASE, kind=KIND, options={"SEI": spec["film"]},
                  cycle=cycle_for(rate), temperature=temperature, parameters=p)
    values = list(spec["values"])
    runs = CM.response(parameter, values, **common)
    lost = [lost_capacity(r) for r in runs]
    first = [float(r.capacity[0]) if len(r.capacity) else float("nan") for r in runs]
    k = values.index(centre_of(spec))
    entry = {"temperature": float(temperature), "rate": float(rate), "key": key,
             "film": spec["film"], "cycles": int(cycles), "values": [float(v) for v in values],
             "lost": lost, "first": first,
             "ended": [r.termination for r in runs], "messages": [r.message for r in runs],
             "published_loss": lost[k], "published_first": first[k], "ranges": {}}
    if np.isfinite(lost[k]) and lost[k] >= MIN_LOSS:
        for share in SHARES:
            entry["ranges"][f"{share:g}"] = CM.tolerated_range(
                values, lost, centre_of(spec), share * lost[k], log=scale)
        if (temperature, rate) == CHECK_CONDITION:
            entry["edges"] = _edge_check(entry, spec, parameter, common, p)
    entry["seconds"] = round(time.time() - t0, 1)
    return entry


def _edge_check(entry: dict, spec: dict, parameter, common: dict, p) -> dict:
    """Run the cell at the two ends of the range read at the verdict share and say how far the
    lost capacity is from the limit."""
    from cmfqsar import cellmodel as CM
    r = entry["ranges"][f"{VERDICT_SHARE:g}"]
    out = {}
    for side in ("low", "high"):
        if r[f"{side}_ends"] != "crossed":
            out[side] = None
            continue
        run = CM.run_cell({spec["name"]: parameter.apply(p[spec["name"]], r[side])},
                          details=True, **common)
        lost = lost_capacity(run)
        out[side] = {"value": float(r[side]), "relative": float((lost - entry["published_loss"])
                                                                / entry["published_loss"])}
    return out


# --------------------------------------------------------------------------- #
# Reading the jobs
# --------------------------------------------------------------------------- #
def nearer(spec: dict, r: dict) -> Tuple[float, str]:
    """How far the nearer end of a range is from the published value, and how that end ended.

    For a factor it is the ratio (at least one); for a shift it is the distance, in the unit of the
    shift."""
    c = centre_of(spec)
    if spec["kind"] == "scale":
        a, b = c / r["low"], r["high"] / c
    else:
        a, b = c - r["low"], r["high"] - c
    return (float(a), r["low_ends"]) if a <= b else (float(b), r["high_ends"])


def responds(entry: dict, spec: dict) -> bool:
    """Does the lost capacity change by at least READ_SHARE of the published loss somewhere?"""
    lost = np.asarray(entry["lost"], float)
    ref = entry["published_loss"]
    if not np.isfinite(ref) or ref <= 0:
        return False
    ok = np.isfinite(lost)
    return bool(np.any(np.abs(lost[ok] - ref) >= READ_SHARE * ref))


def tolerance_in_unit(spec: dict, value: float, temperature: float = ROOM) -> float:
    """The tolerated distance in the unit the model of the part is compared in: eV of a barrier
    for a factor on a rate that follows a barrier, volts for a potential, the factor for a rate
    that no model predicts."""
    if spec["model"] == "barrier":
        return energy_of_factor(value, temperature)
    return float(value)


def verdict(spec: dict, tolerance: float) -> str:
    """The answer for one parameter, from its tolerated distance at the verdict share (the factor
    for a scale, the shift for a shift) in the least tolerant condition."""
    if spec["kind"] == "scale" and tolerance >= LITERATURE_SPREAD:
        return "a published value is enough"
    if spec["model"] == "barrier":
        e = energy_of_factor(tolerance)
        return ("the model is accurate enough" if e >= BARRIER_ERROR
                else "the model is not accurate enough")
    if spec["model"] == "potential":
        return ("the model is accurate enough" if tolerance >= POTENTIAL_ERROR
                else "the model is not accurate enough")
    return "a published value is not enough, and no model of this rate exists"


def summarise(jobs: Dict[Tuple[float, float, str], dict]) -> dict:
    """The answers of the stage from the stored jobs."""
    out = {"specs": {}, "parts": {}}
    share = f"{VERDICT_SHARE:g}"
    for spec in SPECS:
        rows = []
        for (t, r) in CONDITIONS:
            e = jobs.get((t, r, spec["key"]))
            if e is None:
                continue
            row = {"temperature": t, "rate": r, "published_loss": e["published_loss"],
                   "responds": responds(e, spec), "range": e["ranges"].get(share)}
            if row["range"] is not None:
                row["nearer"], row["ends"] = nearer(spec, row["range"])
            rows.append(row)
        measured = [x for x in rows if x["range"] is not None]
        worst = min(measured, key=lambda x: x["nearer"]) if measured else None
        room = next((x for x in rows if (x["temperature"], x["rate"]) == CHECK_CONDITION), None)
        out["specs"][spec["key"]] = {
            "rows": rows, "worst": worst, "room": room,
            "responds": any(x["responds"] for x in rows),
            "answer": verdict(spec, worst["nearer"]) if worst else "no measurable loss"}
    default_ok = all(
        any(jobs.get((t, r, s["key"])) is not None
            and np.isfinite(jobs[(t, r, s["key"])]["published_loss"])
            and jobs[(t, r, s["key"])]["published_loss"] >= MIN_LOSS
            for s in SPECS if s["film"] == DEFAULT_FILM and not s.get("cold_only"))
        for (t, r) in CONDITIONS)
    reads = all(v["responds"] for v in out["specs"].values())
    closed = {}
    for part in ("a", "b"):
        closed[part] = any(
            v["room"] is not None and v["room"].get("range") is not None
            and v["room"]["ends"] != "open"
            for k, v in out["specs"].items() if spec_by_key(k)["part"] == part)
    out["parts"] = {"default_film_measured": default_ok, "every_parameter_read": reads,
                    "closed_at_room": closed}
    out["met"] = bool(default_ok and reads and all(closed.values()))
    return out


def load_jobs(results: str = RESULTS) -> Dict[Tuple[float, float, str], dict]:
    out = {}
    folder = os.path.join(results, "jobs")
    for t, r in CONDITIONS:
        for s in SPECS:
            path = os.path.join(folder, os.path.basename(job_path(t, r, s["key"])))
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as fh:
                    out[(t, r, s["key"])] = json.load(fh)
    return out


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def wanted_jobs(cycles: int = CYCLES) -> List[Tuple[float, float, str, int]]:
    jobs = []
    for t, r in CONDITIONS:
        for s in SPECS:
            if s.get("cold_only") and abs(t - ROOM) < 1e-9:
                continue          # the activation energy does not change a rate at 298.15 K
            jobs.append((t, r, s["key"], cycles))
    return jobs


def run(results: str = RESULTS, workers: int = 4, cycles: int = CYCLES) -> None:
    global JOBS
    JOBS = os.path.join(results, "jobs")
    os.makedirs(JOBS, exist_ok=True)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"        # one thread per run, so that the runs do not wait for each other
    todo = [j for j in wanted_jobs(cycles) if not os.path.isfile(job_path(j[0], j[1], j[2]))]
    log(f"{len(todo)} jobs to run, {workers} at a time, {cycles} cycles each")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=int(workers)) as pool:
        futures = {pool.submit(run_job, j): j for j in todo}
        done = 0
        for f in as_completed(futures):
            j = futures[f]
            entry = f.result()
            with open(job_path(j[0], j[1], j[2]), "w", encoding="utf-8") as fh:
                json.dump(entry, fh, indent=1)
            done += 1
            log(f"  {done} of {len(todo)}: {j[0]:.0f} K, {j[1]:g}C, {j[2]}: published loss "
                f"{entry['published_loss']:.5f} A.h, {entry['seconds']:.0f} s "
                f"({(time.time() - t0) / 60:.0f} min)")


# --------------------------------------------------------------------------- #
# The table
# --------------------------------------------------------------------------- #
def _num(v: float, nd: int = 3) -> str:
    return "none" if v is None or not np.isfinite(v) else f"{v:.{nd}g}"


def range_text(spec: dict, r: Optional[dict]) -> str:
    """A tolerated range as text, with the ends that are not crossed marked."""
    if r is None:
        return "no measurable loss"
    mark = {"crossed": "", "open": " (open)", "refused": " (refused)"}
    if spec["kind"] == "scale":
        lo, hi = f"x{_num(r['low'])}", f"x{_num(r['high'])}"
    else:
        scale = 1000.0 if "[V]" in spec["name"] else 1.0
        unit = " mV" if "[V]" in spec["name"] else " J/mol"
        lo, hi = f"{r['low'] * scale:+.4g}{unit}", f"{r['high'] * scale:+.4g}{unit}"
    return f"{lo}{mark[r['low_ends']]} to {hi}{mark[r['high_ends']]}"


def report_lines(jobs: Dict[Tuple[float, float, str], dict]) -> List[str]:
    s = summarise(jobs)
    L = [f"# How accurately the film of the negative electrode has to be known (plan item BT13, "
         "tolerance stage)", "",
         f"The cell is the published Chen2020 cell of item MS9 with the film parameters of the "
         f"OKane2022 set, cycled {CYCLES} times under seven of the eight conditions of the "
         "stress stage (2.5C at 298 K cannot be discharged by the single-particle model). The quantity is the capacity lost between the first "
         "and the last cycle. A parameter is changed over a fixed set of points; the tolerated "
         "range is the range in which the lost capacity stays within a share of the published "
         "loss. A factor is written as x and a number; a shift in mV or J/mol. An end is marked "
         "'open' when the points ran out and 'refused' when the cell model gave no usable run "
         "at the next point.", ""]
    L += ["## Capacity lost by the published cell", "",
          "| Film model | Condition | Capacity at the first cycle, A.h | Capacity lost, A.h | "
          "Share of the first capacity, % |", "|---|---|---:|---:|---:|"]
    for film in FILMS:
        for t, r in CONDITIONS:
            e = next((jobs[(t, r, sp["key"])] for sp in SPECS
                      if sp["film"] == film and (t, r, sp["key"]) in jobs), None)
            if e is None:
                continue
            q, lost = e["published_first"], e["published_loss"]
            L.append(f"| {film} | {t:.0f} K, {r:g}C | {_num(q, 4)} | {_num(lost, 3)} | "
                     f"{_num(100 * lost / q if q else float('nan'), 3)} |")
    L.append("")
    for sh in SHARES:
        L += [f"## Tolerated range at 298 K and the one-hour rate, loss within {100 * sh:.0f} % "
              "of the published loss", "",
              "| Parameter | Film model | Part | Tolerated range |", "|---|---|---|---|"]
        for spec in SPECS:
            e = jobs.get((ROOM, 1.0, spec["key"]))
            if e is None:
                continue
            L.append(f"| {spec['label']} | {spec['film']} | {spec['part']} | "
                     f"{range_text(spec, e['ranges'].get(f'{sh:g}'))} |")
        L.append("")
    L += [f"## Least tolerant condition, loss within {100 * VERDICT_SHARE:.0f} %", "",
          "| Parameter | Film model | Part | Condition | Tolerated range | "
          "Tolerated shift of the barrier at 298 K, eV | Answer |",
          "|---|---|---|---|---|---|---|"]
    for spec in SPECS:
        v = s["specs"][spec["key"]]
        w = v["worst"]
        if w is None:
            L.append(f"| {spec['label']} | {spec['film']} | {spec['part']} | - | - | - | "
                     f"{v['answer']} |")
            continue
        ev = (f"{energy_of_factor(w['nearer']):.3f}" if spec["model"] == "barrier" else "-")
        L.append(f"| {spec['label']} | {spec['film']} | {spec['part']} | "
                 f"{w['temperature']:.0f} K, {w['rate']:g}C | {range_text(spec, w['range'])} | "
                 f"{ev} | {v['answer']} |")
    L += ["", "The model error is 0.212 eV for the hop barrier of part (b) and 0.390 V for the "
          "reduction potential of part (a). A published value is enough when the tolerated "
          f"range holds a factor of {LITERATURE_SPREAD:g} on both sides.", ""]
    edges = [(k, jobs[(ROOM, 1.0, k)].get("edges")) for k in (sp["key"] for sp in SPECS)
             if (ROOM, 1.0, k) in jobs and jobs[(ROOM, 1.0, k)].get("edges")]
    if edges:
        L += ["## Check of the response curve at 298 K and the one-hour rate", "",
              f"The cell was run at the ends of the range read at {100 * VERDICT_SHARE:.0f} %. "
              f"The relative change of the lost capacity should be {VERDICT_SHARE:+.2f} at the "
              "upper end and the opposite sign at the lower one, within "
              f"{CHECK_TOLERANCE:.2f}.", "",
              "| Parameter | Film model | Lower end | Upper end |", "|---|---|---|---|"]
        for k, ed in edges:
            sp = spec_by_key(k)
            f = lambda x: "-" if x is None else f"{x['relative']:+.3f}"
            L.append(f"| {sp['label']} | {sp['film']} | {f(ed['low'])} | {f(ed['high'])} |")
        L.append("")
    L += ["## The gate", "",
          f"1. The default film model gives a measurable loss under all seven conditions: "
          f"{'yes' if s['parts']['default_film_measured'] else 'no'}.",
          f"2. Every parameter changes the loss by at least {100 * READ_SHARE:.0f} % somewhere: "
          f"{'yes' if s['parts']['every_parameter_read'] else 'no'}"
          + ("" if s["parts"]["every_parameter_read"] else " (not read: " + ", ".join(
              k for k, v in s["specs"].items() if not v["responds"]) + ")") + ".",
          "3. A range that is not open on its nearer side at 298 K and the one-hour rate: "
          f"part (a) {'yes' if s['parts']['closed_at_room']['a'] else 'no'}, part (b) "
          f"{'yes' if s['parts']['closed_at_room']['b'] else 'no'}.", "",
          f"**Gate of the tolerance stage of item BT13: {'met' if s['met'] else 'not met'}.**", ""]
    return L


def write_table(results: str = RESULTS) -> str:
    jobs = load_jobs(results)
    if not jobs:
        raise SystemExit(f"{results} holds no jobs: run this benchmark first")
    text = "\n".join(report_lines(jobs))
    path = os.path.join(results, "table.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    with open(os.path.join(results, "ageing.json"), "w", encoding="utf-8") as fh:
        json.dump(summarise(jobs), fh, indent=1, default=float)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--report", action="store_true", help="write the table from the stored jobs")
    ap.add_argument("--workers", type=int, default=4, help="how many cell runs at once")
    ap.add_argument("--cycles", type=int, default=CYCLES, help="cycles of every run")
    ap.add_argument("--results", default=RESULTS)
    a = ap.parse_args(argv)
    if not a.report:
        run(a.results, a.workers, a.cycles)
    log(f"table: {write_table(a.results)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""
What limits a battery cell, and what can measured discharges tell? (plan items MS9, BT9 to BT13)

`run_cellmodel.py` has two results that were read against no cheap reference.

1. The scan ranks 12 inputs of the cell by how much the capacity changes when one input changes.
   Reading A changes every input by a factor of 2. Is that ranking a property of the cell, or of
   the size of the change and of the model? This script ranks the inputs again with cheap
   alternatives: a small change (a factor of 1.1), other sizes (1.3 and 4), a simpler model (SPMe,
   which treats the electrolyte in a simplified way), and the ranking at room temperature used
   for every condition. The agreement with reading A is the rank correlation (Spearman) of the
   12 changes, and the overlap of the three inputs that change the capacity most.

2. The measured discharges of the cell (four rates, room temperature) were compared with the
   program's inputs, and every input of the electrolyte "worked". Could the measurement have said
   otherwise? For each input the model is run at the four rates with the input changed (by a
   factor of 2, and by the deviation that the repository states for it), and the change of the
   voltage curve is compared with the difference between the three measured cells. An input is
   visible at a rate when its change is larger than that difference, or when it moves the
   capacity by more than 5 %.

Usage
-----
    python benchmarks/run_cell_cheap.py                  # about 8 minutes
    python benchmarks/run_cell_cheap.py --stage rank
    python benchmarks/run_cell_cheap.py --stage visible
    python benchmarks/run_cell_cheap.py --report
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

import run_cellmodel as RC  # noqa: E402

RESULTS = os.path.join(HERE, "results", "cell_cheap")
CELL_RESULTS = RC.RESULTS

#: the sizes of change that the ranking is repeated with. A factor multiplies and divides the
#: input; a shift is added and subtracted. The pairs belong together: a factor of 2 and a shift
#: of 0.05 are reading A of the scan.
SIZES = {"1.1": (1.1, 0.005), "1.3": (1.3, 0.015), "2": (2.0, 0.05), "4": (4.0, 0.10)}
#: the arms of the ranking, the reference is reading A of the scan (size "2", full model)
RANK_ARMS = ("size 1.1", "size 1.3", "size 4", "simpler model", "room temperature", "stated deviations")
TOP = 3
#: the discharge rates of the measured set, room temperature, no heat
RATES = RC.MEASURED_RATES
#: an input is visible at a rate when it moves the capacity by more than this share
VISIBLE_CAPACITY = RC.MEASURED_CAPACITY_SHARE


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Plain functions on numbers
# --------------------------------------------------------------------------- #
def rank_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman rank correlation of two lists, over the entries where both are numbers. Tied
    values share the mean rank. Not a number when fewer than 3 entries remain or one list is
    constant."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    from scipy.stats import rankdata

    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def top_overlap(a: Sequence[float], b: Sequence[float], k: int = TOP) -> int:
    """How many of the k largest entries of a are also among the k largest of b (entries that
    are not numbers rank last)."""
    def top(x):
        x = np.where(np.isfinite(np.asarray(x, float)), np.asarray(x, float), -np.inf)
        return set(np.argsort(-x, kind="stable")[:k].tolist())
    return len(top(a) & top(b))


def voltage_change(cap_a, volt_a, cap_b, volt_b) -> float:
    """Root mean square difference (volt) between two discharge curves at equal discharged
    capacity, on the grid of the measured stage. Not a number when either discharge is shorter
    than the shortest that the measured stage compares."""
    if cap_a is None or cap_b is None:
        return float("nan")
    last = min(float(cap_a[-1]), float(cap_b[-1]))
    if last < RC.MEASURED_SHORTEST:
        return float("nan")
    grid = np.linspace(RC.MEASURED_FIRST, last * RC.MEASURED_LAST, RC.MEASURED_POINTS)
    d = np.interp(grid, cap_a, volt_a) - np.interp(grid, cap_b, volt_b)
    return float(np.sqrt(np.mean(d ** 2)))


def spread_of_cells(rms_each: Sequence[float]) -> float:
    """The range of the voltage difference to the model over the measured cells: the largest
    minus the smallest root mean square difference (volt)."""
    v = np.asarray(rms_each, float)
    v = v[np.isfinite(v)]
    return float(v.max() - v.min()) if len(v) else float("nan")


def is_visible(capacity_shares: Sequence[float], voltage_changes: Sequence[float],
               spread: float) -> bool:
    """An input is visible when a change of it moves the capacity by more than the limit, or
    moves the voltage curve by more than the spread between the cells. A discharge that is too
    short to compare (not-a-number voltage change) counts as visible when its capacity moved
    by more than the limit, and as not visible otherwise."""
    cap = any(np.isfinite(s) and abs(s) > VISIBLE_CAPACITY for s in capacity_shares)
    volt = any(np.isfinite(v) and v > spread for v in voltage_changes)
    return bool(cap or volt)


def seen_level(capacity_shares: Sequence[float], voltage_changes: Sequence[float],
               spread: float, model_error: float) -> str:
    """How clearly the measurement shows an input: "model" when a change is larger than the
    voltage difference that the published set itself has to the measured curve (so it cannot be
    mistaken for another error of the model), "cells" when it is larger than the spread between
    the measured cells only, and "no" otherwise."""
    if is_visible(capacity_shares, voltage_changes, model_error):
        return "model"
    if is_visible(capacity_shares, voltage_changes, spread):
        return "cells"
    return "no"


def levels(spec: dict, size: Tuple[float, float]) -> Tuple[float, float]:
    """The lower and the upper value of one input for a size of change: factors for a scaled
    input, shifts for a shifted one."""
    factor, shift = size
    return (1.0 / factor, factor) if spec["kind"] == "scale" else (-shift, shift)


def largest_share(base: float, capacities: Sequence[float]) -> float:
    """The largest absolute change of the capacity as a share of the base, not a number when a
    run gave no capacity."""
    shares = [abs(RC.scan_share(base, c)) for c in capacities]
    return float(max(shares)) if all(np.isfinite(shares)) else float("nan")


# --------------------------------------------------------------------------- #
# Stage rank
# --------------------------------------------------------------------------- #
def rank_path(results: str, temperature: float, rate: float) -> str:
    return os.path.join(results, f"rank_{temperature:.0f}K_{rate:g}C.json")


def _runner(kind: str, temperature: float, rate: float, p, four):
    from cmfqsar import cellmodel as CM
    from cmfqsar.interfaces import CellParameter

    common = dict(cycles=1, base=RC.BASE, kind=kind, cycle=CM.discharge(rate),
                  temperature=temperature, parameters=p)
    ref = CM.run_cell(four, details=True, **common)

    def capacity(spec, value) -> float:
        par = CellParameter(name=spec["name"], value=1.0 if spec["kind"] == "scale" else 0.0,
                            kind=spec["kind"])
        start = four.get(spec["name"], p[spec["name"]])
        run_ = CM.run_cell({**four, spec["name"]: par.apply(start, float(value))},
                           details=True, **common)
        return float(run_.final) if RC._usable(run_) else float("nan")

    return (float(ref.final) if RC._usable(ref) else float("nan")), capacity


def scan_condition(kind: str, temperature: float, rate: float, size_names: Sequence[str],
                   p, four) -> dict:
    """For one model and one condition: the base capacity and, for each size in `size_names`,
    the largest change of the capacity (share of the base) of each of the 12 inputs."""
    base, capacity = _runner(kind, temperature, rate, p, four)
    out = {"base": base, "sizes": {}}
    for name in size_names:
        row = {}
        for spec in RC.SCAN_INPUTS:
            caps = [capacity(spec, v) for v in levels(spec, SIZES[name])]
            row[spec["key"]] = largest_share(base, caps) if np.isfinite(base) else float("nan")
        out["sizes"][name] = row
    return out


def stored_scan(results: str, temperature: float, rate: float) -> dict:
    """Reading A and reading B of the stored scan, as lists over the 12 inputs and the stated
    deviations (not a number where the input has none)."""
    with open(RC.scan_path(results, temperature, rate), encoding="utf-8") as fh:
        d = json.load(fh)
    keys = [s["key"] for s in RC.SCAN_INPUTS]
    return {"base": float(d["reference"]),
            "a": [RC._scan_largest(d["inputs"][k], d["reference"], "a") for k in keys],
            "b": [RC._scan_largest(d["inputs"][k], d["reference"], "b") for k in keys]}


def stage_rank(results: str = RESULTS, force: bool = False) -> None:
    from cmfqsar import cellmodel as CM

    os.makedirs(results, exist_ok=True)
    p = CM.published_parameters(RC.BASE)
    four = CM.measured_electrolyte()
    for temperature, rate in RC.stress_conditions():
        path = rank_path(results, temperature, rate)
        if os.path.isfile(path) and not force:
            log(f"{temperature:.0f} K, {rate:g}C: there already")
            continue
        t0 = time.time()
        full = scan_condition(RC.STRESS_MODEL, temperature, rate, ("1.1", "1.3", "4"), p, four)
        simple = scan_condition("SPMe", temperature, rate, ("2",), p, four)
        entry = {"temperature": float(temperature), "rate": float(rate), "full": full,
                 "simple": simple, "seconds": round(time.time() - t0, 1)}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(entry, fh, indent=1)
        log(f"{temperature:.0f} K, {rate:g}C: full model {full['base']:.3f} A.h, simpler model "
            f"{simple['base']:.3f} A.h ({entry['seconds']:.0f} s)")
    stage_control(results, force=force)


def stage_control(results: str = RESULTS, force: bool = False) -> None:
    """The scan of the stored reading A is run again for one condition. It must give the stored
    numbers, so that the new sizes are made the same way."""
    from cmfqsar import cellmodel as CM

    path = os.path.join(results, "control.json")
    if os.path.isfile(path) and not force:
        return
    p = CM.published_parameters(RC.BASE)
    four = CM.measured_electrolyte()
    temperature, rate = RC.SCAN_FOCUS
    new = scan_condition(RC.STRESS_MODEL, temperature, rate, ("2",), p, four)
    old = stored_scan(CELL_RESULTS, temperature, rate)
    mine = [new["sizes"]["2"][s["key"]] for s in RC.SCAN_INPUTS]
    diff = float(np.nanmax(np.abs(np.asarray(mine) - np.asarray(old["a"]))))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"temperature": float(temperature), "rate": float(rate),
                   "base": new["base"], "stored_base": old["base"],
                   "largest_difference": diff}, fh, indent=1)
    log(f"control at {temperature:.0f} K and {rate:g}C: the largest difference to the stored "
        f"scan is {diff:.2g}")


def read_rank(results: str = RESULTS) -> Optional[List[dict]]:
    paths = [rank_path(results, t, r) for t, r in RC.stress_conditions()]
    if not all(os.path.isfile(x) for x in paths):
        return None
    rows = []
    for x in paths:
        with open(x, encoding="utf-8") as fh:
            rows.append(json.load(fh))
    return rows


def agreement(entry: dict, cell_results: str = CELL_RESULTS) -> Dict[str, dict]:
    """For one condition: the rank correlation and the top-3 overlap of each arm with reading A
    of the stored scan."""
    keys = [s["key"] for s in RC.SCAN_INPUTS]
    ref = stored_scan(cell_results, entry["temperature"], entry["rate"])
    room = stored_scan(cell_results, RC.ROOM, 1.0)
    arms = {
        "size 1.1": [entry["full"]["sizes"]["1.1"][k] for k in keys],
        "size 1.3": [entry["full"]["sizes"]["1.3"][k] for k in keys],
        "size 4": [entry["full"]["sizes"]["4"][k] for k in keys],
        "simpler model": [entry["simple"]["sizes"]["2"][k] for k in keys],
        "room temperature": room["a"],
        "stated deviations": ref["b"],
    }
    out = {}
    for name, values in arms.items():
        out[name] = {"rho": rank_correlation(values, ref["a"]),
                     "top": top_overlap(values, ref["a"])}
    return out


# --------------------------------------------------------------------------- #
# Stage visible
# --------------------------------------------------------------------------- #
def stated_levels(spec: dict) -> Optional[Tuple[float, float]]:
    """The lower and upper value of the stated deviation of one input at room temperature, or
    None when the input has none. The activation energy has no effect at the temperature where
    the published laws are anchored, so the exchange currents give 1 and 1."""
    return RC.scan_levels(spec, RC.ROOM)["b"]


def visible_path(results: str) -> str:
    return os.path.join(results, "visible.json")


def stage_visible(results: str = RESULTS, force: bool = False) -> None:
    from cmfqsar import cellmodel as CM
    from cmfqsar.interfaces import CellParameter

    path = visible_path(results)
    if os.path.isfile(path) and not force:
        log("the visible stage is there already")
        return
    os.makedirs(results, exist_ok=True)
    with open(os.path.join(CELL_RESULTS, "measured.json"), encoding="utf-8") as fh:
        stored = json.load(fh)
    p = CM.published_parameters(RC.BASE)
    out = {"temperature": RC.ROOM, "rates": []}
    for rate in RATES:
        t0 = time.time()
        rec = next(r for r in stored["rates"] if abs(r["rate"] - rate) < 1e-9)
        published = next(r for r in rec["runs"] if r["label"] == "the published set")
        spread = spread_of_cells(published["rms_each"])
        cap0, volt0, _ = RC.solve_discharge(p, {}, rate)
        entry = {"rate": float(rate), "base_capacity": float(cap0[-1]), "spread": spread,
                 "published_rms": float(published["rms"]), "inputs": {}}
        for spec in RC.SCAN_INPUTS:
            par = CellParameter(name=spec["name"], value=1.0 if spec["kind"] == "scale" else 0.0,
                                kind=spec["kind"])
            row = {}
            for reading, pair in (("x2", levels(spec, SIZES["2"])), ("stated", stated_levels(spec))):
                if pair is None:
                    continue
                shares, volts = [], []
                for v in pair:
                    cap, volt, _ = RC.solve_discharge(
                        p, {spec["name"]: par.apply(p[spec["name"]], float(v))}, rate)
                    if cap is None or len(cap) < 5:
                        shares.append(float("nan"))
                        volts.append(float("nan"))
                        continue
                    shares.append(RC.scan_share(float(cap0[-1]), float(cap[-1])))
                    volts.append(voltage_change(cap0, volt0, cap, volt))
                row[reading] = {"capacity_share": shares, "voltage_change": volts,
                                "visible": is_visible(shares, volts, spread)}
            entry["inputs"][spec["key"]] = row
        entry["seconds"] = round(time.time() - t0, 1)
        out["rates"].append(entry)
        log(f"{rate:g}C: spread between the cells {1000 * spread:.1f} mV ({entry['seconds']:.0f} s)")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


def read_visible(results: str = RESULTS) -> Optional[dict]:
    path = visible_path(results)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #
def _f(v: float, nd: int = 2) -> str:
    return "none" if not np.isfinite(v) else f"{v:.{nd}f}"


def rate_name(rate: float) -> str:
    return RC.rate_name(rate)


def where(entry: dict) -> str:
    return f"{entry['temperature']:.0f} K and {entry['rate']:g}C"


def report(results: str = RESULTS) -> str:
    rank = read_rank(results)
    vis = read_visible(results)
    if rank is None or vis is None:
        raise SystemExit("run the benchmark first")
    with open(os.path.join(results, "control.json"), encoding="utf-8") as fh:
        control = json.load(fh)
    keys = [s["key"] for s in RC.SCAN_INPUTS]
    label = {s["key"]: s["label"] for s in RC.SCAN_INPUTS}
    out = ["# What limits a battery cell, and what measured discharges can tell", ""]
    out.append("The cell is the Chen2020 cell, the full model (DFN), one discharge, the measured "
               "electrolyte. The first part ranks 12 inputs by the change of the capacity and "
               "asks whether cheap alternatives give the same ranking as reading A of the scan. "
               "The second part asks which inputs the four measured discharges could have "
               "shown to be wrong.")
    out.append("")
    out.append("## Control")
    out.append("")
    out.append(f"The scan of reading A was run again at {control['temperature']:.0f} K and "
               f"{control['rate']:g}C. The largest difference to the stored scan is "
               f"{control['largest_difference']:.2g} (a share of the capacity), and the base "
               f"capacity is {control['base']:.4f} A.h against {control['stored_base']:.4f} A.h "
               "stored. The new sizes are made the same way.")
    out.append("")
    out.append("## Part 1: does the ranking of the inputs depend on how it is made?")
    out.append("")
    out.append("The numbers are the rank correlation (Spearman) with reading A over the 12 inputs "
               "and, after the slash, how many of the 3 inputs that change the capacity most are "
               "the same.")
    out.append("")
    head = "| Condition | " + " | ".join(RANK_ARMS) + " | Capacity, simpler model, A.h | Capacity, full model, A.h |"
    out.append(head)
    out.append("|---|" + "---:|" * (len(RANK_ARMS) + 2))
    table = []
    for e in rank:
        a = agreement(e)
        table.append(a)
        cells = [f"{_f(a[n]['rho'])} / {a[n]['top']}" for n in RANK_ARMS]
        out.append(f"| {where(e)} | " + " | ".join(cells)
                   + f" | {_f(e['simple']['base'], 3)} | {_f(e['full']['base'], 3)} |")
    out.append("")
    for n in RANK_ARMS:
        r = [t[n]["rho"] for t in table]
        out.append(f"- **{n}**: rank correlation {np.nanmin(r):.2f} to {np.nanmax(r):.2f}, "
                   f"mean {np.nanmean(r):.2f}; top 3 equal in "
                   f"{sum(t[n]['top'] == TOP for t in table)} of {len(table)} conditions.")
    out.append("")
    out.append("The three sizes of change belong to the same full model. The simpler model "
               "is SPMe, the room-temperature ranking is reading A at 298 K and 1C used for "
               "every condition, and the stated deviations are reading B of the scan "
               "(8 inputs have one).")
    out.append("")
    out.append("## Part 2: which inputs could the measured discharges show?")
    out.append("")
    out.append("The model is run at 298 K without heat at the four rates of the measured set, "
               "with one input changed at a time, starting from the published set. The change of "
               "the voltage curve is the root mean square difference (mV) to the unchanged "
               "curve at equal discharged capacity. The spread is the largest minus the smallest "
               "voltage difference of the published set over the three measured cells. An input is "
               f"visible when a change moves the capacity by more than {100 * VISIBLE_CAPACITY:g} % "
               "or the voltage curve by more than the spread. The numbers are the larger of the "
               "lower and the upper change.")
    out.append("")
    for reading, title in (("x2", "a factor of 2 (a shift of 0.05 V or 0.05 for the two shifted inputs)"),
                           ("stated", "the stated deviation of the input")):
        out.append(f"**Change by {title}.**")
        out.append("")
        out.append("| Input | " + " | ".join(f"{rate_name(r['rate'])}: voltage, mV | {rate_name(r['rate'])}: capacity, % | "
                                             f"{rate_name(r['rate'])}: seen" for r in vis["rates"]) + " |")
        out.append("|---|" + "---:|---:|---|" * len(vis["rates"]))
        for k in keys:
            if reading not in vis["rates"][0]["inputs"][k]:
                continue
            cells = []
            for r in vis["rates"]:
                c = r["inputs"][k][reading]
                v = np.nanmax(c["voltage_change"]) if np.isfinite(c["voltage_change"]).any() else float("nan")
                s = np.nanmax(np.abs(c["capacity_share"])) if np.isfinite(c["capacity_share"]).any() else float("nan")
                level = seen_level(c["capacity_share"], c["voltage_change"], r["spread"], r["published_rms"])
                cells.append(f"{_f(1000 * v, 1)} | {_f(100 * s, 1)} | {level}")
            out.append(f"| {label[k]} | " + " | ".join(cells) + " |")
        out.append("")
    out.append("**Spread between the three measured cells, and the voltage difference of the "
               "published set.**")
    out.append("")
    out.append("| Rate | Spread, mV | Published set, mV |")
    out.append("|---|---:|---:|")
    for r in vis["rates"]:
        out.append(f"| {rate_name(r['rate'])} | {1000 * r['spread']:.1f} | {1000 * r['published_rms']:.0f} |")
    out.append("")
    for reading, name in (("x2", "a factor of 2"), ("stated", "the stated deviation")):
        used = [k for k in keys if reading in vis["rates"][0]["inputs"][k]]
        for want, text in (("cells", "larger than the spread between the cells"),
                           ("model", "larger than the voltage difference of the published set")):
            seen = [k for k in used if any(
                seen_level(r["inputs"][k][reading]["capacity_share"],
                           r["inputs"][k][reading]["voltage_change"], r["spread"],
                           r["published_rms"]) in ((want,) if want == "model" else ("cells", "model"))
                for r in vis["rates"])]
            out.append(f"- With {name}, {len(seen)} of {len(used)} inputs are {text} at some rate"
                       + (": " + "; ".join(label[k] for k in seen) if seen else "") + ".")
    out.append("")
    out.append("## Part 3: what the four measured discharges say about the program's inputs")
    out.append("")
    out.append("From the three stored comparisons of the cell stage, each at the four rates. "
               "**No heat**: the cell stays at 298 K. **Heat**: a lumped thermal model lets the "
               "cell warm, as the measured cells did (to 29, 35, 46 and 58 degrees Celsius). "
               "**Heat and temperature**: the curves of the program's electrolyte also depend on "
               "the temperature. The voltage difference is the root mean square difference to "
               "the three measured cells, in mV. The last columns give the difference of each set "
               "to the published set, and whether the set works by the rule of the stage.")
    out.append("")
    out.append("| Setting | Rate | Published set, mV | Measured electrolyte, mV | Program's "
               "electrolyte, mV | Program's electrolyte and Bruggeman exponent, mV | Measured "
               "electrolyte minus published, mV | Program's electrolyte and Bruggeman exponent "
               "minus published, mV | Program's electrolyte and Bruggeman exponent works | "
               "Spread between the cells, mV |")
    out.append("|---|---|---:|---:|---:|---:|---:|---:|---|---:|")
    names = (("measured.json", "No heat"), ("heat.json", "Heat"),
             ("temperature.json", "Heat and temperature"))
    gaps = {}
    for fname, setting in names:
        with open(os.path.join(CELL_RESULTS, fname), encoding="utf-8") as fh:
            stored = json.load(fh)
        for r in vis["rates"]:
            rec = next(x for x in stored["rates"] if abs(x["rate"] - r["rate"]) < 1e-9)
            by = {x["label"]: x for x in rec["runs"]}
            pub = by["the published set"]["rms"]
            mel = by["the measured electrolyte"]["rms"]
            pro = by["the program's electrolyte (BT5, BT9, BT10, BT11)"]["rms"]
            bru = by["and the Bruggeman exponent (MS9)"]
            gaps[(setting, r["rate"])] = bru["rms"] - pub
            out.append(f"| {setting} | {rate_name(r['rate'])} | {1000 * pub:.1f} | {1000 * mel:.1f} | "
                       f"{1000 * pro:.1f} | {1000 * bru['rms']:.1f} | {1000 * (mel - pub):+.1f} | "
                       f"{1000 * (bru['rms'] - pub):+.1f} | {'yes' if bru['works'] else 'no'} | "
                       f"{1000 * r['spread']:.1f} |")
    out.append("")
    for _, setting in names:
        better = [rate_name(r["rate"]) for r in vis["rates"]
                  if gaps[(setting, r["rate"])] < -next(x for x in vis["rates"] if x is r)["spread"]]
        out.append(f"- {setting}: the program's electrolyte and Bruggeman exponent come closer to "
                   "the measured curve than the published set by more than the spread between the "
                   f"cells at {', '.join(better) if better else 'no rate'}.")
    out.append("")
    return "\n".join(out)


def write_table(results: str = RESULTS) -> str:
    text = report(results)
    with open(os.path.join(results, "table.md"), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")
    return text


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("rank", "visible"), action="append")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args(argv)
    if a.report:
        print(write_table())
        return 0
    stages = a.stage or ["rank", "visible"]
    if "rank" in stages:
        stage_rank(force=a.force)
    if "visible" in stages:
        stage_visible(force=a.force)
    print(write_table())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

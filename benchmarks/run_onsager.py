"""
Plan item BT10, a free pilot: does the transference number show in the boxes that item BT9 stored?

The cell model reads the cation transference number counted against the motion of the solvent.
It includes the motion of ions together: a cation and an anion that move as a pair carry no
current. The ratio of the self-diffusion coefficients, D+ / (D+ + D-), ignores that and is the
first reference of the item. The label of the item is the number from the Onsager coefficients,
the correlations of the collective displacements. They converge slowly, because a box gives one
sample of a collective displacement. Before paying for long runs, this pilot reads them from the
centres that item BT9 stored (one frame per picosecond for 4 ns, 1,000 solvent molecules) and
asks how large the error is.

The definition
--------------
Let X_i(t) be the sum of the unwrapped positions of the molecules of species i (the cations or the
anions), and R_s(t) the centre of mass of the solvent molecules. The collective coordinate
relative to the solvent is Y_i = X_i - N_i R_s, with N_i the number of molecules of i. The
Onsager coefficient is L_ij = lim d <dY_i . dY_j> / dt over the time origins, divided by
6 V k T. For singly charged ions the conductivity is sigma = e^2 (L_++ + L_-- - 2 L_+-), and the
share of the current that the cations carry is

    t+ = (L_++ - L_+-) / (L_++ + L_-- - 2 L_+-)

(Wheeler and Newman, Gudla et al.). The common factor of the three coefficients cancels. The
three slopes come from the mean squared displacement of three single trajectories, Y_+, Y_- and
Y_+ - Y_-, with the polarisation identity for the cross term:
<dY_+ . d(Y_+ - Y_-)> = (<dY_+^2> + <d(Y_+ - Y_-)^2> - <dY_-^2>) / 2.
The conductivity is that of ``cmfqsar.transport.conductivity`` (the number of cations equals
that of anions, so the frame of the solvent does not change it), and the pilot checks that.

The window and the error
------------------------
The slopes are fitted in the default window of ``cmfqsar.transport.default_window`` (from a
fortieth to a tenth of the run), the same window as the conductivity of item BT9. The error is
the standard error over the five blocks of time origins of ``cmfqsar.transport.diffusion``,
and the scatter between the two starts of the concentration series is read next to it.

The reading of the pilot, fixed before the boxes were read
-----------------------------------------------------------
The number is usable at room temperature if one start of 4 ns scatters by no more than 0.05 in t+
(the root mean square difference of the two starts divided by the square root of two, over the
six concentrations). The tolerance stage of item MS9 tolerates a shift of -0.13 or wider at 298 K
for a loss of 5 % of the capacity, so 0.05 is about a third of that. The pilot makes no claim
for the cold cells, where the tolerated shift is 0.03 to 0.06.

The six boxes of 30 ns (11 December 2026; the rule was fixed before any of these boxes ran)
-----------------------------------------------------------------------------------------------
The pilot says that a box of 4 ns is too short and that about 30 ns bring the scatter of one start
to 0.05. The next step is the six concentrations of the series, each run for 30 ns (names
``tn_c0p1`` to ``tn_c3p0`` in ``run_diffusion.py``, started with the second seed, the centres
stored every 2 ps). The two concentrations that already have a box of 20 ns with the first seed
(1.1 and 3.3 mol/kg) now have two independent long starts. The boxes are made on Google Colab with
the notebook ``benchmarks/colab/cmf_transport_colab.ipynb``, and are read with ``--stage long``.

What is read, and the thresholds (all four are constants of this file):

* *Precision.* The median over the six boxes of the block error of t+ is at most 0.05
  (:data:`LONG_BLOCK_ERROR`). And at the two concentrations that have two long starts, the root
  mean square difference of the two, divided by the square root of two, is at most 0.05
  (:data:`LONG_START_SCATTER`). That is the pilot's own threshold. It rests on two pairs only.
* *Level.* The mean of the absolute differences between the simulated number and the measured
  function of the study over the six concentrations is at most 0.13 (:data:`LEVEL_SHIFT`), the
  shift of the transference number that the tolerance stage of item MS9 allows at 298 K for a loss
  of 5 % of the capacity. This is the tolerance of the cell and not the uncertainty that the
  measured study states for its own function; that number was not read. And the rank correlation
  of the six simulated numbers with the six measured numbers is at least +0.83
  (:data:`LEVEL_RANK`), the one-sided 5 % limit of the rank correlation of six points.
* *Outcomes.* (a) Precise and the level reached: the label is usable for this force field, and
  the next step, 22 mixtures at about 50 hours, is planned under its own rule. (b) Precise and the
  level not reached: the item ends for this force field and no mixture is run. (c) Not precise:
  30 ns are not enough on this machine, and the item ends here.
* *Described and not judged.* The self ratio D+ / (D+ + D-) of the same boxes against the
  measured number, and the difference of the Onsager number from the self ratio. At 1.13 mol/L the
  box of 20 ns gave 0.37 against the measured 0.20, so the pilot already points to outcome (b).
  The long boxes are the test of that.

Stages
------
    python benchmarks/run_onsager.py --stage series    # the six concentrations, both starts, and the 20 ns runs
    python benchmarks/run_onsager.py --stage all62     # the 62 formulations
    python benchmarks/run_onsager.py --stage long      # the six boxes of 30 ns, when they are in the cache
    python benchmarks/run_onsager.py --stage report    # the table
    python benchmarks/run_onsager.py                   # all of them
"""

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import run_diffusion as RD                                                   # noqa: E402
from cmfqsar import transport as T                                           # noqa: E402

RESULTS = os.path.join(HERE, "results", "onsager")
#: one start of 4 ns may scatter by at most this much in t+ for the number to be usable at 298 K
USABLE_SCATTER = 0.05
BLOCKS = 5
#: the rule for the six boxes of 30 ns, fixed on 11 December 2026 before they ran
LONG_BLOCK_ERROR = 0.05     # the median block error of t+ over the six boxes, at most
LONG_START_SCATTER = 0.05   # the scatter of one long start (two concentrations), at most
LEVEL_SHIFT = 0.13          # the mean absolute difference from the measured number, at most
LEVEL_RANK = 0.83           # the rank correlation with the measured number, at least


# --------------------------------------------------------------------------------- the analysis


def collective_trajectories(centres: np.ndarray, names: Sequence[str], masses: Sequence[float],
                            cation: str, anion: str):
    """The collective coordinates Y_+ and Y_- relative to the centre of mass of the solvent, each
    of shape (frames, 3), with the numbers of cations and anions."""
    centres = np.asarray(centres, float)
    names = np.asarray(list(names))
    masses = np.asarray(masses, float).ravel()
    if centres.ndim != 3 or centres.shape[1] != len(names):
        raise T.TransportError(f"{centres.shape} centres and {len(names)} names")
    is_c, is_a = names == cation, names == anion
    solvent = ~(is_c | is_a)
    if not is_c.any() or not is_a.any():
        raise T.TransportError("the run holds no cation or no anion under the names it gives")
    if not solvent.any():
        raise T.TransportError("the run holds no solvent to be the frame")
    ms = masses[solvent]
    r_solvent = (centres[:, solvent, :] * ms[None, :, None]).sum(axis=1) / ms.sum()
    n_c, n_a = int(is_c.sum()), int(is_a.sum())
    y_c = centres[:, is_c, :].sum(axis=1) - n_c * r_solvent
    y_a = centres[:, is_a, :].sum(axis=1) - n_a * r_solvent
    return y_c, y_a, n_c, n_a


def transference(y_c: np.ndarray, y_a: np.ndarray, dt_ps: float,
                 window: Optional[Sequence[float]] = None, blocks: int = BLOCKS
                 ) -> Dict[str, object]:
    """The transference number of the cation from the collective coordinates, with its error over
    blocks of time origins, and the three slopes it is made of (in the units of
    :func:`cmfqsar.transport.diffusion`, which divides a slope by six).

    The number is nan where the slope of the charge displacement is not above zero.
    """
    win = None if window is None else tuple(window)
    pp = T.diffusion(y_c[:, None, :], dt_ps, window=win, blocks=blocks)
    mm = T.diffusion(y_a[:, None, :], dt_ps, window=win, blocks=blocks)
    cc = T.diffusion((y_c - y_a)[:, None, :], dt_ps, window=win, blocks=blocks)

    def number(a, b, c):
        den = c
        # the cross term <dY+ . d(Y+ - Y-)> = (L++ + L(+-,+-) - L--) / 2
        return float((a + c - b) / (2.0 * den)) if den > 1e-12 * max(abs(a), abs(b), 1e-30) \
            else float("nan")
    t = number(pp["d"], mm["d"], cc["d"])
    per_block = np.array([number(a, b, c) for a, b, c in zip(pp["blocks"], mm["blocks"],
                                                              cc["blocks"])])
    per_block = per_block[np.isfinite(per_block)]
    se = (float(np.std(per_block, ddof=1) / np.sqrt(len(per_block)))
          if len(per_block) > 1 else float("nan"))
    return {"t": t, "se": se, "L_pp": pp["d"], "L_mm": mm["d"], "L_charge": cc["d"],
            "exponent_charge": cc["exponent"], "window_ps": cc["window_ps"],
            "length_ps": cc["length_ps"], "blocks": [float(v) for v in per_block]}


def box_numbers(path: str, cation: str = "LI", anion: str = "ANI") -> Dict[str, object]:
    """The numbers of one stored box: the transference number from the Onsager coefficients, the
    self-diffusion ratio, and the conductivity both ways, as a check of the frame."""
    data = T.read_centres(path)
    dt = data["dt_ps"]
    y_c, y_a, n_c, n_a = collective_trajectories(data["centres"], data["names"],
                                                 data["masses"], cation, anion)
    out = transference(y_c, y_a, dt)
    centres = T.remove_drift(data["centres"], data["masses"])
    names = np.array(data["names"])
    dp = T.diffusion(centres[:, names == cation, :], dt, blocks=BLOCKS)
    dm = T.diffusion(centres[:, names == anion, :], dt, blocks=BLOCKS)
    out["t_self"] = T.transport_number(dp["d"], dm["d"])
    out["d_cation"], out["d_anion"] = float(dp["d"]), float(dm["d"])
    out["pairs"] = n_c
    out["side"] = float(data["side"])
    return out


# ---------------------------------------------------------------------------------- the stages


def _path(name: str) -> str:
    return os.path.join(RD.run_dir(name), "centres.npz")


def series_stage() -> Dict[str, object]:
    out: Dict[str, object] = {"boxes": {}}
    names = [n for v in RD.CONCENTRATION_RUNS.values() for n in v] + list(RD.LONG_RUNS.values())
    for name in names:
        if not os.path.isfile(_path(name)):
            continue
        res = box_numbers(_path(name))
        with open(os.path.join(RD.RESULTS, f"run_{name}.json"), encoding="utf-8") as fh:
            run = json.load(fh)
        res["run"] = name
        res["molarity"] = float(run["molarity"])
        res["measured_t"] = float(run["measured"]["transference"])
        res["sigma_boxes_stage"] = float(run["whole"]["conductivity"]["sigma"])
        # the conductivity from the charge displacement of this analysis, as a check of the frame
        volume = float(res["side"]) ** 3 * 1.0e-30
        scale = T.ELEMENTARY_CHARGE ** 2 / (volume * T.BOLTZMANN * float(run["temperature"]))
        res["sigma_check_ratio"] = float(res["L_charge"] * scale / res["sigma_boxes_stage"])
        out["boxes"][name] = res
        print(f"  {name}: t+ {res['t']:.3f} +/- {res['se']:.3f}, self ratio {res['t_self']:.3f}, "
              f"measured {res['measured_t']:.3f}", flush=True)
    return out


def all62_stage() -> Dict[str, object]:
    out: Dict[str, object] = {"boxes": {}}
    for fid, names in RD.ALL_FORMULATION_RUNS.items():
        for name in names:
            if not os.path.isfile(_path(name)):
                print(f"  {name}: no stored centres", flush=True)
                continue
            res = box_numbers(_path(name))
            res["id"], res["run"] = fid, name
            out["boxes"][name] = res
            print(f"  {name}: t+ {res['t']:.3f} +/- {res['se']:.3f}, self ratio "
                  f"{res['t_self']:.3f}", flush=True)
    return out


def long_stage() -> Dict[str, object]:
    """The boxes of 30 ns of item BT10 and the two boxes of 20 ns beside them. Empty when none of
    the boxes of 30 ns is in the cache."""
    out: Dict[str, object] = {"boxes": {}}
    names = list(RD.TRANSFERENCE_NAMES) + list(RD.LONG_RUNS.values())
    if not any(os.path.isfile(_path(n)) for n in RD.TRANSFERENCE_NAMES):
        print("  none of the boxes of 30 ns is in the cache", flush=True)
        return out
    for name in names:
        if not os.path.isfile(_path(name)):
            continue
        res = box_numbers(_path(name))
        with open(os.path.join(RD.RESULTS, f"run_{name}.json"), encoding="utf-8") as fh:
            run = json.load(fh)
        res["run"] = name
        res["molarity"] = float(run["molarity"])
        res["measured_t"] = float(run["measured"]["transference"])
        out["boxes"][name] = res
        print(f"  {name}: t+ {res['t']:.3f} +/- {res['se']:.3f}, self ratio {res['t_self']:.3f}, "
              f"measured {res['measured_t']:.3f}", flush=True)
    return out


def long_reading(boxes: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    """The reading of the six boxes of 30 ns by the rule in the docstring of this file.

    `boxes` maps a run name to a dictionary with ``t``, ``se``, ``t_self`` and ``measured_t``. The
    outcome is "a", "b" or "c" as in the rule, or "incomplete" when a box of 30 ns is missing or
    fewer than two concentrations have two long starts.
    """
    def ok(b):
        return b is not None and np.isfinite(b["t"])

    six = [boxes.get(n) for n in RD.TRANSFERENCE_NAMES]
    diffs = []
    for key, short in RD.LONG_RUNS.items():
        a, b = boxes.get(short), boxes.get(RD.TRANSFERENCE_RUNS[key])
        if ok(a) and ok(b):
            diffs.append(a["t"] - b["t"])
    if not all(ok(b) for b in six) or len(diffs) < 2:
        return {"outcome": "incomplete", "boxes": sum(1 for b in six if ok(b)), "pairs": len(diffs)}
    t = np.array([b["t"] for b in six])
    measured = np.array([b["measured_t"] for b in six])
    own = np.array([b["t_self"] for b in six])
    median_se = float(np.median([b["se"] for b in six]))
    scatter = float(np.sqrt(np.mean(np.square(diffs)) / 2.0))
    shift = float(np.mean(np.abs(t - measured)))
    rank = float(RD.spearman(t, measured))
    precise = bool(median_se <= LONG_BLOCK_ERROR and scatter <= LONG_START_SCATTER)
    level = bool(shift <= LEVEL_SHIFT and rank >= LEVEL_RANK)
    outcome = "c" if not precise else ("a" if level else "b")
    return {"outcome": outcome, "precise": precise, "level": level, "median_se": median_se,
            "scatter": scatter, "pairs": len(diffs), "shift": shift, "rank": rank,
            "self_shift": float(np.mean(np.abs(own - measured))),
            "self_rank": float(RD.spearman(own, measured)),
            "onsager_minus_self": float(np.mean(t - own))}


def long_lines(boxes: Dict[str, Dict[str, object]]) -> List[str]:
    """The section of the table for the boxes of 30 ns."""
    r = long_reading(boxes)
    out = ["## The boxes of 30 ns", ""]
    w = out.append
    w("| Run | Molarity, mol/L | Transference number from the Onsager coefficients | Self "
      "ratio | Measured |")
    w("|---|---:|---:|---:|---:|")
    for b in sorted(boxes.values(), key=lambda b: (b["molarity"], b["run"])):
        w(f"| {b['run']} | {b['molarity']:.2f} | {b['t']:.3f} +/- {b['se']:.3f} | "
          f"{b['t_self']:.3f} | {b['measured_t']:.3f} |")
    w("")
    if r["outcome"] == "incomplete":
        w(f"* **Not read yet.** {r['boxes']} of the six boxes of 30 ns are in, and "
          f"{r['pairs']} concentrations have two long starts (two are needed).")
        w("")
        return out
    w(f"* **Precision.** The median block error is {r['median_se']:.3f} (at most "
      f"{LONG_BLOCK_ERROR}), and the scatter of one long start is {r['scatter']:.3f} from "
      f"{r['pairs']} pairs (at most {LONG_START_SCATTER}). The number is "
      + ("precise enough." if r["precise"] else "not precise enough."))
    w(f"* **Level.** The mean absolute difference from the measured number is {r['shift']:.3f} "
      f"(at most {LEVEL_SHIFT}), and the rank correlation with it is {r['rank']:+.2f} (at least "
      f"{LEVEL_RANK:+.2f}). The level is " + ("reached." if r["level"] else "not reached."))
    w(f"* **Outcome ({r['outcome']}).** " + {
        "a": "The label is usable for this force field; the 22 mixtures are the next step.",
        "b": "The number is precise and does not reach the measured level, so the item ends for "
             "this force field and no mixture is run.",
        "c": "The number is not precise enough at 30 ns, so the item ends on this machine."}[
        r["outcome"]])
    w(f"* **Described, not judged.** The self ratio is {r['self_shift']:.3f} from the measured "
      f"number on average (rank correlation {r['self_rank']:+.2f}). The Onsager number is "
      f"{r['onsager_minus_self']:+.3f} from the self ratio on average.")
    w("")
    return out


def start_scatter(series: Dict[str, Dict[str, object]]) -> Dict[str, float]:
    """The scatter of one start in t+: the root mean square difference of the two starts of the
    series, divided by the square root of two, over the concentrations that have both."""
    d = []
    for names in RD.CONCENTRATION_RUNS.values():
        a, b = (series.get(n) for n in names)
        if a and b and np.isfinite(a["t"]) and np.isfinite(b["t"]):
            d.append(a["t"] - b["t"])
    if not d:
        return {"scatter": float("nan"), "pairs": 0}
    return {"scatter": float(np.sqrt(np.mean(np.square(d)) / 2.0)), "pairs": len(d)}


def save(name: str, payload: Dict[str, object], base: str = RESULTS) -> None:
    os.makedirs(base, exist_ok=True)
    with open(os.path.join(base, f"{name}.json"), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)


def _read(base: str, name: str) -> Dict[str, object]:
    with open(os.path.join(base, f"{name}.json"), encoding="utf-8") as fh:
        return json.load(fh)


def write_table(results: str = RESULTS) -> str:
    series = _read(results, "series")["boxes"]
    sc = start_scatter(series)
    out: List[str] = ["# Item BT10, a pilot: the transference number from the stored boxes", ""]
    w = out.append
    w("The cation transference number is read from the Onsager coefficients in the frame of the "
      "solvent, from the stored centres of the boxes of item BT9 (1,000 solvent molecules, charges "
      "of the ions multiplied by 0.7, 4 ns unless the name says long). The definition, the window "
      "and the reading are in the docstring of `benchmarks/run_onsager.py`. The error is the "
      "standard error over 5 blocks of time origins. The self ratio is D+ / (D+ + D-).")
    w("")
    w("## The six concentrations of the series")
    w("")
    w("| Run | Molarity, mol/L | Transference number from the Onsager coefficients | Self "
      "ratio | Measured | Exponent of the charge displacement |")
    w("|---|---:|---:|---:|---:|---:|")
    for r in sorted(series.values(), key=lambda r: (r["molarity"], r["run"])):
        w(f"| {r['run']} | {r['molarity']:.2f} | {r['t']:.3f} +/- {r['se']:.3f} | "
          f"{r['t_self']:.3f} | {r['measured_t']:.3f} | {r['exponent_charge']:.2f} |")
    w("")
    short = [r for r in series.values() if "long" not in r["run"]]
    w(f"* **Scatter of one start.** The two starts of {sc['pairs']} concentrations differ by an "
      f"amount that corresponds to {sc['scatter']:.3f} in t+ for one start. The pilot asked for "
      f"at most {USABLE_SCATTER}. This is "
      + ("within that." if sc["scatter"] <= USABLE_SCATTER else "above that."))
    ok = [r for r in short if np.isfinite(r["t"])]
    if ok:
        diff = np.array([r["t"] - r["t_self"] for r in ok])
        w(f"* **Collective against self.** The number from the Onsager coefficients is on average "
          f"{diff.mean():+.3f} from the self ratio (standard deviation {diff.std():.3f}, "
          f"{len(ok)} boxes).")
        meas = np.array([r["measured_t"] for r in ok])
        w(f"* **Against the measured number.** The mean difference from the measured number is "
          f"{np.mean([r['t'] for r in ok] - meas):+.3f} for the Onsager number and "
          f"{np.mean([r['t_self'] for r in ok] - meas):+.3f} for the self ratio.")
    check = [r["sigma_check_ratio"] for r in series.values()]
    w(f"* **Check of the frame.** The conductivity from the charge displacement of this analysis "
      f"is {min(check):.6f} to {max(check):.6f} times that of item BT9, which uses the frame of the "
      "whole box. The number of cations equals that of anions, so the two have to agree.")
    path62 = os.path.join(results, "all62.json")
    if os.path.isfile(path62):
        a = _read(results, "all62")["boxes"]
        t = np.array([r["t"] for r in a.values()])
        s = np.array([r["t_self"] for r in a.values()])
        ok = np.isfinite(t)
        w("")
        w("## The 62 formulations")
        w("")
        w(f"The transference number from the Onsager coefficients runs from {np.nanmin(t):.2f} to "
          f"{np.nanmax(t):.2f} over {int(ok.sum())} boxes (a mean block error of "
          f"{np.nanmean([r['se'] for r in a.values()]):.2f}); the self ratio runs from "
          f"{s.min():.2f} to {s.max():.2f}. Their rank correlation is "
          f"{RD.spearman(t[ok], s[ok]):+.2f}.")
        w("")
        w("| Formulation | Run | Onsager | Block error | Self ratio |")
        w("|---|---|---:|---:|---:|")
        for r in sorted(a.values(), key=lambda r: (r["id"], r["run"])):
            w(f"| {r['id']} | {r['run']} | {r['t']:.3f} | {r['se']:.3f} | {r['t_self']:.3f} |")
        w("")
    path_long = os.path.join(results, "long.json")
    if os.path.isfile(path_long):
        long_boxes = _read(results, "long")["boxes"]
        if long_boxes:
            out.extend(long_lines(long_boxes))
    path = os.path.join(results, "table.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("series", "all62", "long", "report", "all"), default="all")
    ap.add_argument("--results", default=RESULTS)
    args = ap.parse_args(argv)
    stages = ("series", "all62", "long", "report") if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "series":
            save("series", series_stage(), args.results)
        elif stage == "all62":
            save("all62", all62_stage(), args.results)
        elif stage == "long":
            found = long_stage()
            if found["boxes"]:
                save("long", found, args.results)
        else:
            print("the table:", write_table(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

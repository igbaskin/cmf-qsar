#!/usr/bin/env python
"""
The status of every item of the development plan, read from the entries themselves.

The Sequence table of ``docs/development_plan.md`` used to be written by hand and had drifted: 29
items whose own entries recorded a completion date were still listed there as pending, so the
table anyone reads first disagreed with the entries it summarises.  This script reads the entries
and prints the table, so that it can be regenerated instead of maintained.

The convention it relies on is the one every finished entry in the file already uses: an item
records its completion in bold with a date -- "Done 27 October 2026", "Built 27 October 2026",
"measured 1 November 2026".  Two things make a plain search for that unreliable, and both are
handled here:

* the last item of a section is followed by the section's **Order.** paragraph, which names every
  other item's completion date; an item's text therefore stops at the next item *or* at that
  paragraph, whichever comes first.  Without this an untouched item inherits its neighbours' dates
  (EC10, a GUI item nobody has started, came out "finished" that way);
* five entries do not follow the convention, and they are listed in :data:`OVERRIDES` with what
  their own text says.  That list is worth as much as the table: it names the entries a reader
  cannot judge from their first sentence.

Usage::

    python docs/plan_status.py              # the Sequence table, ready to paste
    python docs/plan_status.py items        # every item, one per line
    python docs/plan_status.py open         # only what is not finished
"""
from __future__ import annotations

import io
import os
import re
import sys
from collections import OrderedDict
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN = os.path.join(HERE, "development_plan.md")

ITEM = re.compile(r"\* \*\*([A-Z]{1,3}\d+[a-z]?)\. ")
MONTH = ("(?:January|February|March|April|May|June|July|August|September|October|November|"
         "December)")
#: a completion statement: a verb of finishing and a date, in the same sentence
FINISH = re.compile(r"(?:Done|done|Built|built|Measured|measured|Assessed|assessed)"
                    r"[^.\n]{0,70}?\d{1,2} " + MONTH + r" \d{4}")
#: where an item's own text ends, besides the next item
STOP = re.compile(r"^(?:\*\*Order\.\*\*|#{2,3} |\*\*(?:Small|Medium|Large) )")

#: the entries that do not follow the convention, and what their own text says
OVERRIDES: Dict[str, Tuple[str, str]] = {
    "E11": ("done", "version (i) measured 31 October 2026, versions (ii) to (iv) on "
                    "4 December 2026"),
    "M15": ("done", "both halves measured 7 November 2026: the row length on five series, "
                    "the weighted distance over the columns on three"),
    "PBH1": ("done", "the title records it: done on COMPAS-1x"),
    "PBH2": ("done", "the title records it: replaced by a geometric field and calibrated"),
    "G5": ("partly", "Windows and Linux (Ubuntu 24.04 in WSL2) tested and the faults found repaired on 7 December 2026; the continuous integration repaired again on 23 December 2026 (an f-string that Python 3.10 refuses, a test that needs pybamm) and a test now guards against such f-strings; macOS tested without a window, and its window was not seen"),
    "SP1": ("partly", "half (a), a calculated spectrum as the sample, built and measured "
                      "10 November 2026; of half (b), measured spectra find each other "
                      "(11 November 2026) and, on 131 polymers with a glass transition "
                      "temperature (18 December 2026), the spectrum reaches the element "
                      "counts and adds nothing to a fingerprint"),
    "BT9": ("partly", "the label and its two tests on one electrolyte built and measured "
                      "14 November 2026; gate (a) measured over the range of concentrations "
                      "and not met; the charge factor transfers to 21 other solvent "
                      "compositions in rank and level (20 November 2026); the same holds "
                      "for all 62 formulations (21 November 2026), also with the 18 short boxes "
                      "run again for 20 ns (11 December 2026); one start is noisy by a "
                      "factor of about 1.4; gate (b) holds for the diffusion coefficient as "
                      "read and the composition alone is the better model; gate (c) measured "
                      "(21 November 2026) and not met: the interval holds the capacity under 6 "
                      "of 8 conditions and misses in the cold at 1.5C; the temperature pilot "
                      "(8 December 2026) gives an activation energy of 31.6 kJ/mol against "
                      "18.0 measured, so the gate on it is not met; other factors on the "
                      "charges do not repair it (23 December 2026): 31.0 kJ/mol at 0.6 and "
                      "34.8 at 0.8; a route without simulation "
                      "(20 December 2026): from a measured conductivity and the ratio of a "
                      "similar electrolyte the coefficient is within 0.79 to 1.26 of the "
                      "measured one at 298 K on two electrolytes, and fails at 263 K; a model "
                      "of the conductivity on CALiSol-23 (21 December 2026) is not precise "
                      "enough to replace a measured conductivity (a factor 1.37 for a new "
                      "composition, 1.6 for a new solvent; fields equal counts); a small box "
                      "on the potential UMA (22 December 2026) is 3,300 times slower than "
                      "the force field, and its energy test of the charge factor is not "
                      "readable (the factor of equal ion-pair energy is 0.62, interval 0.53 "
                      "to 0.75)"),
    "BT13": ("partly", "part (a) measured (22 November 2026) and gate (a) not met: on the "
                       "potentials of 2,106 reductions and 2,486 oxidations from the LIBE set, "
                       "with whole families held out the fields are behind the orbital energy "
                       "by 0.03 V (reduction) and 0.07 V (oxidation); with whole formulae held "
                       "out they are ahead by 0.07 V for reduction and tied for oxidation; the "
                       "fields added to the orbital energy gain 0.05 to 0.19 V in every "
                       "reading; the split of the prediction over the atoms names the atom "
                       "with the most spin of the radical ion in 36 % (reduction) and 51 % "
                       "(oxidation) of the species against 17 % for a random atom, and is "
                       "not better than the largest Fukui function; the other two free-energy "
                       "columns change no verdict; the fields of species with lithium beat "
                       "those of the free molecule for reduction (+0.145 V) and not for "
                       "oxidation, so that gate is not met; the check against measured onsets, "
                       "read from 12 papers (8 and 9 December 2026), is not decided: 4 "
                       "single-species values for reduction and 5 for oxidation against the 6 "
                       "that the rules ask for, and they differ by less than the scatter "
                       "between solvents and laboratories; part (b), the hops of the "
                       "crystal phases of the film, measured 5 December 2026 and inside the "
                       "domain of the hop model; the tolerance stage measured 6 December 2026 "
                       "(gate met): a film barrier must be known to 6 to 16 meV and the "
                       "potential of the film reaction to 10 to 95 mV, against model errors "
                       "of 0.212 eV and 0.390 V, so neither part ends at its check; single-species "
                       "onsets of FEC (reduction) and of VC, FEC or FSI- (oxidation) are missing"),
    "BT10": ("partly", "a free pilot on the stored boxes of BT9 (21 November 2026): one start "
                       "of 4 ns scatters by 0.136 in the number, so a label needs about 30 ns "
                       "per box, and the simulated number does not fall with the concentration "
                       "as the measured one does; the six boxes of 30 ns (12 December 2026) end "
                       "at outcome (c) of the rule fixed first: the median block error is 0.106 "
                       "and the scatter of one start 0.081, both above 0.05, so 30 ns are not "
                       "enough on this machine"),
    "BT11": ("partly", "a free pilot on the stored boxes of BT9 (21 November 2026) shows a "
                       "reproducible trend of the factor with the concentration and not the "
                       "measured level; the closed box, corrected on 11 December 2026, does not "
                       "close the gap (0.49 of the measured factor from 1.1 mol/L upward), so "
                       "the item ends for the charge factor of 0.7 and the large boxes of the "
                       "plan are not started"),
    "MC3": ("partly", "the series built from ChEMBL and measured 13 November 2026: the "
                      "handedness channels name the better enantiomer more often than chance "
                      "and read it at the stereocentre, but they do not improve the potency "
                      "itself; the size of the difference, measured 10 December 2026, is not "
                      "predicted for a new series: a pair as one sample gives 0.754 log units "
                      "against 0.765 for predicting zero and the interval of that margin holds "
                      "zero, while with whole pairs held out instead of whole scaffolds it gives "
                      "0.720 and the interval is clear, so the size is read inside a series; "
                      "conformer ensembles, measured 22 December 2026, do not add for a new "
                      "scaffold, and no handedness block (centres at the stereocentres, shape, "
                      "both) improves the potency itself with five sets of folds, also when the "
                      "share of the kernel carried by the block is chosen inside the training "
                      "part among 0, 0.1, 0.25 and 0.5 (22 December 2026): the model drops the "
                      "block in about half of the folds and every interval holds zero, so no "
                      "size of block is left untried"),
    "SP4": ("partly", "built 12 November 2026 and measured on fluorescence maps and on "
                      "simulated peak lists; measured on tomato 2D NMR maps 18 December 2026 "
                      "(matches PLS-DA, no gain visible); the markers of the papers against "
                      "the co-map are left"),
    "SP5": ("partly", "built and measured 12 November 2026 on the two sets, whose "
                      "instruments do not differ in resolution; the claim about resolution "
                      "holds on a simulated target; on a real pair (butter, 18 December "
                      "2026) the standards-free route matches PDS and the width matching "
                      "hurts; 8 standards choosing the fraction of the width: by the "
                      "error on the standards it helps on a second set of splits (52 % "
                      "of the cells with 8, 70 % with 16; half asked; the gain levels off "
                      "from 16 to 48 standards), by the cosine it hurts; the cost of the "
                      "centring follows a formula in the number of target samples and the "
                      "glass standards of the corn set do not help (22 December 2026)"),
    "SP6": ("partly", "half (a), synthesised mixtures, built and measured 11 November 2026; "
                      "half (b), measured mixtures: on the tablet set (22 December 2026) a "
                      "Gaussian layer is 3.4 and 4.3 % below PLS on the two instruments and "
                      "the gate is met, but the layer adds nothing clear to the linear "
                      "kernel; a set with every composition known is still missing"),
    "NT12": ("done", "all three sets measured: the MOF uptake set is item NT10, the "
                     "metal-cluster energies 5 December 2026 (2,963 DFT clusters of six "
                     "metals), and the nanotube set 10 December 2026 (437 measured optical "
                     "transitions of 187 species; the field adds +0.010 to p divided by the "
                     "diameter, and nothing to p and the diameter given apart)"),
}

#: the section every item prefix belongs to, in the order the table lists them
SECTIONS = OrderedDict([
    ("A", "A. The platform"), ("B", "B. Scale and speed"), ("C", "C. The alignment problem"),
    ("D", "D. Fields and kernels"), ("E", "E. Learning"), ("F", "F. Interpretation"),
    ("G", "G. The application and the tool"),
    ("M", "H. Materials and periodicity"), ("NT", "H. Nanotechnology"),
    ("EC", "H. Electrochemistry"), ("BT", "H. Battery science"),
    ("LP", "H. Local properties"), ("SC", "H. Supramolecular and host-guest"),
    ("PBH", "H. Physical organic"), ("ND", "H. Deep learning"),
    ("MS", "H. Multiscale modelling"),
    ("SP", "H. Spectroscopy"),
    ("PP", "H. Protein physics"),
    ("PL", "H. Polymers"),
    ("MC", "I. Medicinal chemistry"),
])
#: prefixes that belong to a section listed under another prefix
ALIASES = {"PO": "PBH"}       # PO1, the catalyst series, is in the physical organic chemistry section


def statuses(path: str = PLAN) -> "OrderedDict[str, str]":
    """Every item of the plan, in file order, with "done", "partly" or "open"."""
    lines = io.open(path, encoding="utf-8").read().splitlines()
    starts = [(i, m.group(1)) for i, line in enumerate(lines) for m in [ITEM.match(line)] if m]
    out: "OrderedDict[str, str]" = OrderedDict()
    for k, (i, name) in enumerate(starts):
        end = starts[k + 1][0] if k + 1 < len(starts) else len(lines)
        for j in range(i + 1, end):
            if STOP.match(lines[j]):
                end = j
                break
        body = " ".join(line.strip() for line in lines[i:end])
        out[name] = "done" if FINISH.search(body) else "open"
        if name in OVERRIDES:
            out[name] = OVERRIDES[name][0]
    return out


def _sort_key(name: str):
    m = re.match(r"[A-Z]{1,3}(\d+)([a-z]?)", name)
    return (int(m.group(1)), m.group(2))


def table(status: "OrderedDict[str, str]") -> List[str]:
    groups: "OrderedDict[str, List[str]]" = OrderedDict((k, []) for k in SECTIONS)
    for name in status:
        key = re.match(r"([A-Z]{1,3})", name).group(1)
        key = ALIASES.get(key, key)
        if key not in groups:
            raise SystemExit(f"{name} belongs to no section listed in SECTIONS")
        groups[key].append(name)
    rows = ["| Part | Items | Finished | Not finished |", "|---|---|---|---|"]
    for key, label in SECTIONS.items():
        names = sorted(groups[key], key=_sort_key)
        open_names = [n for n in names if status[n] != "done"]
        left = [n + (" (partly)" if status[n] == "partly" else "") for n in open_names]
        # a whole part with nothing finished is written as a run, which is what a reader needs:
        # "ND1 to ND13" says more than sixteen names in a row
        if open_names == names and len(names) > 3:
            left = [f"{names[0]} to {names[-1]}"]
        rows.append(f"| {label} | {len(names)} | {len(names) - len(open_names)} | "
                    f"{', '.join(left) if left else '--'} |")
    done = sum(1 for v in status.values() if v == "done")
    partly = sum(1 for v in status.values() if v == "partly")
    rows += ["", f"**{len(status)} items: {done} finished, {partly} partly, "
                 f"{len(status) - done - partly} open.**"]
    return rows


def main(argv=None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    status = statuses()
    what = argv[0] if argv else "table"
    if what == "table":
        print("\n".join(table(status)))
        print("\noverrides used, with what the entry says:")
        for name, (state, why) in OVERRIDES.items():
            print(f"  {name}: {state} -- {why}")
        return
    for name, state in status.items():
        if what == "open" and state == "done":
            continue
        print(f"{name:<6} {state}")


if __name__ == "__main__":
    main()

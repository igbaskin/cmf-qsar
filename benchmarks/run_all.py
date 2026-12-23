#!/usr/bin/env python
"""
One entry point for the benchmarks: what there is, rebuild every table, record what it rests on.

Every benchmark script under ``benchmarks/`` keeps its measurements as JSON under
``benchmarks/results/<name>/`` and can rebuild its Markdown table from them.  This script knows
them all and does four things:

    python benchmarks/run_all.py                 # --list: every benchmark, its inputs and its state
    python benchmarks/run_all.py --tables        # rebuild every table.md from the result files,
                                                 # and splice the tables the documents carry
    python benchmarks/run_all.py --manifest      # benchmarks/manifest.json: versions,
                                                 # platform, commit, and the hash of every data
                                                 # file and result file
    python benchmarks/run_all.py --check         # --tables, then fail if any table or document
                                                 # differs from what is committed, or any data
                                                 # file differs from the manifest
                                                 #   --against-commit  compare every table with
                                                 #                 the committed one, not with
                                                 #                 the file on disk
    python benchmarks/run_all.py --compute NAME [NAME ...] | all   [--data-root D] [--cif-root C] [--orca]
                                                 #   --fresh       measure again instead of
                                                 #                 reusing the files on disk
                                                 #   --no-rebuild  leave the tables and the
                                                 #                 manifest for --check
    python benchmarks/run_all.py --reproduce GROUP   # one group of the reproduction run:
                                                 # --compute with both of those options

``--compute`` runs the scripts themselves, in the order listed, each as a subprocess.  Several
need what is not in the repository: the Sutherland MOL2 originals (``--data-root``), the data of
the 2015 CIF paper (``--cif-root``), or an ORCA installation for the quantum stages (``--orca``
says it is there).  A benchmark whose inputs are missing is skipped with a line that says so; the
tables are rebuilt afterwards from whatever results exist.  The kernels every script computes
are cached by ``kernel_cache.py``, so a second run of a script that builds a set another already
built pays nothing for the kernels.  A script that exits with an error makes ``--compute``
fail when it has run the rest, so a measurement that could not be made is not mistaken for a
measurement that did not move.

**A reproduction run** asks whether the committed tables are what the scripts give on another
machine, and it needs two options that an ordinary run does not.  Most scripts keep the
result files they find and recompute only what is missing, so in a clone that carries the
results they recompute almost nothing: ``--fresh`` passes ``--force`` to every script that
has the option, and names the scripts that recompute everything anyway.  ``--compute``
rebuilds the tables and rewrites the manifest when it finishes, so a ``--check`` after it
compares the tables with files the same command has just written: ``--no-rebuild`` leaves
both as they are, and then ``--check`` is the comparison the reproduction run asks for.  It
reports, for every table that differs, how many of its numbers moved and the largest
difference, because a table whose timings moved and a table whose q2 moved are not the same
finding.  ``--reproduce GROUP`` is that run for one group of
``reproduce_groups()`` below, and ``.github/workflows/reproduce.yml`` is every group on a
machine that is not the author's.  A red job there is the finding, not a fault of the run.

``--check --against-commit`` is the third option such a run needs, and the run of 7 November
2026 showed why.  Most scripts write their own ``results/<name>/table.md`` while they measure,
so by the time the check reads that file it is already the new table: the comparison is then
the new numbers against themselves and cannot fail.  ``--against-commit`` compares every table
with the one the repository carries -- what a reader of the repository has -- and walks
``benchmarks/results`` as well, so that a table no ``report`` rebuilds is also compared.  In
that run 30 of the 66 tables moved and the comparison against the files on disk named six.
Newlines are counted as equal in all of these comparisons: the same table written on Windows
and on Linux is the same table.

The tables in the documents.  ``docs/benchmark.md`` carries two tables between markers
(``<!-- TABLE -->`` and ``<!-- CIF-TABLE -->``) that are the Sutherland and CIF result tables
verbatim, and the README carries the two-endpoint table between ``<!-- MULTITASK-TABLE -->``;
``--tables`` rewrites those three in place.  The other result tables of the README are written
by hand from the result files named in the registry below, and ``--list`` says which; the
manifest records the hashes of those files, so that a changed result is told apart from a
changed sentence.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
MANIFEST = os.path.join(HERE, "manifest.json")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

PACKAGES = ("cmfqsar", "numpy", "scipy", "scikit-learn", "scikit-image", "rdkit", "joblib",
            "PySide6", "pyqtgraph", "PyOpenGL", "reportlab", "matplotlib", "pytest")


@dataclass
class Benchmark:
    name: str
    what: str
    script: str                                  # file under benchmarks/
    results: str                                 # folder under benchmarks/results/
    compute: List[List[str]] = field(default_factory=list)   # argument lists, run in order
    needs: Optional[str] = None                  # "data-root" | "orca" | "xtb" | "openmm" | "flowmol" | ...
                                                 # | "pybamm" (not in requirements-lock.txt)
                                                 # | "vasp" (VASP and ORCA grids in the cache)
                                                 # | "features" (field features that other
                                                 # benchmarks keep in benchmarks/cache)
                                                 # | "uma" (the UMA potential in the WSL
                                                 # environment of examples/corrosion_fe110,
                                                 # with a GPU)
                                                 # | None: a file or a program the machine
                                                 # may not have
    minutes: str = "?"                           # what a full run costs on the author's machine
    report: Optional[Callable[[], None]] = None  # rebuilds results/<name>/table.md
    tables: List[str] = field(default_factory=list)          # files --tables writes
    readme: List[str] = field(default_factory=list)          # README sections written by hand from it
    prepare: List[str] = field(default_factory=list)         # the command that fetches or builds
    # the input the script reads, as a command line under benchmarks/.  It is not run by
    # --compute: it needs the network or hours, and its result is kept in the repository.


def _mod(name):
    return importlib.import_module(name)


def _write_table(name, text):
    """Write `text` as `table.md` of the results folder `name`.

    For a script whose `report` returns the text of its table and leaves the writing to its
    `main`.  The line break at the end is the one that the script's `main` adds.
    """
    with open(_r(os.path.join(name, "table.md")), "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _shown(path):
    """`path` relative to the repository, for a message.  A path on another drive (Windows)
    has no relative form and is given as it is."""
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return path


def _report(b):
    """Call the report of benchmark `b` and make sure that it wrote every table of `b.tables`.

    Each table is moved aside before the call.  If the report leaves no file in its place, the
    table is put back and an error is raised.  Without this, a report that only returns its
    text would leave the committed table in place, and ``--check`` would compare the table
    with itself and pass.
    """
    aside = {_r(t): _r(t) + ".before" for t in b.tables if os.path.exists(_r(t))}
    for path, kept in aside.items():
        os.replace(path, kept)
    missing = []
    try:
        b.report()
    finally:
        for path, kept in aside.items():
            if os.path.exists(path):
                os.remove(kept)
            else:                          # nothing was written: the table is put back
                os.replace(kept, path)
                missing.append(path)
    if missing:
        raise RuntimeError(
            f"the report of benchmark '{b.name}' did not write "
            + ", ".join(_shown(m) for m in missing)
            + ". The table cannot be compared with its result files. The report has to write "
              "the table; returning its text is not enough.")


def _r(path):
    return os.path.join(RESULTS, path)


# A reproduction run (item 0 of docs/publication_plan.md, step 7 of
# docs/release_checklist.md) measures benchmarks again on a machine that is not the author's
# and compares the tables rebuilt from the new result files with the tables the repository
# carries.  Which benchmarks it can measure is a rule of two parts, and the split into groups
# follows from it, because a list of sixty names written by hand drifts: the four groups this
# replaces had lost the seven benchmarks added to the registry after they were written, and
# nothing said so.
REPRODUCE_MINUTES = 30        # the longest a benchmark may register and still join the run
REPRODUCE_N_GROUPS = 10       # so that a group fits twice over in the time a job is given
REPRODUCE_ALSO = ("hops",)    # longer than the rule allows, and in the run for a reason:
                              # the barriers of a lithium hop are the one measurement this
                              # program has compared with published numbers on the same
                              # labels, its 135 minutes still fit a group, and it was in the
                              # run before the rule was written down


def reproducible() -> List[Benchmark]:
    """The benchmarks a reproduction run can measure.

    Two conditions, and a benchmark that fails either is left out with its reason in step 7 of
    ``docs/release_checklist.md``: it must register ``REPRODUCE_MINUTES`` or less, because a
    runner stops a job after six hours, and it must need no file or program the machine may
    not have (``needs``).  A benchmark whose time is not recorded is left out too: a group
    cannot be planned around an unknown.  ``REPRODUCE_ALSO`` names the exceptions to the first
    condition, which the comment on it gives the reason for; the second condition has none.
    """
    out = []
    for b in registry():
        if b.needs is not None:
            continue
        if b.name in REPRODUCE_ALSO:
            out.append(b)
            continue
        try:
            if float(b.minutes) <= REPRODUCE_MINUTES:
                out.append(b)
        except ValueError:
            continue
    return out


def reproduce_groups() -> Dict[int, List[str]]:
    """Those benchmarks in ``REPRODUCE_N_GROUPS`` groups of about the same length.

    The longest benchmark goes into the shortest group so far, which keeps the groups within a
    few minutes of each other.  The order is fixed (minutes, then name), so the same registry
    always gives the same groups.
    """
    groups: Dict[int, List[str]] = {g: [] for g in range(1, REPRODUCE_N_GROUPS + 1)}
    load = {g: 0.0 for g in groups}
    for b in sorted(reproducible(), key=lambda b: (-float(b.minutes), b.name)):
        g = min(load, key=lambda k: (load[k], k))
        groups[g].append(b.name)
        load[g] += float(b.minutes)
    return {g: sorted(names) for g, names in groups.items()}


def reproduce_group(key) -> List[str]:
    """The benchmarks of one group of the reproduction run."""
    groups = reproduce_groups()
    try:
        g = int(key)
    except (TypeError, ValueError):
        g = None
    if g not in groups:
        raise SystemExit("--reproduce takes a group number: "
                         + ", ".join(f"{k} ({len(v)} benchmarks)"
                                     for k, v in sorted(groups.items())))
    return groups[g]


def group_minutes(key) -> float:
    """The minutes the registry records for one group."""
    minutes = {b.name: b.minutes for b in registry()}
    return sum(float(minutes[name]) for name in reproduce_group(key))


def registry() -> List[Benchmark]:
    return [
        Benchmark("sutherland", "Table 2 of the 2013 paper on the eight Sutherland sets, and the "
                  "continuous-indicator-field models of the 2015 paper",
                  "run_sutherland.py", "",
                  compute=[["--data-root", "{data-root}"], ["--cif-root", "{cif-root}"]],
                  needs="data-root", minutes="60",
                  report=lambda: (_mod("run_sutherland").report(_r("table.md")),
                                  _mod("run_sutherland").report_cif(_r("cif/table.md"))),
                  tables=["table.md", "cif/table.md"],
                  readme=["docs/benchmark.md (first and second part, spliced)"]),
        Benchmark("alignment", "a curated alignment against an automatic one, nine targets",
                  "run_alignment.py", "alignment", compute=[[]], minutes="15",
                  report=lambda: _mod("run_alignment").report(_r("alignment/table.md")),
                  tables=["alignment/table.md"],
                  readme=["Topomer fields: the same measurement where the alignment is automatic"]),
        Benchmark("cyclodextrin", "the three kernels where no frame exists: cyclodextrin guest "
                  "sets, neutral and at pH 7",
                  "run_cyclodextrin.py", "cyclodextrin", compute=[[]], minutes="20",
                  report=lambda: _mod("run_cyclodextrin").report(_r("cyclodextrin/table.md")),
                  tables=["cyclodextrin/table.md"]),
        Benchmark("hostguest", "guests of synthetic cavity hosts (plan item SC4): 87 guests of "
                  "eight hosts (octa acids, TEETOA, cucurbit[8]uril, a cucurbituril-like clip, "
                  "WP6) from the SAMPL6 to SAMPL9 answer sheets, all hosts in one model with the "
                  "host level removed, the five fields against the water probe, the heavy-atom "
                  "count and atom-type counts, one guest held out at a time",
                  "run_hostguest.py", "hostguest", compute=[[]], minutes="1",
                  report=lambda: _mod("run_hostguest").write_table(),
                  tables=["hostguest/table.md"]),
        Benchmark("mofuptake", "methane uptake of metal-organic frameworks (plan item NT10): 2,500 "
                  "of the 5,896 frameworks of a published simulated-uptake set read from CIF "
                  "with the M7 tools, six geometry numbers against the periodic fields, "
                  "methane in the pores, element fractions and framework atom types, folds that "
                  "hold out whole families of frameworks",
                  "run_mofuptake.py", "mofuptake", compute=[[]], needs="features",
                  prepare=["prepare_mofuptake.py --fetch --table --features"],
                  # measured: 12.4 minutes for the folds. The descriptors take 14 more
                  # (prepare_mofuptake.py --features, ten processes); the archive is 23 MB
                  minutes="13",
                  report=lambda: _mod("run_mofuptake").report(),
                  tables=["mofuptake/table.md"]),
        Benchmark("mof_reference",
                  "the cheap references of the methane-uptake benchmark (a linear regression on "
                  "the mass density and on the six geometry numbers) and the field windows "
                  "widened from 0.25-1 A to 0.125-4 A, with whole families held out (tutorial "
                  "34); it reads the descriptors that mofuptake leaves in the cache",
                  "run_mof_reference.py", "mof_reference", compute=[[]], needs="features",
                  prepare=["prepare_mofuptake.py --fetch --table --features",
                           "run_mof_reference.py --rows"],
                  # measured: 20.4 minutes for the folds; --rows takes 31 more with four
                  # processes (each can need 1.7 GB)
                  minutes="20",
                  report=lambda: _mod("run_mof_reference").report(),
                  tables=["mof_reference/table.md"]),
        Benchmark("clusters", "DFT energies of metal clusters (plan item NT12): 2,963 clusters of six "
                  "metals with 3 to 55 atoms from the Quantum Cluster Database, counts of "
                  "neighbours and shape numbers against the periodic fields of an open cluster, "
                  "energy per atom and energy above the lowest cluster of the same size, "
                  "folds that hold out whole sizes",
                  "run_clusters.py", "clusters", compute=[[]], needs="features",
                  prepare=["prepare_clusters.py --fetch --table --features"],
                  # measured: 63 minutes for the folds in the last run, which also holds the check
                  # with random folds; the first run took 22 minutes without that check, so the
                  # machine was about three times slower in the last one. The descriptors take
                  # 3 seconds. The archive of 103 MB cannot be fetched by a script (the site
                  # answers with a 403 page): it is downloaded by hand into benchmarks/cache/nt12
                  minutes="63",
                  report=lambda: _mod("run_clusters").report(),
                  tables=["clusters/table.md"]),
        Benchmark("nanotube_gaps",
                  "measured optical transitions of carbon nanotubes (plan item NT12): 437 "
                  "energies of 187 species from the atlas of carbon nanotube optical "
                  "transitions, the transition index and the diameter against the periodic "
                  "fields of the tube, folds that hold out whole tubes",
                  "run_nanotube_gaps.py", "nanotube_gaps", compute=[[]],
                  prepare=["prepare_nanotube_gaps.py --fetch --table"],
                  # measured: 7 minutes from an empty cache, 5 of them the channels of the
                  # 187 tubes (437,428 atoms) on eight processes; the folds take 85 seconds.
                  # --prepare downloads two supplementary PDF files of 1.3 MB in all and reads
                  # the table out of them; examples/nanotube_gaps/transitions.csv is in the
                  # repository, so a plain run needs no download.
                  minutes="7",
                  report=lambda: _mod("run_nanotube_gaps").report(),
                  tables=["nanotube_gaps/table.md"]),
        Benchmark("topomer", "aligned CMF against topomer CMF on the Sutherland sets",
                  "run_topomer.py", "topomer", compute=[[]], minutes="20",
                  report=lambda: _mod("run_topomer").report(
                      _r("topomer/table.md"), results=_r("topomer"), title="on the Sutherland sets"),
                  tables=["topomer/table.md"], readme=["Topomer fields"]),
        Benchmark("topomer_mittal", "the same on the Mittal sets", "run_topomer.py",
                  "topomer_mittal", compute=[["--mittal"]], minutes="90",
                  report=lambda: _mod("run_topomer").report(
                      _r("topomer_mittal/table.md"), results=_r("topomer_mittal"),
                      title="on the Mittal sets, whose alignments are automatic"),
                  tables=["topomer_mittal/table.md"], readme=["Topomer fields"]),
        Benchmark("corrosion", "frames, fields and baselines on the corrosion-inhibitor series",
                  "run_corrosion.py", "corrosion", compute=[[]], minutes="30",
                  report=lambda: _mod("run_corrosion").report(
                      _r("corrosion/table.md"), results=_r("corrosion"),
                      title="on the corrosion-inhibitor series"),
                  tables=["corrosion/table.md"], readme=["Heterogeneous series"]),
        Benchmark("corrosion_hcl", "the same, protonated for 1 M HCl", "run_corrosion.py",
                  "corrosion_hcl", compute=[["--hcl"]], minutes="30",
                  report=lambda: _mod("run_corrosion").report(
                      _r("corrosion_hcl/table.md"), results=_r("corrosion_hcl"),
                      title="on the corrosion-inhibitor series, protonated for 1 M HCl"),
                  tables=["corrosion_hcl/table.md"]),
        Benchmark("corrosion_qm", "quantum-chemical fields and descriptors on four corrosion series",
                  "run_corrosion_qm.py", "corrosion_qm", compute=[[]], needs="orca", minutes="300",
                  report=lambda: _mod("run_corrosion_qm").report(
                      _r("corrosion_qm"), _r("corrosion_qm/table.md")),
                  tables=["corrosion_qm/table.md"]),
        Benchmark("cdft_kernels", "conceptual-DFT fields on a grid, fitted and condensed",
                  "run_cdft_kernels.py", "cdft_kernels", compute=[[]], needs="orca", minutes="15",
                  report=lambda: _mod("run_cdft_kernels").report(_r("cdft_kernels")),
                  tables=["cdft_kernels/table.md"]),
        Benchmark("hammett", "a field-based Hammett equation, several charge models and ensembles",
                  "run_hammett.py", "hammett",
                  # One command per stored summary file, and no two of them write the same file.
                  compute=[[],
                           ["--sdf", "examples/hammett/hammett_qm_sym.sdf",
                            "--charges-prop", "q_hirshfeld"],
                           ["--sdf", "examples/hammett/hammett_ens.sdf"],
                           ["--sdf", "examples/hammett/hammett_ens.sdf", "--weighting", "boltzmann"],
                           ["--sdf", "examples/hammett/hammett_ens_qm.sdf",
                            "--charges-prop", "q_hirshfeld"],
                           ["--sdf", "examples/hammett/hammett_ens_qm.sdf",
                            "--charges-prop", "q_hirshfeld", "--weighting", "boltzmann"]],
                  minutes="8",
                  report=lambda: _mod("run_hammett").report(_r("hammett")),
                  tables=["hammett/table.md"],
                  readme=["A field-based Hammett equation (two tables)"]),
        Benchmark("denmark",
                  "a kinetic selectivity as the activity: 43 chiral phosphoric acids on 25 "
                  "substrate combinations, the frame measured against the invariant kernel",
                  "run_denmark.py", "denmark", compute=[[]], minutes="7",
                  report=lambda: _mod("run_denmark").write_table(
                      _load(_r("denmark/summary.json")), _r("denmark/table.md")),
                  tables=["denmark/table.md"],
                  readme=["A kinetic selectivity as the activity (two tables)"]),
        Benchmark("buchwald",
                  "a reaction yield as the activity: 3,955 Buchwald-Hartwig couplings, the aryl "
                  "halide and the isoxazole additive in the frames of their reacting bonds, "
                  "against fingerprints, descriptors, names, the invariant kernel and a "
                  "Gaussian layer on both field kernels, and against the names of the parts "
                  "of the aryl halide, also with each arene held out",
                  "run_buchwald.py", "buchwald", compute=[[], ["--parts"]], minutes="445",
                  report=lambda: _mod("run_buchwald").main(["--report"]),
                  tables=["buchwald/table.md"],
                  readme=["A reaction yield as the activity (two tables)"]),
        Benchmark("nonlinearity", "the molecule-dependent co-field of the Gaussian layer: its "
                  "spread and the non-linearity index on the Hammett set",
                  "run_nonlinearity.py", "nonlinearity", compute=[[]], minutes="3",
                  report=lambda: _mod("run_nonlinearity").report(_r("nonlinearity")),
                  tables=["nonlinearity/table.md"]),
        Benchmark("interactions", "second derivatives of the Gaussian layer on para-disubstituted "
                  "benzenes with a known pair term: is the pair-interaction field on the pair",
                  "run_interactions.py", "interactions", compute=[[]], minutes="5",
                  report=lambda: _mod("run_interactions").report(_r("interactions")),
                  tables=["interactions/table.md"]),
        Benchmark("am_eu", "the Am/Eu separation set: classic, indicator and quantum fields",
                  "run_am_eu.py", "am_eu",
                  compute=[["--stage", "fields"], ["--stage", "orca"], ["--stage", "quantum"],
                           ["--stage", "cdft"]],
                  needs="orca", minutes="180",
                  report=lambda: _mod("run_am_eu").report(_r("am_eu/am_eu.json")),
                  tables=["am_eu/table.md"]),
        Benchmark("evidence", "can the marginal likelihood choose alpha and lambda",
                  "run_evidence.py", "evidence", compute=[[]],
                  minutes="10",
                  report=lambda: _mod("run_evidence").report(_r("evidence")),
                  tables=["evidence/table.md"]),
        Benchmark("query", "is the co-field pharmacophore a usable screening query",
                  "run_query.py", "query", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_query").report(_r("query")),
                  tables=["query/table.md"]),
        Benchmark("pharmfields", "six pharmacophore features against the Sybyl indicators",
                  "run_pharmfields.py", "pharmfields", compute=[[]],
                  minutes="45",
                  report=lambda: _mod("run_pharmfields").report(_r("pharmfields")),
                  tables=["pharmfields/table.md"]),
        Benchmark("pharmfields_mittal",
                  "the same six features on the 38 Mittal sets, 15 of them small",
                  "run_pharmfields.py", "pharmfields_mittal", compute=[["--mittal"]],
                  minutes="40",
                  report=lambda: _mod("run_pharmfields").report(_r("pharmfields_mittal")),
                  tables=["pharmfields_mittal/table.md"]),
        Benchmark("host_pocket",
                  "does complementarity with a cyclodextrin cavity predict the constant",
                  "run_host_pocket.py", "host_pocket", compute=[[]],
                  minutes="170",
                  report=lambda: _write_table(
                      "host_pocket", _mod("run_host_pocket").report(_r("host_pocket"))),
                  tables=["host_pocket/table.md"]),
        Benchmark("frameworks",
                  "rigid porous hosts as pockets: each cyclodextrin alone in a periodic box "
                  "against the finite host, every guest scored and a tenth of them docked, "
                  "and the pores of three IZA zeolites against their published sizes "
                  "(plan item M7; the zeolite files are fetched from the IZA site)",
                  "run_frameworks.py", "frameworks",
                  compute=[["--stage", "limit"], ["--stage", "zeolites"]],
                  prepare=["run_frameworks.py --stage fetch"],
                  minutes="17",
                  report=lambda: _mod("run_frameworks").report(),
                  tables=["frameworks/table.md"]),
        Benchmark("guest_design",
                  "does a model with no frame name the group worth making next",
                  "run_guest_design.py", "guest_design", compute=[[]],
                  minutes="5",
                  report=lambda: _write_table(
                      "guest_design", _mod("run_guest_design").report(_r("guest_design"))),
                  tables=["guest_design/table.md"]),
        Benchmark("two_endpoints",
                  "two cyclodextrin cavities in one model, and the selectivity between them",
                  "run_two_endpoints.py", "two_endpoints",
                  compute=[[], ["--pair", "beta", "gamma"], ["--pair", "alpha", "gamma"]],
                  minutes="5",
                  report=lambda: _write_table(
                      "two_endpoints", _mod("run_two_endpoints").report(_r("two_endpoints"))),
                  tables=["two_endpoints/table.md"]),
        Benchmark("selectivity",
                  "the AMPA / glycine-NMDA set of the 2003 selectivity-fields paper: the "
                  "difference of two affinities modelled directly, as a difference of models, "
                  "and as a two-task fit",
                  "run_selectivity.py", "selectivity", compute=[[]], minutes="1",
                  report=lambda: _write_table(
                      "selectivity", _mod("run_selectivity").report(_r("selectivity"))),
                  tables=["selectivity/table.md"],
                  readme=["Several endpoints on one kernel: the selectivity co-field"]),
        Benchmark("guest_atoms",
                  "does an alignment-free model name the group that enters the cavity",
                  "run_guest_atoms.py", "guest_atoms", compute=[[]],
                  minutes="5",
                  report=lambda: _write_table(
                      "guest_atoms", _mod("run_guest_atoms").report(_r("guest_atoms"))),
                  tables=["guest_atoms/table.md"]),
        Benchmark("guest_cheap",
                  "what a model of guests adds to size, descriptors and nearest neighbours",
                  "run_guest_cheap.py", "guest_cheap", compute=[[]],
                  minutes="16",
                  report=lambda: _mod("run_guest_cheap").report(),
                  tables=["guest_cheap/table.md"]),
        Benchmark("local",
                  "does the field around an atom predict a shift or an acidity of that atom, "
                  "and does it beat a HOSE-code lookup",
                  "run_local.py", "local", compute=[[]],
                  minutes="110",
                  report=lambda: _mod("run_local").write_table(_r("local")),
                  tables=["local/table.md"]),
        Benchmark("local_cofield",
                  "a co-field around one atom: does it sit where substituent effects do",
                  "run_local_cofield.py", "local_cofield", compute=[[]],
                  minutes="15",
                  report=lambda: _mod("run_local_cofield").write_table(_r("local_cofield")),
                  tables=["local_cofield/table.md"]),
        Benchmark("local_scale",
                  "how far the local kernel goes: the primal route, a learning curve, landmarks",
                  "run_local_scale.py", "local_scale", compute=[[]],
                  needs="data-root", minutes="20",
                  report=lambda: _mod("run_local_scale").write_table(_r("local_scale")),
                  tables=["local_scale/table.md"]),
        Benchmark("soap_gate",
                  "is the angular term what the local kernel lacks: SOAP as the gate",
                  "run_soap_gate.py", "soap_gate", compute=[[]],
                  minutes="35",
                  report=lambda: _mod("run_soap_gate").write_table(_r("soap_gate")),
                  tables=["soap_gate/table.md"]),
        Benchmark("triangles",
                  "the three-distance autocorrelation against the two-point kernel and SOAP",
                  "run_triangles.py", "triangles", compute=[[]],
                  minutes="40",
                  report=lambda: _mod("run_triangles").write_table(_r("triangles")),
                  tables=["triangles/table.md"]),
        Benchmark("hops",
                  "does the field around a Li hop predict its barrier, across structure types, "
                  "and does the same model read from another program give the same numbers",
                  "run_hops.py", "hops",
                  # One command per stored result file, and no two of them write the same file:
                  # the first writes public.json, hosts.json and disordered.json, the second the
                  # fine co-field profile the manual draws, the third the reading of the model
                  # through the interfaces of plan item MS7.
                  compute=[[], ["--fine-profile"], ["--interfaces"]],
                  prepare=["prepare_hops.py"],
                  minutes="135",       # measured: 67 for the first, 40 for the second, 25 third
                  report=lambda: _mod("run_hops").write_table(_r("hops")),
                  tables=["hops/table.md"]),
        Benchmark("litraj",
                  "the hop models on a published benchmark of the same labels: 122,421 "
                  "bond-valence barriers of the LiTraj collection, the same descriptions "
                  "fitted the way the published models are fitted, and what a width on the "
                  "kernel, the angle at the midpoint, the published models' own strongest "
                  "feature and the fitting method itself recover of the difference",
                  "run_litraj.py", "litraj",
                  compute=[[]],
                  prepare=["prepare_litraj.py --fetch"],
                  # measured: 124.7, of which the two forest arms on the three-distance rows
                  # took 39 and 27 minutes and the overlap kernel 30.  The same kernel took 10
                  # minutes for the same numbers on a quieter machine, so this figure depends on
                  # what else is running.
                  minutes="125",
                  report=lambda: _mod("run_litraj").write_table(_r("litraj")),
                  tables=["litraj/table.md"]),
        Benchmark("nebdft",
                  "the hop models on barriers from density functional theory: the 1,652 "
                  "usable hops of the nebDFT2k part of the LiTraj collection, five "
                  "descriptions of a hop with kernel ridge and a random forest, each with "
                  "and without the bond-valence barrier as one more input, on the published "
                  "test part and on ten folds that hold out whole structures, beside the "
                  "numbers of the paper",
                  "run_nebdft.py", "nebdft",
                  compute=[[]],
                  prepare=["prepare_nebdft.py --fetch"],
                  # measured: 14 minutes for the overlap kernel and 14 for the fits, the rest
                  # for the environments and the forests
                  minutes="37",
                  report=lambda: _mod("run_nebdft").report(),
                  tables=["nebdft/table.md"]),
        Benchmark("nebdft_rule",
                  "which hops need the DFT calculation: the tolerance rule of item MS1 on "
                  "the nebDFT2k barriers, with a standard deviation in eV for three kernel "
                  "models and for a random forest (the spread of its trees), its "
                  "calibration, and the error of the hops that are answered when a share of "
                  "the hops goes to the calculation (reads the kernels that run_nebdft.py "
                  "leaves in benchmarks/cache, or builds them)",
                  "run_nebdft_rule.py", "nebdft",
                  compute=[[]],
                  prepare=["prepare_nebdft.py --fetch"],
                  minutes="18",
                  report=lambda: _mod("run_nebdft_rule").report(),
                  tables=["nebdft/rule.md"]),
        Benchmark("conductivity",
                  "from DFT barriers to the conductivity of a conductor: the hop network "
                  "solved for its long-time diffusion coefficient, an attempt frequency and "
                  "the lattice gas of the lithium sites, the barriers and the frequency drawn "
                  "together, against three measured conductivities (plan item MS8; reads the "
                  "rows that run_nebdft.py leaves in benchmarks/cache, or builds them)",
                  "run_conductivity.py", "conductivity",
                  compute=[[]],
                  prepare=["prepare_nebdft.py --fetch"],
                  minutes="4",
                  report=lambda: _mod("run_conductivity").report(),
                  tables=["conductivity/table.md"]),
        Benchmark("conductors",
                  "from DFT barriers to the activation energy of a conductor, with the error "
                  "carried through: the forest fitted on nebDFT2k predicts the hops of the "
                  "thirteen disordered conductors with a standard deviation each, the "
                  "percolation barrier of the hop network with its interval from 400 draws, "
                  "against measured activation energies of six structures and against the "
                  "bond-valence network (reads the rows that run_nebdft.py leaves in "
                  "benchmarks/cache, or builds them)",
                  "run_conductors.py", "conductors",
                  compute=[[]],
                  prepare=["prepare_nebdft.py --fetch"],
                  minutes="10",
                  report=lambda: _mod("run_conductors").report(),
                  tables=["conductors/table.md"]),
        Benchmark("cellmodel",
                  "a parameter set for a cell model, with its deviations: the hop barriers of "
                  "BT7 as a solid diffusion coefficient, the insertion ladder of BT3 as a "
                  "shift of the open-circuit voltage, the measured conductivities of BT5 as a "
                  "factor on the conductivity of the electrolyte, and a two-phase field as a "
                  "Bruggeman exponent, each drawn from its deviation and run through PyBaMM's "
                  "single-particle model with electrolyte, with the share of the variance of "
                  "the capacity each one explains and how accurate the barrier would have to be; "
                  "then the electrolyte at faster discharge and in colder cells, with the "
                  "activation energy BT5 predicts, against two measured electrolytes; and how "
                  "accurate the three parameters of the electrolyte that are not predicted "
                  "would have to be, from the response curve of the cell to each; and the "
                  "same for the exchange-current density of each electrode, read also as a "
                  "shift of its activation energy "
                  "(needs pybamm, and the rows that run_nebdft.py leaves in benchmarks/cache)",
                  "run_cellmodel.py", "cellmodel",
                  compute=[[]], needs="pybamm",
                  prepare=["prepare_nebdft.py --fetch"],
                  minutes="54",
                  report=lambda: _mod("run_cellmodel").report(),
                  tables=["cellmodel/table.md"]),
        Benchmark("cellmodel_fields",
                  "the cell model of the entry above with a kernel on continuous fields in "
                  "every predicted channel: the hop barriers, the voltage, the conductivity "
                  "and the tortuosity, with each parameter drawn alone and all of them drawn "
                  "together (needs pybamm, the results of run_cellmodel.py for the "
                  "comparison, and the rows that run_nebdft.py leaves in benchmarks/cache)",
                  "run_cellmodel_fields.py", "cellmodel_fields",
                  compute=[[]], needs="pybamm",
                  prepare=["prepare_nebdft.py --fetch"],
                  minutes="20",
                  report=lambda: _mod("run_cellmodel_fields").report(),
                  tables=["cellmodel_fields/table.md"]),
        Benchmark("cellmodel_solid",
                  "an all-solid-state cell as the target of the same scheme: lithium metal, "
                  "a solid electrolyte that is a single-ion conductor, and the positive "
                  "electrode of the published set, constructed and not measured; the cell "
                  "with the measured conductivities of three solid electrolytes, which inputs "
                  "its capacity depends on most, what the conductivity that plan item MS8 "
                  "predicts gives and how accurate it has to be, the parameters of the "
                  "positive electrode drawn from their deviations, how large a constant "
                  "resistance at each interface of the solid electrolyte may be, the cycle "
                  "life when that resistance grows with the square root of the time, and the "
                  "cycle life when the growing layer also consumes lithium (needs pybamm and "
                  "the results of run_cellmodel.py and run_conductivity.py)",
                  "run_cellmodel_solid.py", "cellmodel_solid",
                  compute=[[]], needs="pybamm",
                  minutes="14",
                  report=lambda: _mod("run_cellmodel_solid").report(),
                  tables=["cellmodel_solid/table.md"]),
        Benchmark("cell_cheap",
                  "what limits a battery cell, and what measured discharges can tell: the "
                  "ranking of 12 inputs of the cell by the change of the capacity, repeated "
                  "with a smaller and a larger change, a simpler model and the ranking at room "
                  "temperature; and which inputs the four measured discharges could show to be "
                  "wrong, against the spread between the cells and the error of the published "
                  "set (needs pybamm and the results of run_cellmodel.py)",
                  "run_cell_cheap.py", "cell_cheap",
                  compute=[[]], needs="pybamm",
                  minutes="5",
                  report=lambda: _mod("run_cell_cheap").write_table(),
                  tables=["cell_cheap/table.md"]),
        Benchmark("charge_transfer",
                  "measured activation energies of charge transfer at an electrode, collected "
                  "from the literature (plan item BT12): how well laboratories agree on one "
                  "system, how much the electrolyte changes the value inside one study, and "
                  "what the difference from the constants of the published cell set costs a "
                  "cold cell; then the reference of the item: the binding energy of Li+ with "
                  "one molecule of each solvent, computed with ORCA from GFN2-xTB geometries, "
                  "and the regression of the activation energy on it inside the series, with "
                  "one solvent held out at a time (needs ORCA and xtb)",
                  "run_charge_transfer.py", "charge_transfer",
                  compute=[[], ["--stage", "binding"], ["--stage", "regression"]],
                  needs="orca",
                  minutes="31",   # examples/charge_transfer, in the repository; ORCA is serial
                  report=lambda: _mod("run_charge_transfer").report(),
                  tables=["charge_transfer/table.md"]),
        Benchmark("battery",
                  "the average voltage of an insertion electrode from the cell, against a "
                  "composition baseline",
                  "run_battery.py", "battery",
                  compute=[["--stage", "fetch"], ["--stage", "check"], ["--stage", "voltage"],
                           ["--stage", "difference"]],
                  minutes="120",
                  report=lambda: _mod("run_battery").write_table(_r("battery")),
                  tables=["battery/table.md"]),
        Benchmark("ether",
                  "an ion probe field: where it puts the ion, and the binding energy and the "
                  "selectivity of three cations on 1,050 ethers, against the oxygens that touch the ion",
                  "run_ether.py", "ether",
                  compute=[["--stage", "probe"], ["--stage", "bind"], ["--stage", "select"],
                           ["--stage", "contacts"]],
                  minutes="75",
                  report=lambda: _mod("run_ether").write_table(_r("ether")),
                  tables=["ether/table.md"]),
        Benchmark("solvation",
                  "a cation with its first shell: the builder against a published relaxation, "
                  "and the complex against the free solvent",
                  "run_solvation.py", "solvation",
                  compute=[["--stage", "builder", "--builder-limit", "150"],
                           ["--stage", "gate"], ["--stage", "series"]],
                  minutes="45",
                  report=lambda: _mod("run_solvation").write_table(_r("solvation")),
                  tables=["solvation/table.md"]),
        Benchmark("shells",
                  "solvation shells sampled from a bulk electrolyte against one optimised "
                  "complex, on measured conductivities",
                  "run_shells.py", "shells",
                  compute=[["--stage", "data"], ["--stage", "gate"], ["--stage", "cofield"]],
                  # the complexes are built with xtb when benchmarks/cache has none, and the
                  # built ones are not in the repository, so a machine without xtb cannot
                  # run this one
                  needs="xtb", minutes="25",
                  report=lambda: _mod("run_shells").write_table(_r("shells")),
                  tables=["shells/table.md"]),
        Benchmark("resolution",
                  "several field widths in one model, their weights fitted by the evidence, "
                  "against one width; and beads of united atoms and of four heavy atoms "
                  "against the all-atom kernel, on the Sutherland series (plan item MS4)",
                  "run_resolution.py", "resolution",
                  compute=[["--stage", "widths"], ["--stage", "beads"]],
                  minutes="7",
                  report=lambda: _mod("run_resolution").write_table(_r("resolution")),
                  tables=["resolution/table.md"]),
        Benchmark("ensembles",
                  "an ensemble of structures through the general entry: the shells of item "
                  "BT5 written to one file and read back by load_dataset, against BT5's own "
                  "tables and numbers (plan item MS5), and what the ensemble is worth against "
                  "one shell, fewer shells and equal weights",
                  "run_ensembles.py", "ensembles",
                  compute=[["--stage", "file"]]
                  + [["--stage", "kernels", "--path", p, "--alpha", a]
                     for p in ("bt5", "general") for a in ("0.3", "0.5", "1.0", "2.0")]
                  + [["--stage", "gate"], ["--stage", "members"]],
                  minutes="40",
                  report=lambda: _mod("run_ensembles").write_table(_r("ensembles")),
                  tables=["ensembles/table.md"]),
        Benchmark("diffusion",
                  "the salt diffusion coefficient of the reference cell's electrolyte from "
                  "simulation, against the measured coefficient and conductivity and against "
                  "what the cell tolerates: three factors on the charges of the ions, four "
                  "sizes of the box and three repeats of one box; then the six concentrations "
                  "of the measured study from two starts each, two runs of 20 ns, and the "
                  "reference cell discharged with the simulated coefficient; and the "
                  "temperature pilot, three boxes of 20 ns at 253, 273 and 323 K for the "
                  "activation energy, with what an error of it costs the cold cells; and six "
                  "boxes at 273, 298 and 323 K with the factors 0.6 and 0.8 on the charges, for "
                  "the activation energy at other factors (the boxes are "
                  "simulated by the prepare step and are not in the repository; the analysis "
                  "reads their stored centres from benchmarks/cache/transport and needs pybamm "
                  "for the measured functions and for the cell)",
                  "run_diffusion.py", "diffusion",
                  compute=[["--stage", "analyse"], ["--stage", "cell"], ["--stage", "temperature_cell"]],
                  needs="pybamm",
                  prepare=["run_diffusion.py --stage simulate"],
                  minutes="10",
                  report=lambda: _mod("run_diffusion").report(),
                  tables=["diffusion/table.md"]),
        Benchmark("measured_route",
                  "the salt diffusion coefficient without simulation: one electrolyte from its "
                  "measured conductivity and the ratio of diffusion coefficient to conductivity "
                  "of another, on two LiPF6 electrolytes, against the measured coefficient, "
                  "what the cell tolerates and the reference cell; with the conductivities of "
                  "the public set CALiSol-23 (not in the repository: prepare_calisol.py "
                  "downloads 2.9 MB)",
                  "run_measured_route.py", "measured_route", compute=[[]], needs="pybamm",
                  prepare=["prepare_calisol.py --fetch"],
                  minutes="1",
                  report=lambda: _mod("run_measured_route").report(),
                  tables=["measured_route/table.md"]),
        Benchmark("calisol",
                  "a model of the measured conductivity of lithium electrolytes on the public "
                  "set CALiSol-23, with whole solvent compositions and whole solvents held "
                  "out: the solvent shares, counts of the solvent molecules and their "
                  "molecular fields, each averaged over the mixture, in gradient-boosted trees "
                  "(the set is not in the repository: prepare_calisol.py downloads 2.9 MB)",
                  "run_calisol.py", "calisol", compute=[[]],
                  prepare=["prepare_calisol.py --fetch"],
                  minutes="3",
                  report=lambda: _mod("run_calisol").report(),
                  tables=["calisol/table.md"]),
        Benchmark("umabox",
                  "a small box of one LiPF6 electrolyte on the machine-learned potential UMA: "
                  "the energies of 20,002 frames of a fixed-charge run against the force field "
                  "with six factors on the ion charges, and three short UMA runs (the frames "
                  "and the energies are made by the prepare steps in two WSL environments, one "
                  "with a GPU, and are not in the repository; the analysis reads them from "
                  "benchmarks/cache/umabox)",
                  "run_umabox.py", "umabox", compute=[["--stage", "analyse"]],
                  prepare=["run_umabox.py --stage classical",
                           "run_umabox.py --stage ff_energy",
                           "run_umabox.py --stage uma_energy",
                           "run_umabox.py --stage classical --part extension",
                           "run_umabox.py --stage ff_energy --part extension",
                           "run_umabox.py --stage uma_energy --part extension",
                           "run_umabox.py --stage uma_md"],
                  minutes="1",
                  report=lambda: _mod("run_umabox").report(),
                  tables=["umabox/table.md"]),
        Benchmark("msa_transport",
                  "the electrolyte properties from a theory of ionic solutions, the mean "
                  "spherical approximation with ion pairs: the salt diffusion coefficient, the "
                  "transference number and the thermodynamic factor of one LiPF6 electrolyte "
                  "from the ion quantities of another and its own measured conductivity, "
                  "against the measured functions, what the cell tolerates and the reference "
                  "cell",
                  "run_msa_transport.py", "msa_transport", compute=[[]], needs="pybamm",
                  minutes="1",
                  report=lambda: _mod("run_msa_transport").report(),
                  tables=["msa_transport/table.md"]),
        Benchmark("msa_solvent",
                  "the same theory of ionic solutions with the Bjerrum length and the viscosity "
                  "of the solvent set from measurements instead of fitted: five ion quantities "
                  "fitted to one LiPF6 electrolyte, the ions placed in the solvent of the other, "
                  "one quantity fitted to its measured conductivity (reads the result of "
                  "msa_transport for the comparison)",
                  "run_msa_solvent.py", "msa_solvent", compute=[[]], needs="pybamm",
                  minutes="1",
                  report=lambda: _mod("run_msa_solvent").report(),
                  tables=["msa_solvent/table.md"]),
        Benchmark("labelmodel",
                  "gate (b) of plan item BT9: a model of the simulated label of an "
                  "electrolyte, read on solvent mixtures it has not seen, from the sampled "
                  "shells of item BT5, the composition, the molality and the Nernst-Einstein "
                  "reference, with the calibration of its deviation and the paired intervals "
                  "of rule 4; then what the simulated conductivity adds to the composition "
                  "for the measured conductivity (reads the 62 simulated labels in "
                  "results/diffusion and the shells of examples/electrolyte)",
                  "run_labelmodel.py", "labelmodel",
                  compute=[["--stage", "data"], ["--stage", "gate"], ["--stage", "value"]],
                  minutes="8",
                  report=lambda: _mod("run_labelmodel").write_table(_r("labelmodel")),
                  tables=["labelmodel/table.md"]),
        Benchmark("cellgate",
                  "gate (c) of plan item BT9: the diffusion coefficient of EC:EMC 3:7 predicted "
                  "from the composition with that mixture held out, put into the full cell model "
                  "of item MS9, and the 95 % interval of the capacity read against the capacity "
                  "of the measured electrolyte under the eight conditions of the stress stage "
                  "(reads the simulated labels in results/diffusion and the stored stress "
                  "files of results/cellmodel; needs pybamm for the cell)",
                  "run_cellgate.py", "cellgate",
                  compute=[["--stage", "predict"], ["--stage", "cell"]], needs="pybamm",
                  minutes="2",
                  report=lambda: _mod("run_cellgate").write_table(_r("cellgate")),
                  tables=["cellgate/table.md"]),
        Benchmark("interphase",
                  "part (a) of plan item BT13: the potential of the first electron transfer "
                  "(reduction for the SEI, oxidation for the CEI) of the species of the LIBE "
                  "data set, formed from two free energies of one species, against the "
                  "orbital energy from xtb, on species of whole families and of whole "
                  "formulae that the model has not seen, and the atom that the split of the "
                  "prediction over the atoms names against the atom with the spin of the "
                  "radical ion, the same models on the potentials of the two other "
                  "free-energy columns of the set, and the species with lithium against their "
                  "free molecule, and the check against the measured onsets read from ten papers "
                  "(examples/interphase_onsets) (the LIBE file, 285 MB, is read from "
                  "benchmarks/cache/libe/libe.json and is not in the repository; its source is "
                  "figshare 10.6084/m9.figshare.14226464)",
                  "run_interphase.py", "interphase",
                  compute=[["--stage", "series"], ["--stage", "xtb"],
                           ["--stage", "models", "--kind", "reduction"],
                           ["--stage", "models", "--kind", "oxidation"],
                           ["--stage", "cofield", "--kind", "reduction"],
                           ["--stage", "cofield", "--kind", "oxidation"],
                           ["--stage", "columns", "--kind", "reduction"],
                           ["--stage", "columns", "--kind", "oxidation"],
                           ["--stage", "lithium", "--kind", "reduction"],
                           ["--stage", "lithium", "--kind", "oxidation"],
                           ["--stage", "onsets"]],
                  needs="xtb", minutes="185",
                  report=lambda: _mod("run_interphase").write_table(),
                  tables=["interphase/table.md"]),
        Benchmark("film_phases",
                  "part (b) of plan item BT13: is the lithium hop model of item BT7 inside its "
                  "domain for the crystal phases of the film on the negative electrode? A "
                  "random forest on the field rows of 1,652 hops of nebDFT2k predicts the "
                  "vacancy hops of LiF, Li2O and Li2CO3 (five hops) with a calibrated deviation, "
                  "and the z values against nudged-elastic-band barriers from VASP (stored in "
                  "examples/sei_phases/barriers.json; they are calculated by vasp_neb.py in WSL "
                  "and are not repeated by this benchmark)",
                  "run_film_phases.py", "film_phases", compute=[[]],
                  # measured: 4.4 minutes for the two forests with their calibration and 80
                  # seconds for the rows of the training hops (the first run; then cached). The
                  # ten end states and five bands took about 70 minutes with VASP and are not part of the run
                  minutes="6",
                  report=lambda: _mod("run_film_phases").report(),
                  tables=["film_phases/table.md"]),
        Benchmark("onsager",
                  "a free pilot for plan item BT10: the cation transference number from the "
                  "Onsager coefficients in the frame of the solvent, read from the stored "
                  "centres of the boxes that item BT9 simulated (the six concentrations from "
                  "two starts and the two runs of 20 ns, and the 62 formulations), against the "
                  "ratio of the self-diffusion coefficients and the measured number (the boxes "
                  "are simulated by the prepare step of the diffusion benchmark and are not in "
                  "the repository; the analysis reads their stored centres from "
                  "benchmarks/cache/transport and needs pybamm for the measured number "
                  "stored with the series)",
                  "run_onsager.py", "onsager",
                  compute=[["--stage", "series"], ["--stage", "all62"]],
                  prepare=["run_diffusion.py --stage simulate"],
                  minutes="2",
                  report=lambda: _mod("run_onsager").write_table(_r("onsager")),
                  tables=["onsager/table.md"]),
        Benchmark("kbpilot",
                  "a free pilot for plan item BT11: the thermodynamic factor of the salt read "
                  "from the number fluctuations in cubes of the boxes that item BT9 stored "
                  "(the six concentrations from two starts, the 62 formulations, and the older "
                  "boxes with other factors on the charges), against the measured function "
                  "(the boxes are simulated by the prepare step of the diffusion benchmark and "
                  "are not in the repository; the analysis reads their stored centres from "
                  "benchmarks/cache/transport)",
                  "run_kbpilot.py", "kbpilot",
                  compute=[["--stage", "series"], ["--stage", "all62"], ["--stage", "charges"]],
                  prepare=["run_diffusion.py --stage simulate"],
                  minutes="15",
                  report=lambda: _mod("run_kbpilot").write_table(_r("kbpilot")),
                  tables=["kbpilot/table.md"]),
        Benchmark("phenazine",
                  "quantum fields (Hirshfeld charge, Fukui indices, the spin of the radical "
                  "anion) against the five ordinary fields and against the global quantum "
                  "numbers, on 69 phenazine reduction potentials",
                  "run_phenazine.py", "phenazine",
                  compute=[["--stage", "data"], ["--stage", "gate"], ["--stage", "cofield"]],
                  minutes="5",
                  report=lambda: _mod("run_phenazine").write_table(_r("phenazine")),
                  tables=["phenazine/table.md"]),
        Benchmark("slab",
                  "a metal slab as the receptor: does docking constrained to the surface recover "
                  "the UMA-relaxed poses, and does a complementarity score track the adsorption "
                  "energy",
                  "run_slab.py", "slab",
                  compute=[["--stage", "receptor"], ["--stage", "pose"], ["--stage", "score"],
                           ["--stage", "corrosion"]],
                  minutes="32",
                  report=lambda: _mod("run_slab").write_table(_r("slab")),
                  tables=["slab/table.md"]),
        Benchmark("anchors",
                  "the field and its gradient read at a few anchored points of a shared frame, "
                  "against the field model that reads them everywhere, on the Hammett constants "
                  "and on 25 nickel complexes",
                  "run_anchors.py", "anchors",
                  compute=[["--stage", "check"], ["--stage", "hammett"], ["--stage", "nickel"]],
                  minutes="2",
                  report=lambda: _mod("run_anchors").write_table(_r("anchors")),
                  tables=["anchors/table.md"]),
        Benchmark("efield",
                  "the electric-field kernel, which pairs two molecules by the gradients of "
                  "their fields, against the scalar electrostatic kernel on the Hammett "
                  "constants and on 25 nickel complexes",
                  "run_efield.py", "efield",
                  compute=[["--stage", "check"], ["--stage", "hammett"], ["--stage", "nickel"]],
                  minutes="2",
                  report=lambda: _mod("run_efield").write_table(_r("efield")),
                  tables=["efield/table.md"]),
        Benchmark("metal",
                  "the fields of a coordination complex against its composition and its "
                  "population analysis, on 2216 iron redox potentials and on 25 nickel "
                  "complexes in a shared frame",
                  "run_metal.py", "metal",
                  compute=[["--stage", "data"], ["--stage", "iron"], ["--stage", "nickel"],
                           ["--stage", "cofield"]],
                  minutes="60",
                  report=lambda: _mod("run_metal").write_table(_r("metal")),
                  tables=["metal/table.md"]),
        Benchmark("sac",
                  "the field around a single-atom site against its H, O, OH and OOH binding energies",
                  "run_sac.py", "sac", compute=[[]],
                  minutes="15",
                  report=lambda: _mod("run_sac").write_table(_r("sac")),
                  tables=["sac/table.md"]),
        Benchmark("sac_clusters",
                  "the rest of plan item EC8 on the single-atom catalysts: a cluster cut from the "
                  "sheet and capped with hydrogen, read as a metal complex, against the whole "
                  "cell, M5's site profile and the metal properties; the co-field of the H minus "
                  "OH binding at a smooth and at a sharp kernel over random halves; and the "
                  "overlap kernel averaged over the symmetry of the divacancy",
                  "run_sac_clusters.py", "sac_clusters", compute=[[]],
                  minutes="35",
                  report=lambda: _mod("run_sac_clusters").write_table(_r("sac_clusters")),
                  tables=["sac_clusters/table.md"]),
        Benchmark("slab_adsorption",
                  "the slab generator of the adsorption benchmarks (plan item BT8): the pose "
                  "rules of the Fe(110) script on any slab, checked against the stored Fe(110) "
                  "energies, and eleven electrolyte solvents on Li(100) and graphite (0001) "
                  "with the UMA potential",
                  "run_slab_adsorption.py", "slab_adsorption",
                  compute=[["examples/corrosion/157_c1ccc2_nH_cnc2c1.csv", "--surface", "fe110",
                            "--limit", "3", "-o",
                            "benchmarks/cache/slab_adsorption/fe110_check.sdf",
                            "--results", "benchmarks/results/slab_adsorption"],
                           ["examples/slab_adsorption/solvents.csv", "--surface", "li100", "-o",
                            "benchmarks/cache/slab_adsorption/li100.sdf",
                            "--results", "benchmarks/results/slab_adsorption"],
                           ["examples/slab_adsorption/solvents.csv", "--surface",
                            "graphite0001", "-o",
                            "benchmarks/cache/slab_adsorption/graphite0001.sdf",
                            "--results", "benchmarks/results/slab_adsorption"]],
                  needs="uma", minutes="90",
                  report=lambda: _mod("run_slab_adsorption").write_table(_r("slab_adsorption")),
                  tables=["slab_adsorption/table.md"]),
        Benchmark("fluctuation",
                  "is the variance of a field across conformations worth a block of its own",
                  "run_fluctuation.py", "fluctuation", compute=[[]],
                  minutes="15",
                  report=lambda: _mod("run_fluctuation").write_table(_r("fluctuation")),
                  tables=["fluctuation/table.md"]),
        Benchmark("designloop",
                  "a loop with two objectives: does its front hold what the authors made next",
                  "run_designloop.py", "designloop", compute=[[]],
                  minutes="5",
                  report=lambda: _mod("run_designloop").write_table(_r("designloop")),
                  tables=["designloop/table.md"]),
        Benchmark("antitarget",
                  "a potency and an anti-target on the same compounds: the difference co-field",
                  "run_antitarget.py", "antitarget", compute=[[]],
                  minutes="5",
                  report=lambda: _mod("run_antitarget").write_table(_r("antitarget")),
                  tables=["antitarget/table.md"]),
        Benchmark("batch",
                  "ten compounds at once: the posterior covariance against a similarity filter",
                  "run_batch.py", "batch", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_batch").write_table(_r("batch")),
                  tables=["batch/table.md"]),
        Benchmark("fraggrow",
                  "can a field score say what to grow a bound fragment into",
                  "run_fraggrow.py", "fraggrow", compute=[[]],
                  minutes="10",
                  report=lambda: _mod("run_fraggrow").write_table(_r("fraggrow")),
                  tables=["fraggrow/table.md"]),
        Benchmark("transformfield",
                  "does a transformation carry its effect from one series to another",
                  "run_transformfield.py", "transformfield", compute=[[]],
                  minutes="25",
                  report=lambda: _mod("run_transformfield").write_table(_r("transformfield")),
                  tables=["transformfield/table.md"]),
        Benchmark("bioisostere",
                  "which groups are interchangeable: the co-field against shape, fingerprints "
                  "and a fingerprint model refitted without each pair",
                  "run_bioisostere.py", "bioisostere", compute=[[]],
                  minutes="5",
                  report=lambda: _mod("run_bioisostere").write_table(_r("bioisostere")),
                  tables=["bioisostere/table.md"]),
        Benchmark("maskedmatch",
                  "a scaffold the model never saw, scored only where the co-field has weight",
                  "run_maskedmatch.py", "maskedmatch", compute=[["--force"]],
                  minutes="2",
                  report=lambda: _mod("run_maskedmatch").report(_r("maskedmatch")),
                  tables=["maskedmatch/table.md"]),
        Benchmark("restriction",
                  "does a ring closure remove the field that moves, and does potency follow",
                  "run_restriction.py", "restriction", compute=[[]],
                  minutes="10",
                  report=lambda: _mod("run_restriction").write_table(_r("restriction")),
                  tables=["restriction/table.md"]),
        Benchmark("mimetics",
                  "peptide mimetics scored against the bound peptide (plan item MC10): the bound "
                  "conformation of Ala-Val-Pro-Ile from 1G73 as the template, a mask on its side "
                  "chains, a rigid-body search over the conformations of 634 compounds of XIAP "
                  "BIR3 assays from ChEMBL, the area under the ROC curve of the masked cosine in "
                  "14 assays against the whole-molecule cosine, the fingerprint similarity and "
                  "the number of heavy atoms, and the change of the cosine at a ring closure in "
                  "410 pairs",
                  "run_mimetics.py", "mimetics",
                  compute=[["--stage", "score", "--jobs", "20"], ["--stage", "analyse"]],
                  prepare=["prepare_mimetics.py"],
                  # measured: 371 minutes for the scoring with 20 worker processes (19:41 to
                  # 01:52), the analysis takes about two minutes; a part of the time the
                  # machine was shared with another job
                  minutes="373",
                  report=lambda: _mod("run_mimetics").write_table(),
                  tables=["mimetics/table.md"]),
        Benchmark("bilayers",
                  "an interface between two phases (plan item M16): 4,171 bilayers of 350 "
                  "monolayers of the van der Waals Bilayer Database, the binding energy and the "
                  "effect of the stacking, four descriptions of the interface (the plain cell, "
                  "a declared normal, the difference field of the cross term between the layers, "
                  "and the field on the dividing plane) against a reference of the two layers "
                  "and the geometry, with folds that hold out whole monolayers, repeated on a "
                  "second set of folds",
                  "run_bilayers.py", "bilayers", compute=[[]], needs="features",
                  prepare=["prepare_bilayers.py --fetch --table --features"],
                  # measured: 133 minutes for the 48 cross-validations (two fold sets, twelve
                  # models, two targets; 08:53 to 11:06). The descriptors take 25 seconds; the
                  # database is 50 MB
                  minutes="136",
                  report=lambda: _mod("run_bilayers").write_table(),
                  tables=["bilayers/table.md"]),
        Benchmark("ocx24",
                  "a catalytic curve as one object (plan item EC9): 56 electrodes of 52 "
                  "compositions of the Open Catalyst Experiments 2024 with the voltage and the "
                  "efficiencies of hydrogen and carbon monoxide at five current densities, a "
                  "product kernel over catalysts and current density against separate models "
                  "at a new current density, and the fields of the fitted crystal phases against "
                  "a composition reference for a new catalyst, with folds that hold out whole "
                  "compositions, repeated on a second set of folds",
                  "run_ocx24.py", "ocx24", compute=[[]],
                  prepare=["prepare_ocx24.py --features"],
                  # measured: 100 seconds for the 36 cross-validations; the descriptors of the
                  # 40 phases take 2 seconds (the structures are in examples/ocx24_curves)
                  minutes="2",
                  report=lambda: _mod("run_ocx24").write_table(),
                  tables=["ocx24/table.md"]),
        Benchmark("ageing",
                  "how accurately the film of the negative electrode has to be known (plan item "
                  "BT13, tolerance stage): the published Chen2020 cell with the film parameters "
                  "of the OKane2022 set, cycled 300 times under the seven conditions of the "
                  "stress stage that the single-particle model can discharge, with each film "
                  "parameter of the five film models changed over a fixed set of points; the "
                  "range in which the capacity lost stays within 10, 25 and 50 % of the "
                  "published loss, read as a shift of a barrier or of a potential and compared "
                  "with the errors of items BT7 and BT13 part (a) (needs pybamm)",
                  "run_ageing.py", "ageing", compute=[["--workers", "6"]], needs="pybamm",
                  # measured: 99 minutes with six workers at once (88 cell runs of 300 cycles)
                  minutes="99",
                  report=lambda: _mod("run_ageing").write_table(),
                  tables=["ageing/table.md"]),
        Benchmark("metabolism",
                  "which atom a cytochrome P450 attacks, against a count over bonds, a count "
                  "over distance and the properties a rule-based predictor scores an atom with",
                  "run_metabolism.py", "metabolism", compute=[[]],
                  minutes="5",
                  report=lambda: _mod("run_metabolism").write_table(_r("metabolism")),
                  tables=["metabolism/table.md"]),
        Benchmark("increments",
                  "do increments fitted on one series transfer to another",
                  "run_increments.py", "increments", compute=[[]],
                  minutes="90",
                  report=lambda: _write_table(
                      "increments", _mod("run_increments").report(_r("increments"))),
                  tables=["increments/table.md"]),
        Benchmark("protonation",
                  "does a pKa-weighted protonation ensemble beat one chosen state",
                  "run_protonation.py", "protonation",
                  compute=[["--ph", "0"], ["--ph", "3"]],
                  minutes="15",
                  report=lambda: _write_table(
                      "protonation", _mod("run_protonation").report(_r("protonation"))),
                  tables=["protonation/table.md"]),
        Benchmark("anisotropic", "can a direction on every atom represent a Fukui function",
                  "run_anisotropic.py", "anisotropic", compute=[[]],
                  needs="orca", minutes="90",
                  report=lambda: _mod("run_anisotropic").report(_r("anisotropic")),
                  tables=["anisotropic/table.md"]),
        Benchmark("cases", "three series worked through with the interpretation tools",
                  "run_cases.py", "cases", compute=[[]],
                  minutes="5",
                  report=lambda: _mod("run_cases").report(_r("cases")),
                  tables=["cases/table.md"]),
        Benchmark("speed", "what the kernel costs and what each shortcut saves",
                  "run_speed.py", "speed", compute=[[]],
                  minutes="25",
                  report=lambda: _mod("run_speed").report(_r("speed")),
                  tables=["speed/table.md"]),
        Benchmark("lowrank",
                  "fitting in the space of the landmarks: is it the same model, and what does "
                  "it save",
                  "run_lowrank.py", "lowrank", compute=[[]],
                  minutes="25",
                  report=lambda: _mod("run_lowrank").write_table(_r("lowrank")),
                  tables=["lowrank/table.md"]),
        Benchmark("periodic_overlap",
                  "the periodic overlap kernel of crystals against the periodic "
                  "autocorrelation, and the co-field inside the cell: 1,500 perovskite cells of "
                  "matbench_perovskites, in the cells as they come and on one lattice "
                  "(downloads about 30 MB into benchmarks/cache on the first run)",
                  "run_periodic_overlap.py", "periodic_overlap", compute=[["--limit", "1500"]],
                  minutes="40",
                  report=lambda: _mod("run_periodic_overlap").report(),
                  tables=["periodic_overlap/table.md"]),
        Benchmark("2dmd",
                  "a defect series on one host lattice: the periodic overlap of difference "
                  "fields with the host symmetry against the periodic autocorrelation, on "
                  "2,000 point-defect configurations each of MoS2 and WSe2 from the 2DMD set "
                  "(downloads 5 MB into benchmarks/cache on the first run; needs Numba for the "
                  "symmetry average at this size)",
                  "run_2dmd.py", "2dmd", compute=[["--limit", "2000", "--engine", "numba"],
                                                  ["--stage", "pairs"]],
                  minutes="122",
                  report=lambda: _mod("run_2dmd").report(),
                  tables=["2dmd/table.md"]),
        Benchmark("sites",
                  "a site of a periodic cell as the sample, and a whole-cell model read site by "
                  "site: the split of the periodic autocorrelation against the cut cluster of "
                  "the single-atom catalysts and against counts, on the Li site energies of "
                  "the three electrolytes, and the split as a map against the site model's own "
                  "ranking",
                  "run_sites.py", "sites", compute=[[]],
                  minutes="30",
                  report=lambda: _mod("run_sites").report(),
                  tables=["sites/table.md"]),
        Benchmark("rowlength",
                  "what the row length is worth, where the invariant kernel divides it out: the "
                  "same kernel with the length divided out, with it kept, with it added as one "
                  "more channel and on its own, over five series -- the Li site energies, the "
                  "single-atom catalysts, the prepared hop sample of LiTraj, the 2DMD defect "
                  "series and the beta-cyclodextrin guests (the defect stage reads the same "
                  "cache as the 2dmd benchmark)",
                  "run_rowlength.py", "rowlength",
                  compute=[["--lithium"], ["--sac"], ["--molecules"], ["--hops"],
                           ["--defects"]],
                  minutes="90",
                  report=lambda: _mod("run_rowlength").report(),
                  tables=["rowlength/table.md"]),
        Benchmark("rowlength_choice",
                  "keep the row length or divide it out (tutorial 36): the arms of rowlength "
                  "again with the ridge grid widened to 1e-8-100, a third arm that lets the inner "
                  "cross-validation choose between the divided and the kept kernel, and what "
                  "four ways to decide lose against the better arm -- on the Li sites, the "
                  "single-atom catalysts, the LiTraj hop sample and the beta-cyclodextrin guests",
                  "run_rowlength_choice.py", "rowlength_choice",
                  compute=[["--lithium", "--sac", "--molecules"], ["--hops"]],
                  # measured: 4.9 minutes for the first three series, 7.1 for the hops
                  minutes="12",
                  report=lambda: _mod("run_rowlength_choice").report(),
                  tables=["rowlength_choice/table.md"]),
        Benchmark("colweights",
                  "which columns of the invariant kernel count: one weight per pair of field "
                  "types, one per column, the best columns alone and a forest's own importances, "
                  "each chosen inside the training part, against the equal weights the program "
                  "uses, with a forest on the same rows as the gap to close -- on the hop "
                  "environments, the beta-cyclodextrin guests and the single-atom catalysts",
                  "run_colweights.py", "colweights",
                  compute=[["--hops"], ["--molecules"], ["--sac"]],
                  minutes="60",
                  report=lambda: _mod("run_colweights").report(),
                  tables=["colweights/table.md"]),
        Benchmark("cell_view",
                  "a periodic structure in the application: what one cell with its images "
                  "costs to show, and whether the site colouring and the co-field inside the "
                  "cell add up (the window is driven without a screen)",
                  "run_cell_view.py", "cell_view", compute=[[]],
                  minutes="5",
                  report=lambda: _mod("run_cell_view").write_table(_r("cell_view")),
                  tables=["cell_view/table.md"]),
        Benchmark("surface_view",
                  "the surface side of the application: what a patch of slab behind the "
                  "molecules costs to draw, whether the height and the tilt the panel states "
                  "agree with what the relaxation wrote, whether the arrows of the vector "
                  "co-field stand on the largest gradients and how far their direction depends "
                  "on the grid, whether the co-pattern chart of a kernel without a "
                  "co-field holds the same numbers as its channel table, and whether the bonds "
                  "the crystal view perceives from the distances are the molecule's own bonds, "
                  "in the open and in a cell that cuts the molecule in two",
                  "run_surface_view.py", "surface_view", compute=[[]],
                  minutes="1",
                  report=lambda: _mod("run_surface_view").write_table(_r("surface_view")),
                  tables=["surface_view/table.md"]),
        Benchmark("large_view",
                  "a structure of ten thousand atoms on screen (plan item NT8): pyqtgraph's "
                  "loop over the vertex normals against array operations, atoms and bonds "
                  "drawn as one mesh against copies of one sphere or stick, whether the two "
                  "give the same picture pixel by pixel, the crystal window on a particle and "
                  "on a cell with its images as balls, and whether a second 3D view draws "
                  "(the drawing part needs a screen; without one the stored part is kept)",
                  "run_large_view.py", "large_view", compute=[[]],
                  minutes="12",
                  report=lambda: _mod("run_large_view").write_table(_r("large_view")),
                  tables=["large_view/table.md"]),
        Benchmark("reciprocal",
                  "reciprocal-space channels of a crystal against the real-space "
                  "autocorrelation: the typed structure factors added to a short and a long "
                  "cutoff, on the formation energy of the perovskites and the two elastic "
                  "moduli of Matbench, with the identity that ties the two descriptions "
                  "together and the width of the field read as a resolution",
                  "run_reciprocal.py", "reciprocal", compute=[[]],
                  minutes="70",
                  report=lambda: _mod("run_reciprocal").report(),
                  tables=["reciprocal/table.md"]),
        Benchmark("scattering",
                  "a measured scattering curve as the sample: the reduced pair distribution "
                  "function as the untyped version of the periodic autocorrelation, what "
                  "summing away the field types costs on three Matbench tasks, and how much of "
                  "an instrument's blurring, noise and baseline error the model survives",
                  "run_scattering.py", "scattering", compute=[[]],
                  minutes="120",
                  report=lambda: _mod("run_scattering").report(),
                  tables=["scattering/table.md"]),
        Benchmark("microstructure",
                  "a microstructure as the sample: the field-overlap kernels on a periodic "
                  "voxel grid (zero-shift, rotation-averaged, and the overlap of the two-point "
                  "autocorrelations) against the two-point statistics, principal components "
                  "and polynomial or Gaussian-process regression of the MKS homogenisation "
                  "workflow, on the effective conductivity of synthetic two-phase cells at "
                  "training sizes 20 to 200 (the data are generated and solved by the script "
                  "itself; the PyMKS elastic label needs prepare_elastic.py in a PyMKS "
                  "environment); then a property of two scales, the coefficient map over the "
                  "lag vector, and the UHCS steel micrographs against CNN features (downloads "
                  "270 MB into benchmarks/cache/uhcs on the first run; needs torchvision); "
                  "and the phase fraction with the correlation lengths of the grains as the "
                  "reference that needs no field, on the draws of the gate",
                  "run_microstructure.py", "microstructure",
                  # the pilot (five draws), the gate (twenty draws, equal budgets, the GP
                  # baseline, every label the cache holds), the other three tests, and the
                  # reference that needs no field (it reads the gate results, so it runs last)
                  compute=[[],
                           ["--protocol", "gate", "--jobs", "8"],
                           ["--stage", "twoscale", "--protocol", "gate", "--jobs", "8"],
                           ["--stage", "map"],
                           ["--stage", "uhcs", "--protocol", "gate", "--jobs", "8"],
                           ["--stage", "shape"]],
                  prepare=["prepare_elastic.py benchmarks/cache/microstructure/<set>.npz "
                           "(inside the PyMKS environment)"],
                  minutes="120",
                  report=lambda: _mod("run_microstructure").report(),
                  tables=["microstructure/table.md"]),
        Benchmark("gridfields",
                  "fields from DFT on a grid: the density, ELF and potential of a VASP "
                  "calculation of each perovskite cell of item M4, and the density and "
                  "potential of four ORCA molecular series, as an overlap kernel on a shared "
                  "grid and a radial correlation, against the same grids fitted with "
                  "Gaussians on the atoms (plan item M9)",
                  "run_gridfields.py", "gridfields",
                  compute=[["--stage", "crystals"], ["--stage", "reference"],
                           ["--stage", "molecules"]],
                  needs="vasp", minutes="45",
                  prepare=["run_gridfields.py --stage cells, then grid_dft_wsl.py inside "
                           "WSL, then --stage collect, --stage widefit, --stage energies and "
                           "--stage cubes (VASP and ORCA)"],
                  report=lambda: _mod("run_gridfields").report(),
                  tables=["gridfields/table.md"]),
        Benchmark("molcrystals",
                  "molecules inside crystals: the molecules of a COD crystal perceived "
                  "across the cell boundary and given the five molecular fields, against the "
                  "inorganic field set, the molecule alone, a fingerprint and eight counts, "
                  "on 665 melting points (plan item M8)",
                  "run_molcrystals.py", "molcrystals", compute=[[]],
                  prepare=["prepare_molcrystals.py --stage labels --stage query --stage "
                           "match --stage write (figshare and COD, about two hours)"],
                  minutes="115",
                  report=lambda: _mod("run_molcrystals").report(),
                  tables=["molcrystals/table.md"]),
        Benchmark("logp",
                  "measured logP with the invariant field kernel, against the linear "
                  "regression on clogP (the sum of the hydrophobic field), Crippen increments "
                  "refitted in each fold, the same autocorrelation with distances counted in "
                  "bonds, the field totals, ECFP4 and eight counts, on the Huuskonen set and "
                  "2,999 compounds of class P of SangsterLogP",
                  "run_logp.py", "logp", compute=[[]],
                  prepare=["prepare_logp.py (SangsterLogP from Zenodo, then one 3D "
                           "structure per compound)"],
                  minutes="102",
                  report=lambda: _mod("run_logp").report(),
                  tables=["logp/table.md"]),
        Benchmark("solubility",
                  "measured water solubility with the invariant field kernel, against ESOL "
                  "refitted in each fold and the references of the logP benchmark, on the "
                  "Delaney set and the 1,002 AqSolDB compounds measured more than once with "
                  "agreeing results",
                  "run_solubility.py", "solubility", compute=[[]],
                  prepare=["prepare_solubility.py (the Delaney set from MoleculeNet and "
                           "AqSolDB from Harvard Dataverse, then one 3D structure per "
                           "compound)"],
                  minutes="21",
                  report=lambda: _mod("run_solubility").report(),
                  tables=["solubility/table.md"]),
        Benchmark("boiling",
                  "measured normal boiling points with the invariant field kernel, against "
                  "Joback's groups refitted in each fold, the published Joback equation and "
                  "the references of the logP benchmark, on the PHYSPROP set curated for "
                  "OPERA (with its test part, to compare with the paper) and 1,617 boiling "
                  "points from eChemPortal",
                  "run_boiling.py", "boiling", compute=[[]],
                  prepare=["prepare_boiling.py (the OPERA data from GitHub, then one 3D "
                           "structure per compound)"],
                  minutes="90",
                  report=lambda: _mod("run_boiling").report(),
                  tables=["boiling/table.md"]),
        Benchmark("vapour",
                  "measured vapour pressures near 25 C with the invariant field kernel, against "
                  "Joback's groups refitted in each fold and the references of the boiling "
                  "point benchmark, on the PHYSPROP set curated for OPERA (with its test part, "
                  "to compare with the paper) and 2,884 vapour pressures from eChemPortal",
                  "run_vapour.py", "vapour", compute=[[]],
                  prepare=["prepare_vapour.py (the OPERA data from GitHub, then one 3D "
                           "structure per compound)"],
                  minutes="46",
                  report=lambda: _mod("run_vapour").report(),
                  tables=["vapour/table.md"]),
        Benchmark("property_pairs",
                  "the four physical-property benchmarks with a model that needs no conformer: "
                  "the topological autocorrelation plus the eight counts, against the field "
                  "kernel plus the eight counts (tutorial 31); it reads the predictions that "
                  "logp, solubility, boiling and vapour leave in the cache, so it runs after them",
                  "run_property_pairs.py", "property_pairs", compute=[[]],
                  minutes="72",
                  report=lambda: _mod("run_property_pairs").report(),
                  tables=["property_pairs/table.md"]),
        Benchmark("cmc",
                  "measured critical micelle concentrations of surfactants with the invariant "
                  "field kernel, against Klevens's rule refitted in each fold and the references "
                  "of the logP benchmark, on the SurfPro set (1,203 surfactants, with folds that "
                  "hold out whole homologous series, and the 140 of the paper's test set); the "
                  "data are under CC BY-NC-SA 4.0",
                  "run_cmc.py", "cmc", compute=[[]],
                  prepare=["prepare_cmc.py (SurfPro from GitHub, then one 3D structure per "
                           "surfactant ion)"],
                  minutes="99",
                  report=lambda: _mod("run_cmc").report(),
                  tables=["cmc/table.md"]),
        Benchmark("cmc_totals",
                  "the five field totals of the CMC benchmark (net charge, size, clogP, acceptors, "
                  "donors): each left out in turn, and whether the field kernel adds anything to "
                  "them and to the Klevens descriptors, with whole homologous series held out "
                  "(tutorial 33); it reads the field features and the predictions that cmc leaves "
                  "in the cache, so it runs after it",
                  "run_cmc_totals.py", "cmc_totals", compute=[[]], needs="features",
                  minutes="24",
                  report=lambda: _mod("run_cmc_totals").report(),
                  tables=["cmc_totals/table.md"]),
        Benchmark("polymer_tg",
                  "glass transition temperatures of 7,316 homopolymers (PolyMetriX) from "
                  "trimers built by cmf polymers: the field kernel of the trimer and of its middle "
                  "unit, alone and with eight counts or the PolyMetriX descriptors, against the "
                  "published model (gradient boosting on the PolyMetriX descriptors), the same "
                  "channels with distances in bonds and ECFP4, with random folds and with whole "
                  "polymer classes held out (plan item PL1)",
                  "run_polymer_tg.py", "polymer_tg", compute=[[]],
                  prepare=["prepare_polymer_tg.py (the PolyMetriX Tg set from Zenodo); the "
                           "trimers are built by run_polymer_tg.py itself into the cache, about "
                           "two hours with 24 processes"],
                  minutes="490",
                  report=lambda: _mod("run_polymer_tg").report(),
                  tables=["polymer_tg/table.md"]),
        Benchmark("polymer_packing",
                  "polymer properties set by how chains pack (plan item PL2): the density of "
                  "1,077 polymers from molecular dynamics (RadonPy PI1070) and the measured "
                  "permeability of 742 polymers to five gases, from trimers built by cmf "
                  "polymers: the field kernel plus eight counts against the same channels with "
                  "distances in bonds plus the counts, with ECFP4 and the counts alone, with "
                  "random folds and with whole classes or clusters held out",
                  "run_polymer_packing.py", "polymer_packing", compute=[[]],
                  prepare=["prepare_polymer_packing.py (RadonPy PI1070 from GitHub and the "
                           "permeability set from Hugging Face); the trimers are built by "
                           "run_polymer_packing.py itself into the cache, about 45 minutes "
                           "with 24 processes"],
                  minutes="165",
                  report=lambda: _mod("run_polymer_packing").report(),
                  tables=["polymer_packing/table.md"]),
        Benchmark("polymer_permeability",
                  "what the 3D field sees in a permeable polymer (plan item PL5): five one-number "
                  "candidates (span and radius of gyration of the extended trimer per mass, the "
                  "side-chain fraction, the largest side group, the van der Waals volume per "
                  "mass) added to the eight counts beside the bond-count kernel, and the field "
                  "cut to distances below or from 3 A, on the measured permeability to five gases",
                  "run_polymer_permeability.py", "polymer_permeability",
                  compute=[[], ["--ranges"]], minutes="300",
                  prepare=["run_polymer_packing.py first: this benchmark reads its trimers, "
                           "kernels and cached settings"],
                  report=lambda: _mod("run_polymer_permeability").report(),
                  tables=["polymer_permeability/table.md"]),
        Benchmark("polymer_ladders",
                  "ladder polymers (plan item PL6): the 27 ladder polymers of the permeability "
                  "set built as trimers joined by two bonds per junction, 101 linear repeat "
                  "units with repaired benzene rings and carbonyl oxygens, and the PL2 models "
                  "trained on the linear polymers predicting the ladders",
                  "run_polymer_ladders.py", "polymer_ladders",
                  compute=[[]], minutes="70",
                  prepare=["prepare_polymer_packing.py and run_polymer_packing.py first: this "
                           "benchmark reads permeability_pl6.csv and the PL2 trimers"],
                  report=lambda: _mod("run_polymer_ladders").report(),
                  tables=["polymer_ladders/table.md"]),
        Benchmark("polymer_chain",
                  "the periodic chain against the trimer (plan item PL3): copies of the "
                  "trimer's middle unit related by the screw that carries one junction onto the "
                  "next, against the middle unit of the trimer, on the density and the "
                  "permeability targets and folds of PL2",
                  "run_polymer_chain.py", "polymer_chain",
                  compute=[[]], minutes="90",
                  prepare=["run_polymer_packing.py first: this benchmark reads its trimers "
                           "and their rows"],
                  report=lambda: _mod("run_polymer_chain").report(),
                  tables=["polymer_chain/table.md"]),
        Benchmark("copolymers",
                  "copolymers (plan item PL4): 1,575 copolymers of the VIPEA set with computed "
                  "electron affinities and ionization potentials, each described by the trimers "
                  "of its local environments, against weighted means of descriptors, with random "
                  "folds and with whole dibromides held out",
                  "run_copolymers.py", "copolymers",
                  compute=[[]], minutes="130",
                  prepare=["prepare_copolymers.py makes examples/copolymers/vipea.csv, which the "
                           "repository carries"],
                  report=lambda: _mod("run_copolymers").report(),
                  tables=["copolymers/table.md"]),
        Benchmark("porphyrin",
                  "HER and ORR descriptors (the adsorption free energies of H, OH, O and OOH and "
                  "the ORR limiting potential) of substituted cobalt and iron porphyrins, "
                  "computed with ORCA: the field kernels in three frames against the count of "
                  "the substituents and a linear regression on the Hammett constants, on 21 "
                  "cobalt and 19 iron complexes, with and without the phthalocyanine",
                  "run_porphyrin.py", "porphyrin", compute=[[]],
                  prepare=["examples/make_porphyrin_examples.py --build --orca --thermo "
                           "--collect (GFN2-xTB and ORCA r2SCAN-3c, about 50 hours with 8 to 12 "
                           "jobs; the result is kept in examples/porphyrin)"],
                  minutes="4",
                  report=lambda: _mod("run_porphyrin").write_table(),
                  tables=["porphyrin/table.md"]),
        Benchmark("alloy",
                  "HER and ORR descriptors on bimetallic alloy surfaces (plan item EC12): the "
                  "adsorption energies of H and OH on 1,928 slabs of Mamun et al., read from "
                  "their Quantum ESPRESSO logs; periodic autocorrelation kernels on the slab "
                  "and site kernels at the adsorbate against element fractions and tabulated "
                  "element properties, with random, slab-out and alloy-out folds; for the "
                  "sites also two kinds of reference with no field: the atoms of each element in "
                  "distance shells around the site (neighbour counts), and the atom count and "
                  "standardised element properties in such shells (shell properties); and a "
                  "graph neural network of the SchNet type on the same rows and folds "
                  "(needs PyTorch), and seven variants of it that show which part of the network "
                  "gives its gain",
                  "run_alloy.py", "alloy",
                  compute=[["--task", "slab"], ["--task", "site"], ["--task", "shells"],
                           ["--task", "gnn"], ["--task", "ablate"],
                           ["--task", "ablate", "--adsorbate", "OH"]],
                  prepare=["examples/make_alloy_examples.py --scan, then --build --workers 4 "
                           "(needs H.tar.gz, 4.6 GB, and references.tar.gz from Materials Cloud "
                           "record xxdhq-f1v83 in benchmarks/cache/alloy_her; about 30 minutes; "
                           "the result is kept in examples/alloy)"],
                  minutes="640",
                  report=lambda: _mod("run_alloy").write_table(),
                  tables=["alloy/table.md"]),
        Benchmark("structures",
                  "structures that are not molecules -- crystals, layers, chains and metal "
                  "particles -- written in six file formats and read back: what each format "
                  "keeps of the names, targets, periodic directions, atoms and periodic "
                  "channels, and how fast each is read (plan item NT1)",
                  "run_structures.py", "structures",
                  compute=[["--stage", "formats"], ["--stage", "speed"]],
                  minutes="5",
                  report=lambda: _mod("run_structures").report(),
                  tables=["structures/table.md"]),
        Benchmark("particles",
                  "particles of thousands of atoms: how the cost of the neighbour list, the "
                  "periodic autocorrelation and the overlap kernel grows with the number of "
                  "atoms of copper clusters and carbon nanotubes, and a model of the EMT energy "
                  "of 150 metal particles against linear regressions on the size, the "
                  "coordination number and the numbers of neighbours in four lattice shells "
                  "(plan item NT2)",
                  "run_particles.py", "particles",
                  compute=[["--stage", "scaling"], ["--stage", "property"], ["--stage", "counts"]],
                  minutes="5",
                  report=lambda: _mod("run_particles").report(),
                  tables=["particles/table.md"]),
        Benchmark("shape",
                  "size and shape as descriptors of a structure: the surface atoms, diameters "
                  "and aspect ratios against answers known without them, and the five size "
                  "and shape descriptors beside the periodic autocorrelation on the EMT energy "
                  "of 150 metal particles, with folds that hold out whole geometries (plan item "
                  "NT3)",
                  "run_shape.py", "shape",
                  compute=[["--stage", "geometry"], ["--stage", "model"]],
                  minutes="4",
                  report=lambda: _mod("run_shape").report(),
                  tables=["shape/table.md"]),
        Benchmark("nanotubes",
                  "item M1 measured on 147 carbon nanotubes with tight-binding band gaps: "
                  "the chain kernel on one cell and on three, a tube and its mirror image, and "
                  "whether the distances see the diameter and the metallic character (plan item "
                  "NT4)",
                  "run_nanotubes.py", "nanotubes",
                  compute=[["--stage", "build"], ["--stage", "checks"], ["--stage", "model"]],
                  minutes="25",
                  report=lambda: _mod("run_nanotubes").report(),
                  tables=["nanotubes/table.md"]),
        Benchmark("ligand_shells",
                  "the surface kernel on the surface of a particle: a flat core against the flat "
                  "kernel, turning the particle, the limit of a large sphere, and 216 generated "
                  "ligand shells on gold icosahedra against the plain autocorrelation (plan item "
                  "NT5)",
                  "run_ligand_shells.py", "ligand_shells",
                  compute=[["--stage", "checks"], ["--stage", "model"]],
                  minutes="12",
                  report=lambda: _mod("run_ligand_shells").report(),
                  tables=["ligand_shells/table.md"]),
        Benchmark("core_fields",
                  "fields of where an atom sits: the coordination number, the generalized "
                  "coordination number and the exposure checked against ASE and published "
                  "values, and measured on the 150 particles of item NT2 and on 360 particles of "
                  "two metals against counts of neighbours (plan item NT6)",
                  "run_core_fields.py", "core_fields",
                  compute=[["--stage", "checks"], ["--stage", "single"], ["--stage", "alloys"]],
                  minutes="8",
                  report=lambda: _mod("run_core_fields").report(),
                  tables=["core_fields/table.md"]),
        Benchmark("particle_sites",
                  "site-resolved models on particles: OH binding at every surface site of 48 "
                  "Pt and Au particles computed with UMA, the site profile with and without the "
                  "core fields against the generalized coordination number and counts, the "
                  "strongest site of an unseen particle, numbers of the site that come close to "
                  "the profile (tutorial 32), and a whole-particle model read site by site "
                  "(plan item NT7)",
                  "run_particle_sites.py", "particle_sites",
                  compute=[["--stage", "checks"], ["--stage", "model"],
                           ["--stage", "references"], ["--stage", "decomposition"]],
                  minutes="150",
                  report=lambda: _mod("run_particle_sites").report(),
                  tables=["particle_sites/table.md"]),
        Benchmark("threebody",
                  "three atoms at a time: the triangle around every atom of a cell and the "
                  "signed volume that separates a mirror image, measured on a pair of "
                  "structures a distance histogram cannot tell apart, on three Matbench tasks "
                  "and on the 2DMD defect series where the arrangement is the signal",
                  "run_threebody.py", "threebody", compute=[[]],
                  minutes="90",
                  report=lambda: _mod("run_threebody").report(),
                  tables=["threebody/table.md"]),
        Benchmark("prototypes",
                  "inverse design on prototypes: a candidate generator over a prototype cell, a "
                  "test for which candidates are the same structure, and a loop that proposes, "
                  "computes and refits -- measured on a published pool of perovskites, on the "
                  "2DMD defect series, with the model's ranking ability beside it, and as a "
                  "closed loop with a calculator; the same loop with a model that needs no field as the "
                  "reference (stage cheap)",
                  "run_prototypes.py", "prototypes", compute=[[], ["--stage", "cheap"]],
                  minutes="75",
                  report=lambda: _mod("run_prototypes").report(),
                  tables=["prototypes/table.md"]),
        Benchmark("fieldae",
                  "a decoder of pseudo-atoms against kernel PCA: can a nonlinear autoencoder "
                  "reconstruct a molecular field, and is its error an applicability domain "
                  "(needs PyTorch and the stored COMPAS-1D kernels of the compas benchmark)",
                  "run_fieldae.py", "fieldae", compute=[[]],
                  minutes="90",
                  report=lambda: _mod("run_fieldae").report(),
                  tables=["fieldae/table.md"]),
        Benchmark("fieldae_versions",
                  "the three other versions of the field autoencoder (plan item E11): a "
                  "denoising one judged by a model on its decoded fields, a variational one "
                  "judged by its prior samples and by steps along the gradient of a fitted "
                  "model, and the code as one more kernel view with 200 and 1,000 labels, "
                  "with two controls that use no autoencoder (needs PyTorch, the stored "
                  "COMPAS-1D kernels of the compas benchmark, and the fields of the fieldae "
                  "benchmark, which it builds if they are missing)",
                  "run_fieldae_versions.py", "fieldae_versions",
                  compute=[["--stage", "noise"], ["--stage", "train"], ["--stage", "gate_ii"],
                           ["--stage", "gate_iii"], ["--stage", "gate_iv"]],
                  # measured on four threads: 5 minutes for the corrupted copies, about 100 for
                  # the five autoencoders (150 epochs each), 21 for the decoded kernels of the
                  # denoising test, 76 for the prior samples and the 20 steering steps, 11 for
                  # the label draws
                  minutes="215",
                  report=lambda: _write_table("fieldae_versions",
                                              _mod("run_fieldae_versions").write_table()),
                  tables=["fieldae_versions/table.md"]),
        Benchmark("gauss_view",
                  "a Gaussian kernel added to the field kernel as one more view, with the "
                  "weights set by the evidence and no width searched, against the linear "
                  "kernel and the searched Gaussian layer, on eight logP, solubility, "
                  "boiling-point and vapour-pressure sets with 100, 300 and 1,000 labels "
                  "(reads the field features that the logp, solubility, boiling and vapour "
                  "benchmarks keep in benchmarks/cache)",
                  "run_gauss_view.py", "gauss_view", compute=[[]],
                  # the cached features are not in the repository, so a reproduction run
                  # cannot start it
                  needs="features",
                  # measured on one thread: 16 minutes, most of it in the draws of the sets
                  # with 1,000 labels
                  minutes="16",
                  report=lambda: _write_table("gauss_view",
                                              _mod("run_gauss_view").write_table()),
                  tables=["gauss_view/table.md"]),
        Benchmark("kernel_layer",
                  "the kernel layer against cheap models (tutorial 37): linear, Gaussian with a "
                  "searched width, mixed and arc-cosine layers on the field kernel, against the "
                  "nearest neighbour, the k nearest neighbours and a count kernel with and "
                  "without the mixed layer, on seven cyclodextrin guest tables (cross-validation) "
                  "and the eight large sets of gauss_view with 100, 300 and 1,000 labels, and "
                  "what four ways to choose the layer lose against the best layer of each case "
                  "(the large sets read the field features that the logp, solubility, boiling "
                  "and vapour benchmarks keep in benchmarks/cache)",
                  "run_kernel_layer.py", "kernel_layer",
                  compute=[["--hosts"], ["--labels"], ["--width"]],
                  # the cached features are not in the repository, so a reproduction run
                  # cannot start it
                  needs="features",
                  # measured on one thread: 1.5 hours for the seven guest tables (the largest,
                  # 1,162 guests, takes 71 minutes), 2 hours for the large sets (the sets with
                  # 1,000 labels take most of it), 12 minutes for the width check
                  minutes="225",
                  report=lambda: _mod("run_kernel_layer").report(),
                  tables=["kernel_layer/table.md"]),
        Benchmark("solvent",
                  "is a ligand's water worth a field of its own",
                  "run_solvent.py", "solvent", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_solvent").report(path=_r("solvent/table.md")),
                  tables=["solvent/table.md"]),
        Benchmark("md",
                  "does a ligand's trajectory in its pocket beat its crystal pose",
                  "run_md.py", "md",
                  compute=[[], ["--normalisation"], ["--docked"]],
                  minutes="20",
                  report=lambda: _mod("run_md").report(path=_r("md/table.md")),
                  tables=["md/table.md"]),
        Benchmark("trajectory",
                  "a simulation read as a conformational ensemble: what the thinning loses",
                  "run_trajectory.py", "trajectory", compute=[[]],
                  minutes="15",
                  report=lambda: _mod("run_trajectory").report(path=_r("trajectory/table.md")),
                  tables=["trajectory/table.md"]),
        Benchmark("xtb",
                  "a cheap quantum stage over many series: does a GFN2-xTB field help any of "
                  "them",
                  "run_xtb.py", "xtb", compute=[[]],
                  needs="xtb", minutes="90",
                  report=lambda: _mod("run_xtb").report(path=_r("xtb/table.md")),
                  tables=["xtb/table.md"]),
        Benchmark("nystrom", "can a low-rank kernel reproduce the exact model",
                  "run_nystrom.py", "nystrom", compute=[[]],
                  minutes="10",
                  report=lambda: _mod("run_nystrom").write_table(_r("nystrom")),
                  tables=["nystrom/table.md"]),
        Benchmark("tasks", "seven endpoints at once, and one that was never measured",
                  "run_tasks.py", "tasks", compute=[[]],
                  minutes="60",
                  report=lambda: _mod("run_tasks").report(_r("tasks")),
                  tables=["tasks/table.md"]),
        Benchmark("screening", "screening measured against inactives that were measured too",
                  "run_screening.py", "screening", compute=[[]],
                  minutes="40",
                  report=lambda: _mod("run_screening").report(_r("screening")),
                  tables=["screening/table.md"]),
        Benchmark("mixing", "a posterior over the field weights, and what it is right about",
                  "run_mixing.py", "mixing", compute=[[]],
                  minutes="30",
                  report=lambda: _mod("run_mixing").report(_r("mixing")),
                  tables=["mixing/table.md"]),
        Benchmark("pooled_mixing", "the field weights of a series learned from the other "
                  "series (a prior pooled across the Mittal sets)",
                  "run_pooled_mixing.py", "pooled_mixing", compute=[[]],
                  minutes="40",
                  report=lambda: _mod("run_pooled_mixing").report(_r("pooled_mixing")),
                  tables=["pooled_mixing/table.md"]),
        Benchmark("transfer", "does the co-field cosine say whether the SAR transfers",
                  "run_transfer.py", "transfer", compute=[[]],
                  minutes="15",
                  report=lambda: _mod("run_transfer").report(_r("transfer")),
                  tables=["transfer/table.md"]),
        Benchmark("kcca", "what the field sees that the fingerprint does not (kernel CCA)",
                  "run_kcca.py", "kcca", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_kcca").report(_r("kcca")),
                  tables=["kcca/table.md"],
                  readme=["What the field sees that a fingerprint does not"]),
        Benchmark("kcca_quantum", "what the quantum fields see that shape and charge do not",
                  "run_kcca_quantum.py", "kcca_quantum", compute=[[]],
                  minutes="40",
                  report=lambda: _mod("run_kcca_quantum").report(_r("kcca_quantum")),
                  tables=["kcca_quantum/table.md"],
                  readme=["What the field sees that a fingerprint does not"]),
        Benchmark("kcca_pocket", "what the ligand field carries that its pocket contacts do not",
                  "run_kcca_pocket.py", "kcca_pocket", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_kcca_pocket").report(_r("kcca_pocket")),
                  tables=["kcca_pocket/table.md"],
                  readme=["What the field sees that a fingerprint does not"]),
        Benchmark("design", "would the design loop have suggested the right substituent",
                  "run_design.py", "design", compute=[[]],
                  minutes="25",
                  report=lambda: _mod("run_design").report(_r("design")),
                  tables=["design/table.md"]),
        Benchmark("active", "which molecule to make next, against picking at random",
                  "run_active.py", "active", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_active").report(_r("active")),
                  tables=["active/table.md"]),
        Benchmark("active_cheap", "is a model needed to find an active, against rules with none",
                  "run_active_cheap.py", "active_cheap", compute=[[]],
                  minutes="3",
                  report=lambda: _mod("run_active_cheap").report(),
                  tables=["active_cheap/table.md"]),
        Benchmark("cofield_error", "does the co-field error bar know which lobes are real",
                  "run_cofield_error.py", "cofield_error", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_cofield_error").report(_r("cofield_error")),
                  tables=["cofield_error/table.md"]),
        Benchmark("errorpred", "what knows when a prediction is bad",
                  "run_errorpred.py", "errorpred", compute=[[]],
                  minutes="15",
                  report=lambda: _mod("run_errorpred").report(_r("errorpred")),
                  tables=["errorpred/table.md"]),
        Benchmark("gntk", "the graph neural tangent kernel of the bond graph as a kernel view "
                  "under the weights of the evidence, against the fields alone and against the "
                  "fields with the invariant kernel, on the eight Sutherland sets",
                  "run_gntk.py", "gntk", compute=[[]],
                  minutes="10",
                  report=lambda: _write_table(
                      "gntk", _mod("run_gntk").report(_r("gntk"))),
                  tables=["gntk/table.md"]),
        Benchmark("gntk_compas",
                  "the same view on a random subset of 2,000 molecules of COMPAS-1D",
                  "run_gntk.py", "gntk_compas", compute=[["--compas"]],
                  minutes="130",
                  report=lambda: _write_table(
                      "gntk_compas", _mod("run_gntk").report(_r("gntk_compas"))),
                  tables=["gntk_compas/table.md"]),
        Benchmark("band",
                  "a vibrational band as a local target: the carbonyl stretch of substituted "
                  "benzoic acids from the field around the carbonyl carbon, against the "
                  "atom-centred count and a linear regression on the Hammett constant, with "
                  "the co-field at the ring positions, with one indicator field per atom "
                  "type on folds that hold out whole acids or whole substituents, and with "
                  "GFN2-xTB charges in the electrostatic field",
                  "run_band.py", "band", compute=[[]],
                  minutes="8",
                  report=lambda: _mod("run_band").report(_r("band")),
                  tables=["band/table.md"]),
        Benchmark("spectra",
                  "a spectrum as a one-dimensional field: the calculated X-ray and neutron "
                  "powder patterns of the 1,265 Matbench phonon crystals as the sample, "
                  "against the structural kernel, the composition and the pair distribution "
                  "function on the Matbench folds, the pattern as one more kernel beside the "
                  "structure, and the co-spectrum (reads the task file that matbench_phonons "
                  "downloads)",
                  "run_spectra.py", "spectra", compute=[["--force"]],
                  minutes="210",
                  report=lambda: _mod("run_spectra").report(),
                  tables=["spectra/table.md"]),
        Benchmark("spectra_ir",
                  "an infrared spectrum as the sample: the computed stick spectra of the 189 "
                  "benzoic acids against the Hammett constant, with whole acids and whole "
                  "substituents held out, against the atom-centred counts, a linear "
                  "regression on the carbonyl band and the structural kernels, the spectrum "
                  "joined with the structure, and the co-spectrum read by region",
                  "run_spectra_ir.py", "spectra_ir", compute=[[]],
                  minutes="50",
                  report=lambda: _mod("run_spectra_ir").report(),
                  tables=["spectra_ir/table.md"]),
        Benchmark("spectra_bridge",
                  "the spectrum as the bridge: an infrared spectrum of a second level of "
                  "theory (GFN2-xTB, and a second density functional) has to find its own "
                  "acid among the ORCA spectra of the 189 benzoic acids, with the settings "
                  "fitted on half of the substituents; a control for the start geometry "
                  "(needs xtb); and a kernel canonical correlation analysis of a structural "
                  "kernel and the spectrum kernel on held-out substituents; and against the "
                  "searches a spectroscopist would use: binned spectra and a peak-table search",
                  "run_spectra_bridge.py", "spectra_bridge", compute=[[]],
                  minutes="16",
                  report=lambda: _mod("run_spectra_bridge").report(),
                  tables=["spectra_bridge/table.md"]),
        Benchmark("spectra_measured",
                  "a measured infrared spectrum against other measured spectra of the same "
                  "compounds: 2,079 spectra of the Chemotion IR set, the compound of a query "
                  "ranked among 1,912 compounds by the plain kernel, by the kernel of the "
                  "spectra with their mean taken off and by the kernel of the slopes, form "
                  "and width chosen on half of the compounds (the set is CC BY-SA 4.0 and is "
                  "not in the repository: prepare_chemotion_ir.py downloads 47.5 MB into "
                  "benchmarks/cache)",
                  "run_spectra_measured.py", "spectra_measured", compute=[[]],
                  prepare=["prepare_chemotion_ir.py"],
                  minutes="1",
                  report=lambda: _mod("run_spectra_measured").report(),
                  tables=["spectra_measured/table.md"]),
        Benchmark("spectra_computed",
                  "a measured infrared spectrum against a library of computed spectra: the "
                  "measured Chemotion IR spectra as queries, one GFN2-xTB spectrum for each "
                  "of 1,645 candidate compounds as the library, 1,680 settings of the kernel "
                  "chosen on half of the compounds (needs xtb for the library: "
                  "prepare_chemotion_xtb.py, 81 minutes, kept in benchmarks/cache); then "
                  "the GFN2-xTB library against a B97-3c library on the 230 compounds with "
                  "at most 25 atoms (needs ORCA for that library: prepare_chemotion_dft.py, "
                  "13.5 hours with 14 jobs, kept in benchmarks/cache)",
                  "run_spectra_computed.py", "spectra_computed", compute=[[], ["--subset"]],
                  prepare=["prepare_chemotion_ir.py", "prepare_chemotion_xtb.py --jobs 14",
                           "prepare_chemotion_dft.py --jobs 14"],
                  minutes="17",
                  report=lambda: _mod("run_spectra_computed").report(),
                  tables=["spectra_computed/table.md"]),
        Benchmark("polymer_ir",
                  "a measured spectrum and a measured property of the same materials: 860 "
                  "infrared spectra of 131 polymers and their glass transition temperature, "
                  "whole polymers held out, the spectrum against a fingerprint and the "
                  "element counts of the monomer, and the leak of the identity (the zip of "
                  "3.5 MB, Zenodo 16024594, is not in the repository: it goes into "
                  "benchmarks/cache/bath_polymer_ir/download/ and prepare_polymer_ir.py "
                  "extracts it)",
                  "run_polymer_ir.py", "polymer_ir", compute=[[]],
                  prepare=["prepare_polymer_ir.py"],
                  minutes="4",
                  report=lambda: _mod("run_polymer_ir").report(),
                  tables=["polymer_ir/table.md"]),
        Benchmark("polymer_props",
                  "the polymer infrared spectra against the other properties of the table of the "
                  "same set: Tm (with and without a stated uncertainty), Td, tensile strength, "
                  "Young's modulus and the permeability of CO2 and O2, whole polymers held out "
                  "(the values look like model output; needs the zip of polymer_ir)",
                  "run_polymer_props.py", "polymer_props", compute=[[]],
                  prepare=["prepare_polymer_ir.py"],
                  minutes="1",
                  report=lambda: _mod("run_polymer_props").report(),
                  tables=["polymer_props/table.md"]),
        Benchmark("mixtures",
                  "mixtures and quantification: mixtures of four components synthesised from "
                  "the computed spectra of the benzoic acids and from the measured Chemotion "
                  "IR spectra, with a varying total amount, a baseline and noise; the "
                  "amounts and the fractions from kernel ridge on the linear kernel, against "
                  "PLS on the same rows and a least-squares fit with the pure spectra; a "
                  "bent calibration curve and a baseline that the fit never saw (the "
                  "measured part needs prepare_chemotion_ir.py)",
                  "run_mixtures.py", "mixtures", compute=[[]],
                  minutes="11",
                  report=lambda: _mod("run_mixtures").report(),
                  tables=["mixtures/table.md"]),
        Benchmark("tablet_nonlinear",
                  "a nonlinear layer on measured mixtures: the amount of the active ingredient "
                  "of 655 tablets on two near-infrared spectrometers from PLS, kernel ridge on "
                  "the linear kernel and kernel ridge with a Gaussian layer, ten repeats of "
                  "five folds with intervals corrected for repeated folds, two ranges and a "
                  "planted bend of the spectra (the set is not in the repository: "
                  "prepare_calibration_transfer.py downloads 6.5 MB into benchmarks/cache)",
                  "run_tablet_nonlinear.py", "tablet_nonlinear", compute=[[]],
                  prepare=["prepare_calibration_transfer.py"],
                  minutes="25",
                  report=lambda: _mod("run_tablet_nonlinear").report(),
                  tables=["tablet_nonlinear/table.md"]),
        Benchmark("calibration_transfer",
                  "a model fitted on one instrument reads the spectra of another: 80 corn "
                  "samples on three near-infrared spectrometers and 655 tablets on two; what "
                  "differs between the instruments; PLS and kernel ridge on the same rows, "
                  "the target read as measured, with each instrument centred, with the shift "
                  "fitted, and with transfer standards (piecewise direct standardisation); "
                  "a simulated difference in resolution and the matched widths; a correction of every "
                  "spectrum by itself (SNV, MSC) as the reference (the two "
                  "sets are not in the repository: prepare_calibration_transfer.py downloads "
                  "6.5 MB into benchmarks/cache)",
                  "run_calibration_transfer.py", "calibration_transfer", compute=[[], ["--scatter"]],
                  prepare=["prepare_calibration_transfer.py"],
                  minutes="36",
                  report=lambda: _mod("run_calibration_transfer").report(),
                  tables=["calibration_transfer/table.md"]),
        Benchmark("transfer_parts",
                  "two open parts of calibration transfer on the corn and tablet sets: the "
                  "error of a centred batch against the number of target samples, with a "
                  "formula for it and PLS with transfer standards as the reference; and "
                  "corrections from the glass standards of the corn set against corn "
                  "standards (the sets are not in the repository: "
                  "prepare_calibration_transfer.py downloads 6.5 MB into benchmarks/cache)",
                  "run_transfer_parts.py", "transfer_parts", compute=[[]],
                  prepare=["prepare_calibration_transfer.py"],
                  minutes="11",
                  report=lambda: _mod("run_transfer_parts").report(),
                  tables=["transfer_parts/table.md"]),
        Benchmark("butter_transfer",
                  "calibration transfer on a real pair that differs in resolution: 99 "
                  "butters on a benchtop and three handheld near-infrared instruments, "
                  "moisture, fat and fatty acids, the fitted difference in width, centring "
                  "against transfer standards, and matched widths (the file is not in the "
                  "repository: Butter database.xlsx, 985 kB, from "
                  "researchdata.cab.unipd.it/1890, goes into benchmarks/cache/butter_nir/ as "
                  "Butter_database.xlsx)",
                  "run_butter_transfer.py", "butter_transfer", compute=[[]],
                  minutes="22",
                  report=lambda: _mod("run_butter_transfer").report(),
                  tables=["butter_transfer/table.md"]),
        Benchmark("butter_width",
                  "why matching the fitted widths hurts on the butter set: a fraction of the "
                  "fitted width (0, 0.25, 0.5, 0.75, 1), the error against no step, the "
                  "likeness of one butter on two instruments, and a control against the first "
                  "test (needs the file of butter_transfer)",
                  "run_butter_width.py", "butter_width", compute=[[]],
                  minutes="1",
                  report=lambda: _mod("run_butter_width").report(),
                  tables=["butter_width/table.md"]),
        Benchmark("butter_standards",
                  "can 8 transfer standards choose the fraction of the fitted width on the "
                  "butter set: one rule from the cosine of the slopes of the standards, one "
                  "from their error, the limit with the test errors, and a comparison with PLS "
                  "with PDS (needs the file of butter_transfer)",
                  "run_butter_standards.py", "butter_standards", compute=[[]],
                  minutes="2",
                  report=lambda: _mod("run_butter_standards").report(),
                  tables=["butter_standards/table.md"]),
        Benchmark("butter_rule_l",
                  "rule L of the transfer standards on 40 new splits, with 8 and 16 standards, "
                  "and with the standards in or out of the model that scores them, with a "
                  "control on the splits of the first run (needs the file of butter_transfer)",
                  "run_butter_rule_l.py", "butter_rule_l", compute=[[]],
                  minutes="5",
                  report=lambda: _mod("run_butter_rule_l").report(),
                  tables=["butter_rule_l/table.md"]),
        Benchmark("butter_more_standards",
                  "rule L of the transfer standards with 8, 16, 24, 32 and 48 standards on 40 "
                  "new splits, with the standards in or out of the model that scores them, with "
                  "a control on the splits of the first run (needs the file of butter_transfer)",
                  "run_butter_more_standards.py", "butter_more_standards", compute=[[]],
                  minutes="12",
                  report=lambda: _mod("run_butter_more_standards").report(),
                  tables=["butter_more_standards/table.md"]),
        Benchmark("fluorescence",
                  "spectra with two axes: fluorescence maps of 110 honeys (four botanical "
                  "origins, and six false honeys against the real ones) and of 24 olive "
                  "oils during ageing (the absorbance and the class of the regulation, "
                  "whole oils held out), the kernel of the broadened maps against PLS on "
                  "the map in one row; simulated peak lists whose peaks move, the "
                  "closed-form kernel against PLS-DA on bins (the two sets are not in the "
                  "repository: prepare_fluorescence.py downloads 77 MB into "
                  "benchmarks/cache)",
                  "run_fluorescence.py", "fluorescence", compute=[[]],
                  prepare=["prepare_fluorescence.py"],
                  minutes="33",
                  report=lambda: _mod("run_fluorescence").report(),
                  tables=["fluorescence/table.md"]),
        Benchmark("tomato_cosy",
                  "spectra with two axes, a measured set of peak lists: 36 tomato "
                  "extracts as 2D proton correlation maps at 500 and 700 MHz (MetaboLights "
                  "MTBLS131 and MTBLS132), the stage of development with whole trusses "
                  "held out, the kernel of the peak lists against PLS-DA on bins, a null "
                  "run, and a model fitted at one field and used at the other (the files "
                  "are not in the repository: the archives are downloaded by hand from "
                  "MetaboLights into benchmarks/cache/MTBLS131 and MTBLS132, "
                  "prepare_tomato.py reads them)",
                  "run_tomato_cosy.py", "tomato_cosy", compute=[[]],
                  prepare=["prepare_tomato.py"],
                  minutes="5",
                  report=lambda: _mod("run_tomato_cosy").report(),
                  tables=["tomato_cosy/table.md"]),
        Benchmark("mutants",
                  "a point mutant of a protein as a difference field in the frame of the "
                  "mutated residue: the change of folding free energy of single substitutions "
                  "in four small domains of the mega-scale set of Tsuboyama et al. (2023), "
                  "against the change of residue volume, hydropathy and charge, with whole "
                  "positions and then whole domains held out (the structures are not in the "
                  "repository: make_mutant_examples.py --build writes them with PDBFixer and "
                  "OpenMM into benchmarks/cache, at about twenty seconds each); a second "
                  "stage, from the wild-type structures alone and on every position, gives the "
                  "count of atoms around the site a nonlinear model as well",
                  "run_mutants.py", "mutants", compute=[[], ["--sites"]],
                  prepare=["../examples/make_mutant_examples.py --build",
                           "run_mutants.py --prepare"],
                  minutes="50",
                  report=lambda: _mod("run_mutants").report(),
                  tables=["mutants/table.md"]),
        Benchmark("site_fields",
                  "can a field of a protein site beat a count of its neighbours (plan item "
                  "PP3): the five field kernels of the surroundings each with its own weight, "
                  "raw and cosine-normalised, the anisotropy of the fields in the residue frame "
                  "and the fields at anchored points, against one count of atoms, the burial "
                  "columns of PP1 and the solvent-accessible area of the wild-type residue, on "
                  "the 280 positions of the mega-scale domains with segments and domains held "
                  "out",
                  "run_site_fields.py", "site_fields", compute=[[]],
                  minutes="75",
                  report=lambda: _mod("run_site_fields").write_table(_r("site_fields")),
                  tables=["site_fields/table.md"]),
        Benchmark("strain",
                  "the strain a point mutation leaves (plan item PP4): the force-field energy "
                  "of every built mutant against the wild type relaxed in the same way at the "
                  "same position, split into the residue, its surroundings and their "
                  "interaction, as a description of the site next to one count of atoms, the "
                  "solvent-accessible area and the field of the surroundings (the structures "
                  "are those of the mutants benchmark, in benchmarks/cache)",
                  "run_strain.py", "strain", compute=[["--compute"]], needs="openmm",
                  prepare=["../examples/make_mutant_examples.py --build",
                           "run_mutants.py --prepare"],
                  minutes="20",        # measured: 6.5 for stage 1, 13 for stage 2
                  report=lambda: _mod("run_strain").write_table(_r("strain")),
                  tables=["strain/table.md"]),
        Benchmark("new_proteins",
                  "does a description of a protein site carry to a protein the model has not "
                  "seen (plan item PP2): 24 domains of the mega-scale set, four substitutions "
                  "per position, whole domains held out; the substitution columns, one count "
                  "of atoms, the solvent-accessible area and the field of the surroundings, "
                  "then the energy of the built mutants (the build writes about 12,000 "
                  "structures into benchmarks/cache)",
                  "run_new_proteins.py", "new_proteins", compute=[["--build"]],
                  needs="openmm",
                  minutes="600",        # measured: 350 building, 193 and 108 fitting
                  report=lambda: _mod("run_new_proteins").write_table(_r("new_proteins")),
                  tables=["new_proteins/table.md"]),
        Benchmark("site_cofield",
                  "the co-field around a generic residue (plan item PP5): the field of the "
                  "surroundings of 1,597 positions of 24 domains in the residue frame, the map "
                  "of where protein atoms make a substitution more or less destabilising, its "
                  "noise mask, its agreement between two halves of the proteins against the "
                  "frame alone, and the maps of classes of substitutions (the position kernel "
                  "comes from new_proteins, which keeps it in benchmarks/cache)",
                  "run_site_cofield.py", "site_cofield", compute=[[]],
                  minutes="75",        # 8 with the position kernel of new_proteins cached
                  report=lambda: _mod("run_site_cofield").write_table(_r("site_cofield")),
                  tables=["site_cofield/table.md"]),
        Benchmark("binding",
                  "binding, not folding (plan item PP6): every single substitution of SKEMPI "
                  "2.0 with two numeric affinities, the deposited complexes, whole complexes "
                  "and whole families of complexes held out; counts of atoms, the buried "
                  "area, the field of the surroundings and the field of the partner alone",
                  "run_binding.py", "binding", compute=[["--prepare"]],
                  needs="openmm",
                  prepare=["run_binding.py --fetch"],
                  minutes="90",         # measured: 8 preparing, 15 the context kernel, 63 fits
                  report=lambda: _mod("run_binding").write_table(_r("binding")),
                  tables=["binding/table.md"]),
        Benchmark("crowns",
                  "a host series in the frame of its cavity (plan item SC5): log K of Na+ and "
                  "K+ for 79 crown ethers and cryptands in methanol, the fields in the cavity "
                  "frame against counts read from the formula and contacts read from the "
                  "complex, the selectivity by three routes, and the co-field read in cylinder "
                  "coordinates of the frame",
                  "run_crowns.py", "crowns", compute=[[]],
                  minutes="3",          # measured: 2.7; the geometries are in the repository
                  report=lambda: _mod("run_crowns").write_table(_r("crowns")),
                  tables=["crowns/table.md"]),
        Benchmark("featuriser",
                  "CMF as a featuriser (plan item ND1): the kernel as a vector for a ridge "
                  "regression, a multilayer network and a random forest, against the CMF "
                  "kernel model and the QSPR Neural Device, alone and joined, on COMPAS-1D "
                  "and the eight Sutherland sets (the device's predictions and collectors are "
                  "kept in the repository; --stage device remakes them and needs the device "
                  "project; COMPAS needs the stored kernels of the compas benchmark)",
                  "run_featuriser.py", "featuriser",
                  compute=[["--stage", "reference"], ["--stage", "models"]],
                  minutes="160",       # measured: 85 the CMF models of the five COMPAS
                                       # splits, 50 their learners, 25 the Sutherland sets
                  report=lambda: _mod("run_featuriser").write_table(),
                  tables=["featuriser/table.md"]),
        Benchmark("learnable",
                  "a learnable CMF layer (plan item ND2): the attenuation and the weight of "
                  "every field trained by gradient through the closed-form ridge solution, "
                  "against the grid search, and a multilayer network trained with the layer, "
                  "on COMPAS-1D and the eight Sutherland sets, with the splits and the device "
                  "collectors of the featuriser benchmark (needs PyTorch; the minutes are with "
                  "a GPU, and COMPAS-1D was not timed on a processor alone)",
                  "run_learnable.py", "learnable",
                  compute=[["--stage", "pack"], ["--stage", "ridge"], ["--stage", "network"],
                           ["--stage", "cofield"]],
                  minutes="745",       # measured: 516 the closed-form models of the five
                                       # COMPAS splits, 43 those of the Sutherland sets, 109
                                       # the networks, 73 the co-field maps; the packing
                                       # takes a few minutes and was not timed
                  report=lambda: _mod("run_learnable").write_table(),
                  tables=["learnable/table.md"]),
        Benchmark("device",
                  "the co-field as an atom feature of a network that sums over the atoms "
                  "(plan item ND14c): the co-field of the ridge regression on the fields, "
                  "read at every atom, as input of a network on every atom with a sum and a "
                  "second network, against that ridge regression, against the same network "
                  "on the field weights of the atoms and on their coordinates, and against "
                  "the QSPR Neural Device with the co-field as atom sensors, on COMPAS-1D "
                  "and the eight Sutherland sets with the splits of the featuriser benchmark "
                  "(needs PyTorch and the packed atoms of the learnable benchmark; the "
                  "minutes are with a GPU; the runs of the device are kept in the "
                  "repository, and --stage device remakes them and needs the device project)",
                  "run_device.py", "device",
                  compute=[["--stage", "features"], ["--stage", "own"]],
                  minutes="330",       # measured: 27 the co-field values of the five COMPAS
                                       # splits, 244 their 25 networks, 1.5 and 58 the same
                                       # for the 80 Sutherland splits
                  report=lambda: _mod("run_device").write_table(),
                  tables=["device/table.md"]),
        Benchmark("device_hops",
                  "the co-field as an atom feature on lithium hops (plan item ND14c): the "
                  "co-field of the best kernel model of the litraj benchmark, read at every "
                  "atom of the environment of a hop, as input of the same network, against "
                  "the ridge regression on the same fields, on 1,801 hops with ten folds "
                  "that hold out structures (needs PyTorch; the minutes are with a GPU for "
                  "the networks)",
                  "run_device_hops.py", "device_hops",
                  compute=[["--stage", "kernel"], ["--stage", "features"], ["--stage", "own"]],
                  prepare=["prepare_litraj.py --fetch"],
                  minutes="96",        # measured: 23 the kernel, 14.5 the co-field values
                                       # (eight processes), 58 the 50 networks
                  report=lambda: _mod("run_device_hops").write_table(),
                  tables=["device_hops/table.md"]),
        Benchmark("amplitudes",
                  "the atom amplitudes of the fields from a network on the atoms (plan item "
                  "ND14a): a network with shared weights on every atom of the molecular graph "
                  "corrects the fixed amplitude of every field, and is trained end to end "
                  "through the closed-form ridge solution of the kernel model, against the "
                  "fixed amplitudes inside the same kernel, with and without message passing "
                  "and with and without the Gaussian kernel layer, on COMPAS-1D and the eight "
                  "Sutherland sets with the splits of the learnable benchmark (needs PyTorch "
                  "and the packed atoms of the learnable benchmark; the minutes are with a GPU)",
                  "run_amplitudes.py", "amplitudes",
                  compute=[["--stage", "pack"], ["--stage", "train"], ["--stage", "reading"]],
                  minutes="950",       # measured: 831 the 25 trainings of the five COMPAS-1D
                                       # splits, 80 the 240 trainings of the Sutherland sets,
                                       # about 20 the reading stage
                  report=lambda: _mod("run_amplitudes").write_table(),
                  tables=["amplitudes/table.md"]),
        Benchmark("pairscore",
                  "a learned atom-pair score inside the kernel (plan item ND4b): the product "
                  "of two atom amplitudes of every field is replaced by the inner product of "
                  "two learned atom embeddings of 3 channels (and, on the first five seeds, "
                  "2 and 5 channels), so that the kernel is a sum of field kernels and stays "
                  "positive definite with one co-field per channel, against the one amplitude "
                  "per atom of plan item ND14a on the same splits, on COMPAS-1D and the eight "
                  "Sutherland sets (needs PyTorch, the packed atoms of the learnable "
                  "benchmark, the graphs and the result files of the amplitudes benchmark; "
                  "the minutes are with a GPU)",
                  "run_pairscore.py", "pairscore",
                  compute=[["--stage", "tune"], ["--stage", "train"], ["--stage", "reading"]],
                  minutes="450",       # measured: 4 the tune stage, 110 the Sutherland sets
                                       # (the gate model on ten seeds, two others on five),
                                       # 335 the five COMPAS-1D splits, 7 the reading stage
                  report=lambda: _mod("run_pairscore").write_table(),
                  tables=["pairscore/table.md"]),
        Benchmark("probetokens",
                  "learned probe tokens (plan item ND4c): a set of Gaussian probes in the "
                  "frame whose centres and widths are trained with a ridge regression on the "
                  "responses of the fields at the probes (and a second layer), against the "
                  "same probes left where they start and against the landmark molecules of "
                  "plan item ND14a on the same splits, on COMPAS-1D and the eight Sutherland "
                  "sets (needs PyTorch, the packed atoms of the learnable benchmark, the "
                  "graphs and the result files of the amplitudes benchmark; a CPU is enough)",
                  "run_probetokens.py", "probetokens",
                  compute=[["--stage", "train"]],
                  minutes="100",       # measured: 18 the Sutherland sets (ten seeds), 77 the five
                                       # COMPAS-1D splits, with the reading stage about 100
                  report=lambda: _mod("run_probetokens").write_table(),
                  tables=["probetokens/table.md"]),
        Benchmark("transformer3d",
                  "a transformer on the atoms without superposition (plan item ND4d): the "
                  "elements and the distances between atoms, with the distances as a bias of "
                  "the attention, and the mean of one number per atom as the prediction; "
                  "against the best field model of plan item ND14a, the device network of "
                  "plan item ND1, a copy of the transformer that reads bond paths and no "
                  "coordinates, and a second training with another start, on COMPAS-1D "
                  "(five splits) and the eight Sutherland sets (ten splits), with a "
                  "learning curve from 250 to 4,000 training molecules (needs PyTorch, "
                  "RDKit and the result files of the featuriser and amplitudes benchmarks; "
                  "the minutes are with a GPU that was shared with other programs)",
                  "run_transformer3d.py", "transformer3d",
                  compute=[["--stage", "pack"], ["--stage", "tune"], ["--stage", "train"],
                           ["--stage", "curve"]],
                  minutes="460",       # measured: 110 the choice of the sizes (four trainings
                                       # at once), 265 the five COMPAS-1D splits (five at
                                       # once), 40 the Sutherland sets, 47 the learning curve
                  report=lambda: _mod("run_transformer3d").write_table(),
                  tables=["transformer3d/table.md"]),
        Benchmark("fielddiffusion",
                  "a pretrained 3D diffusion model (EDM, GEOM-Drugs weights) steered in its late "
                  "steps by the gradient of the activity that a fitted CMF model predicts "
                  "(plan item ND9): 144 molecules of 41 atoms for the series DHFR, steered "
                  "against unsteered from the same noise, judged by a model fitted on the other "
                  "half of the series (needs PyTorch and the code and weights of EDM, which "
                  "prepare_edm.py downloads, 19 MB; a CPU is enough)",
                  "run_fielddiffusion.py", "fielddiffusion",
                  compute=[["--split", "0"], ["--split", "1"], ["--split", "2"]],
                  prepare=["prepare_edm.py"],
                  # measured: 113 s for an unsteered and 175 s for a steered molecule on a shared
                  # CPU, 144 molecules, so 5.8 hours of computation; the three splits ran at the
                  # same time and took about 4 hours
                  minutes="350",
                  report=lambda: _mod("run_fielddiffusion").write_table(),
                  tables=["fielddiffusion/table.md"]),
        Benchmark("flowgen",
                  "a flow-matching generator (FlowMol3, GEOM-Drugs weights) steered by a fitted "
                  "CMF model, in two ways: the predicted end point moved in the late steps, and "
                  "the starting noise moved along the gradient carried back through the steps, "
                  "with a random-direction control (plan item ND13): 72 seeds for the series "
                  "DHFR, four arms from the same noise and jumps, judged by a model fitted on "
                  "the other half of the series (needs PyTorch with CUDA and DGL in a WSL "
                  "environment built by flowmol_env.sh, and the code and weights that "
                  "prepare_flowmol.py downloads, 68 MB; start the splits inside that environment)",
                  "run_flowgen.py", "flowgen",
                  compute=[["--split", "0"], ["--split", "1"], ["--split", "2"]],
                  prepare=["prepare_flowmol.py"], needs="flowmol",
                  minutes="540",       # measured: 3 h for the three splits together on one GPU (9 h of work)
                  report=lambda: _mod("run_flowgen").write_table(),
                  tables=["flowgen/table.md"]),
        Benchmark("densityfield",
                  "a density field from GFN2-xTB (plan item ND10): the electrons of the xtb "
                  "calculation divided over the atoms and the bond midpoints as Gaussian "
                  "charges, as a sixth field, against the fields and against the fields with "
                  "the xTB charges, with the bond sites left out, with atomic dipoles and "
                  "in the place of the electrostatic field, on the eight Sutherland series and "
                  "2,000 molecules of COMPAS-1D (needs xtb and the field kernels of the "
                  "pretrained benchmark, which it builds if they are missing)",
                  "run_densityfield.py", "densityfield",
                  compute=[["--stage", "quantum"], ["--stage", "fit"]],
                  needs="xtb",
                  # measured: 4.5 minutes for xtb on 2,000 COMPAS-1D molecules and 2 for the
                  # series, 38 for the density kernels of COMPAS-1D, 35 for its five fits,
                  # 3 for the series
                  minutes="90",
                  report=lambda: _write_table("densityfield", _mod("run_densityfield").write_table()),
                  tables=["densityfield/table.md"]),
        Benchmark("deviceview",
                  "the molecule vector of a trained device as a kernel view (plan item ND14b): "
                  "a Gaussian kernel on the 15 collectors of the QSPR Neural Device of the "
                  "featuriser benchmark, stacked under the field kernels with weights by the "
                  "evidence or a share chosen on the validation molecules, against the fields "
                  "alone and against the fields with the invariant kernel, with the "
                  "kernel-correlation check, on the eight Sutherland sets and 2,000 molecules "
                  "of COMPAS-1D (nothing is trained again; it reads the device files of the "
                  "featuriser benchmark and needs the COMPAS data of the compas benchmark)",
                  "run_deviceview.py", "deviceview",
                  compute=[["--stage", "sutherland"], ["--stage", "compas"]],
                  minutes="400",       # measured: 19 the 80 Sutherland splits; a COMPAS-1D
                                       # split took 55 to 65 with five at once, about 5 h
                                       # one after another, and 40 the kernels
                  report=lambda: _write_table(
                      "deviceview", _mod("run_deviceview").write_table()),
                  tables=["deviceview/table.md"]),
        Benchmark("pretrained",
                  "a pretrained 3D representation as a kernel view (plan item ND8): the "
                  "hidden states of the potential UMA, pooled into a rotation-invariant "
                  "vector of 384 numbers per molecule, as a Gaussian kernel stacked under the "
                  "field kernels with weights by the evidence, against the fields alone, the "
                  "fields with the invariant kernel and the fields with the graph kernel of "
                  "the gntk benchmark, with the kernel-correlation check, on the eight "
                  "Sutherland sets and 2,000 molecules of COMPAS-1D (the vectors are kept in "
                  "the repository, and --stage embed remakes them and needs the UMA "
                  "environment in WSL and a GPU; needs the COMPAS data of the compas "
                  "benchmark)",
                  "run_pretrained.py", "pretrained",
                  compute=[["--stage", "check"], ["--stage", "sutherland"],
                           ["--stage", "kernels"], ["--stage", "compas"]],
                  minutes="300",       # measured: about 90 the COMPAS-1D kernels (with other
                                       # programs running), 29 to 51 each of the five fits
                                       # there, 2 s a Sutherland variant; the model takes 10
                                       # more minutes when the vectors are made again
                  report=lambda: _write_table(
                      "pretrained", _mod("run_pretrained").write_table()),
                  tables=["pretrained/table.md"]),
        Benchmark("mlip",
                  "a machine-learned potential as a third source of geometries and charges "
                  "(plan item ND5): UMA relaxes the conformations of the eight Sutherland "
                  "series and a ridge readout of its hidden states, trained on 338 ORCA "
                  "Hirshfeld calculations, gives the charges; the five fields from the "
                  "charges, from the relaxed geometry and from both, against the Gasteiger "
                  "reference, the xTB charges and an MMFF-relaxed control, with the cost per "
                  "molecule (this runs the last stage, from the relaxed positions and charges "
                  "kept in the repository; the relaxation needs the UMA environment in WSL "
                  "and a GPU, and the xtb runs of the xtb benchmark)",
                  "run_mlip.py", "mlip",
                  compute=[["--stage", "gain"]],
                  needs="xtb", minutes="120",
                  prepare=["run_mlip.py --stage dump, then --stage relax --sets train and "
                           "--stage relax --sets ACE AChE BZR COX2 DHFR GPB THER THR (the model, "
                           "in WSL, about 2 hours with two processes on one GPU), then "
                           "--stage head"],
                  report=lambda: _write_table("mlip", _mod("run_mlip").write_table()),
                  tables=["mlip/table.md"]),
        Benchmark("posenet",
                  "a network that predicts the pose of a molecule in the frame of its series "
                  "(plan item ND6): trained on 1,227 ligands of 88 series with crystal poses "
                  "(examples/openff and examples/ross; the judged ligands removed), it places "
                  "the held-out ligands of the 16 FEP sets of the poses benchmark from one "
                  "template ligand, and the placement is refined by a short local search or, "
                  "where the network does not trust it, replaced by the full search; the "
                  "RMSD to the crystal pose, the cost per molecule and the external R2pred "
                  "against the full search of plan item C1, the model trained without any "
                  "file of the protein, and a molecule in a generated conformation; then "
                  "two checks added after the gate: the same refinement and searches of "
                  "1 to 5 restarts without the network, and the whole pipeline for molecules "
                  "in a generated conformation; then a network trained with generated "
                  "conformations, judged in both kinds of conformation, and the same with "
                  "each protein held out; then four confidence signals of the saved networks "
                  "against the confidence head (needs PyTorch; the pool and the models are "
                  "rebuilt, and the cost is the summed training time of 33 networks)",
                  "run_posenet.py", "posenet",
                  compute=[["--stage", "pool"], ["--stage", "train"], ["--stage", "judge"],
                           ["--stage", "leak"], ["--stage", "reconform"],
                           ["--stage", "loso"], ["--stage", "judge", "--tag", "loso"],
                           ["--stage", "control"], ["--stage", "generated"],
                           ["--stage", "confs"], ["--stage", "gentrain"],
                           ["--stage", "genjudge"], ["--stage", "genloso"],
                           ["--stage", "genlosojudge"], ["--stage", "trust"]],
                  minutes="1185",       # measured: 45 the pooled network, 26 to 30 each of the
                                       # 15 others (four at once on 24 threads), 25 each of the
                                       # two judging runs, 20 the control, 15 the generated
                                       # conformations, a few the rest; then 3 the conformations
                                       # of the pool, 102 the network with them (45 on a faster
                                       # machine), about 15 judging it; then 27 each of the
                                       # 16 networks without a protein (432 in all, four at
                                       # once), about 20 judging them; then 33 the signals
                  report=lambda: _write_table(
                      "posenet", _mod("run_posenet").write_table()),
                  tables=["posenet/table.md"]),
        Benchmark("fieldflow",
                  "a normalizing flow on the landmark features as the density of a series "
                  "(plan item ND12): the negative log-likelihood against the Gaussian-process "
                  "variance and the five one-class scores as an estimate of the held-out error, "
                  "for training sets of 50 to 3,200 molecules on COMPAS-1D, 2D and 3D (ten "
                  "repeats each), on the size-extrapolation splits and on the eight Sutherland "
                  "series; needs PyTorch and the COMPAS kernels of the compas benchmark",
                  "run_fieldflow.py", "fieldflow",
                  compute=[["--stage", "sweep", "--set", "1D"], ["--stage", "sweep", "--set", "2D"],
                           ["--stage", "sweep", "--set", "3D"], ["--stage", "size"],
                           ["--stage", "sutherland"]],
                  minutes="390",
                  report=lambda: _write_table(
                      "fieldflow", _mod("run_fieldflow").write_table()),
                  tables=["fieldflow/table.md"]),
        Benchmark("warped", "a monotone transform of the activity learned with the GP: q2, "
                  "coverage and width of its interval against the plain process and the "
                  "conformal interval, on the eight Sutherland sets",
                  "run_warped.py", "warped", compute=[[]],
                  minutes="35",        # measured: 34, with the warp refitted in every fold
                  report=lambda: _write_table(
                      "warped", _mod("run_warped").report(_r("warped"))),
                  tables=["warped/table.md"]),
        Benchmark("warped_mittal",
                  "the same transform on the 38 Mittal sets, 15 of them small",
                  "run_warped.py", "warped_mittal", compute=[["--mittal"]],
                  minutes="55",        # measured: 55, the warp refitted in every fold
                  report=lambda: _write_table(
                      "warped_mittal", _mod("run_warped").report(_r("warped_mittal"))),
                  tables=["warped_mittal/table.md"]),
        Benchmark("surrogate", "is the predictive standard deviation calibrated, and what "
                  "a tolerance rule does: the model as the fast level of a hierarchy, and the "
                  "same deviation on the low-rank path that never builds the n by n kernel, and "
                  "against a constant deviation",
                  "run_surrogate.py", "surrogate", compute=[[], ["--hops"], ["--low-rank"], ["--reference"]],
                  minutes="16",
                  report=lambda: _write_table(
                      "surrogate", _mod("run_surrogate").report_all(_r("surrogate"))),
                  tables=["surrogate/table.md"]),
        Benchmark("perfield", "one attenuation per field, or one shared by all of them",
                  "run_perfield.py", "perfield", compute=[[]],
                  minutes="10",
                  report=lambda: _mod("run_perfield").report(_r("perfield")),
                  tables=["perfield/table.md"]),
        Benchmark("chirality", "do the signed three-point channels add anything",
                  "run_chirality.py", "chirality", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_chirality").report(_r("chirality")),
                  tables=["chirality/table.md"]),
        Benchmark("enantiomers",
                  "can the program tell two enantiomers apart: on pairs of mirror images from "
                  "ChEMBL whose two potencies were measured in the same assay, the share of "
                  "held-out pairs whose better enantiomer is named correctly, with pairs held "
                  "out and with whole scaffolds held out, and the handedness channels built "
                  "from every centre, from the stereocentres alone and from every other centre "
                  "(the two members of a pair are exact reflections, so a description blind to "
                  "handedness names one half of them right by construction)",
                  "run_enantiomers.py", "enantiomers", compute=[[]],
                  minutes="9",
                  prepare=["../examples/make_enantiomer_examples.py"],
                  report=lambda: _mod("run_enantiomers").report(_r("enantiomers")),
                  tables=["enantiomers/table.md"]),
        Benchmark("enantiomer_ensembles",
                  "the same enantiomer pairs with each member as a set of conformations and "
                  "the second member as their reflections: the share of held-out pairs whose "
                  "better enantiomer is named when the handedness channels at the stereocentres "
                  "and the handedness channels of the whole shape are read from one "
                  "conformation or as the mean over the set, and how much each kind of channel "
                  "changes with the conformation",
                  "run_enantiomer_ensembles.py", "enantiomer_ensembles", compute=[[]],
                  minutes="45",
                  prepare=["../examples/make_enantiomer_examples.py"],
                  report=lambda: _mod("run_enantiomer_ensembles").report(
                      _r("enantiomer_ensembles")),
                  tables=["enantiomer_ensembles/table.md"]),
        Benchmark("enantiomer_potency",
                  "do handedness channels improve the potency itself on the same enantiomer "
                  "pairs: the change of q2 against the two-point kernel for the centre channels "
                  "at every centre, at the stereocentres alone, the handedness channels of the "
                  "whole shape and the last two side by side, with whole scaffolds and whole "
                  "pairs held out and five sets of folds",
                  "run_enantiomer_potency.py", "enantiomer_potency", compute=[[]],
                  minutes="12",
                  prepare=["../examples/make_enantiomer_examples.py"],
                  report=lambda: _mod("run_enantiomer_potency").report(
                      _r("enantiomer_potency")),
                  tables=["enantiomer_potency/table.md"]),
        Benchmark("enantiomer_share",
                  "how much of the kernel the handedness block should carry: the share of "
                  "the squared norm given to the block is chosen inside the training part "
                  "among 0, 0.1, 0.25 and 0.5, for the centre channels at the "
                  "stereocentres, the handedness channels of the whole shape and the two "
                  "side by side, with the change of q2 of the potency against the "
                  "two-point kernel and how often each share was chosen",
                  "run_enantiomer_share.py", "enantiomer_share", compute=[[]],
                  minutes="110",
                  prepare=["../examples/make_enantiomer_examples.py"],
                  report=lambda: _mod("run_enantiomer_share").report(
                      _r("enantiomer_share")),
                  tables=["enantiomer_share/table.md"]),
        Benchmark("eudismic",
                  "how large is the difference between two enantiomers: on the same pairs, the "
                  "error in log units of the predicted difference between the two potencies and "
                  "of its size alone (the eudismic index, the logarithm of the eudismic ratio), "
                  "with a pair as one sample and a kernel that changes sign when the two members "
                  "are exchanged, against predicting zero, a rule that reads one configuration "
                  "code, the median, and counts of atoms, stereocentres and rotatable bonds",
                  "run_eudismic.py", "eudismic", compute=[[]],
                  minutes="125",
                  prepare=["../examples/make_enantiomer_examples.py"],
                  report=lambda: _mod("run_eudismic").report(_r("eudismic")),
                  tables=["eudismic/table.md"]),
        Benchmark("structure", "is this set that set, and what are its real groups",
                  "run_structure.py", "structure", compute=[[]],
                  minutes="20",
                  report=lambda: _mod("run_structure").report(_r("structure")),
                  tables=["structure/table.md"]),
        Benchmark("ranking", "does fitting the order beat fitting the values",
                  "run_ranking.py", "ranking", compute=[["--repeats", "10"]],
                  minutes="15",
                  report=lambda: _mod("run_ranking").report(_r("ranking")),
                  tables=["ranking/table.md"]),
        Benchmark("conformal", "do the conformal intervals keep the coverage they promise",
                  "run_conformal.py", "conformal", compute=[["--repeats", "10"]],
                  minutes="5",
                  report=lambda: _mod("run_conformal").report(_r("conformal")),
                  tables=["conformal/table.md"]),
        Benchmark("herding", "kernel herding against max-min, k-medoids, pivoted Cholesky, "
                  "random choice and a pick on fingerprints: which molecules to measure first, "
                  "which to use as Nystroem "
                  "landmarks, and which solvation shells of an ensemble to keep",
                  "run_herding.py", "herding", compute=[[]],
                  # the shell stage reads the SD file that run_ensembles.py --stage file writes
                  # into benchmarks/cache; that stage also rewrites results/ensembles/file.json
                  prepare=["run_ensembles.py --stage file"],
                  minutes="4",         # measured: 61 s, 43 s and 110 s for the three stages
                  report=lambda: _mod("run_herding").report(_r("herding")),
                  tables=["herding/table.md"]),
        Benchmark("shift", "covariate shift: do density-ratio weights repair the conformal "
                  "intervals and the fit when the test molecules differ from the training ones",
                  "run_shift.py", "shift", compute=[["--repeats", "20"]],
                  minutes="25",        # measured: 24, of which COX2 and DHFR take 11 each
                  report=lambda: _mod("run_shift").report(_r("shift")),
                  tables=["shift/table.md"]),
        Benchmark("hsic", "the conditional HSIC test: does the activity depend on the fields "
                  "beyond a count or a continuous reference; calibration and power on synthetic "
                  "activities, the measured Sutherland activities against a model comparison, and "
                  "the ethers whose answer is known",
                  "run_hsic.py", "hsic", compute=[[]],
                  minutes="13",        # measured: 722 s, 15 s and 12 s for the three stages
                  report=lambda: _mod("run_hsic").report(_r("hsic")),
                  tables=["hsic/table.md"]),
        Benchmark("cme", "the expected field at an activity (conditional mean embedding): how "
                  "much of the field variance the activity explains, how reproducible its maps "
                  "are against the co-field, planted signals with a known answer, and whether "
                  "the distance to an active's expected field ranks molecules",
                  "run_cme.py", "cme", compute=[[]],
                  minutes="19",
                  report=lambda: _mod("run_cme").report(_r("cme")),
                  tables=["cme/table.md"]),
        Benchmark("rff", "random Fourier features of the field kernel against the exact "
                  "model and against Nystrom landmarks: kernel error, q2 and the number of "
                  "feature columns, at the selected attenuation and from broad to narrow fields",
                  "run_rff.py", "rff", compute=[[]],
                  minutes="10",
                  report=lambda: _mod("run_rff").write_table(_r("rff")),
                  tables=["rff/table.md"]),
        Benchmark("diagnose", "the data-set diagnosis, on sets whose answers are known",
                  "run_diagnose.py", "diagnose", compute=[["--family", "all", "--force"]],
                  minutes="15",
                  report=lambda: _mod("run_diagnose").report(_r("diagnose")),
                  tables=["diagnose/table.md"]),
        Benchmark("exposure", "fields weighted by solvent exposure against the plain fields",
                  "run_exposure.py", "exposure",
                  compute=[["--family", "openff"], ["--family", "sutherland"]],
                  minutes="20",   # examples/sutherland and examples/openff, both in the repo
                  report=lambda: _mod("run_exposure").report(_r("exposure")),
                  tables=["exposure/table.md"]),
        Benchmark("fe110", "the planar aligner against the relaxed poses on the Fe(110) "
                           "adsorption sets, and the overlap kernel in the rule frame against the "
                           "surface kernel",
                  "run_fe110.py", "fe110",
                  compute=[["--node", "benzimidazole"], ["--node", "quinoline"]],
                  minutes="25",   # examples/corrosion_fe110, in the repo
                  report=lambda: _mod("run_fe110").report(_r("fe110")),
                  tables=["fe110/table.md"],
                  readme=["Posed by rule: the surface frame without the slab"]),
        Benchmark("bound", "ranking by a confidence bound against ranking by the prediction",
                  "run_bound.py", "bound", compute=[[], ["--reference"]], minutes="16",
                  report=lambda: _mod("run_bound").report(_r("bound/table.md")),
                  tables=["bound/table.md"],
                  readme=["Ranking by a bound rather than by the prediction"]),
        Benchmark("fusion", "data-fusion rules against the one-class descriptions, both "
                            "representations",
                  "run_fusion.py", "fusion", compute=[[]], minutes="2",
                  report=lambda: _mod("run_fusion").report(_r("fusion/table.md")),
                  tables=["fusion/table.md"],
                  readme=["Several actives and no inactives: data fusion"]),
        Benchmark("poses", "alignment methods judged against the crystal poses of sixteen FEP sets",
                  "run_poses.py", "poses",
                  compute=[["--sets", "all", "--force"],
                           ["--sets", "all", "--flex", "--force"],
                           # the files measured before the search was widened: 2 restarts of a
                           # turn of at most 30 degrees, which cannot recover an orientation
                           ["--sets", "all", "--restarts", "2", "--max-rotation-deg", "30",
                            "--force"],
                           ["--sets", "all", "--flex", "--restarts", "2",
                            "--max-rotation-deg", "30", "--force"],
                           ["--sets", "mcl1", "p38", "thrombin", "tnks2", "--pocket", "--force"],
                           ["--sets", "mcl1", "p38", "thrombin", "tnks2", "--pocket",
                            "--restarts", "2", "--max-rotation-deg", "30", "--force"],
                           # the control of the correction: the number of restarts and the
                           # turn they may make, varied separately
                           ["--sets", "mcl1", "thrombin", "--restarts", "20",
                            "--max-rotation-deg", "30", "--force"],
                           ["--sets", "mcl1", "thrombin", "--restarts", "2",
                            "--max-rotation-deg", "180", "--force"],
                           ["--sets", "mcl1", "--pocket", "--restarts", "20",
                            "--max-rotation-deg", "30", "--force"],
                           # how much of the receptor term the pose can stand, at the narrow search
                           ["--sets", "p38", "tnks2", "--pocket", "--pocket-weight", "0",
                            "--restarts", "2", "--max-rotation-deg", "30", "--force"],
                           ["--sets", "p38", "tnks2", "--pocket", "--pocket-weight", "0.25",
                            "--restarts", "2", "--max-rotation-deg", "30", "--force"],
                           ["--sets", "p38", "tnks2", "--pocket", "--pocket-weight", "4",
                            "--restarts", "2", "--max-rotation-deg", "30", "--force"],
                           # the same three weights at the corrected search. The weight changes the
                           # joint aligner and no other method, so only that one is computed here
                           ["--sets", "p38", "tnks2", "--pocket", "--pocket-weight", "0",
                            "--methods", "pocket+variance", "--force"],
                           ["--sets", "p38", "tnks2", "--pocket", "--pocket-weight", "0.25",
                            "--methods", "pocket+variance", "--force"],
                           ["--sets", "p38", "tnks2", "--pocket", "--pocket-weight", "4",
                            "--methods", "pocket+variance", "--force"]],
                  minutes="960",
                  report=lambda: _mod("run_poses").report(_r("poses")),
                  tables=["poses/table.md"]),
        Benchmark("multitask", "two endpoints on one kernel, on the corrosion series",
                  "run_multitask.py", "multitask", compute=[[]], minutes="5",
                  report=lambda: _mod("run_multitask").report(_r("multitask")),
                  tables=["multitask/table.md"],
                  readme=["Two endpoints on one kernel (spliced)"]),
        Benchmark("matbench_phonons", "continuous molecular fields of crystals: the periodic "
                  "autocorrelation kernel on the Matbench phonons task (downloads the 460 kB task "
                  "file into benchmarks/cache on the first run)",
                  "run_matbench_phonons.py", "matbench_phonons", compute=[["--force"]], minutes="25",
                  report=lambda: _mod("run_matbench_phonons").report(_r("matbench_phonons/table.md")),
                  tables=["matbench_phonons/table.md"],
                  readme=["Crystals: the periodic autocorrelation"]),
        Benchmark("jarvis2d", "two-dimensional materials: the periodic autocorrelation of the "
                  "1,103 JARVIS-DFT 2D monolayers, flagged as crystals against flagged as layers "
                  "(background per area, no pair across the vacuum) and with the height channels "
                  "of plan item M1, on the band gap, the formation energy and the exfoliation "
                  "energy (downloads the 8 MB data file into benchmarks/cache on the first run)",
                  "run_jarvis2d.py", "jarvis2d", compute=[["--force"]], minutes="60",
                  report=lambda: _mod("run_jarvis2d").report(_r("jarvis2d/table.md")),
                  tables=["jarvis2d/table.md"],
                  readme=["Crystals: the periodic autocorrelation"]),
        Benchmark("compas", "the HOMO-LUMO gap of the polybenzenoid hydrocarbons of COMPAS-1D in a "
                  "frame given by rule: steric, electrostatic, atom-class, ring-class, Clar-sextet and "
                  "HOMA ring fields, the Gaussian kernel layer, baselines, co-fields, per-ring "
                  "contributions and the Shapley reading of the layered model, which has no "
                  "co-field; the layer-width grid measured below its own edge; Delta-learning from the GFN2-xTB gap; NICS(1) of the small molecules "
                  "(ORCA); the landmark model on COMPAS-1x; the peri-condensed set COMPAS-3D and a "
                  "10,000-molecule subset of the hetero-atom set COMPAS-2D (downloads about 400 MB of "
                  "COMPAS into benchmarks/cache on the first run; needs xtb for the charges, or "
                  "--charges gasteiger)",
                  "run_compas.py", "compas",
                  compute=[["--jobs", "12"],
                           ["--stage", "fields", "--sets", "ABCDF,ABCDEF", "--layer", "gauss",
                            "--splits", "random0,random1,random2,size8,size9,size10"],
                           ["--stage", "fields", "--sets", "ABCDE", "--layer", "gauss", "--targets",
                            "DELTA_eV", "--splits", "random0,random1,random2,size8,size9,size10"],
                           ["--stage", "baselines", "--force"],
                           ["--stage", "resolution"],
                           ["--stage", "resolution", "--wide-gammas"],
                           ["--stage", "ringshapley"],
                           ["--stage", "nics", "--jobs", "10"],
                           ["--stage", "scaling", "--set", "1x", "--jobs", "12"],
                           ["--set", "3D", "--stage", "prepare", "--jobs", "12"],
                           ["--set", "3D", "--stage", "kernels"],
                           ["--set", "3D", "--stage", "fields", "--layer", "gauss",
                            "--splits", "random0,random1,random2,size8,size9,size10"],
                           ["--set", "3D", "--stage", "baselines"],
                           ["--set", "3D", "--stage", "interpret"],
                           ["--set", "2D", "--stage", "prepare", "--jobs", "12"],
                           ["--set", "2D", "--stage", "kernels"],
                           ["--set", "2D", "--stage", "fields", "--layer", "gauss",
                            "--splits", "random0,random1,random2,size8,size9,size10"],
                           ["--set", "2D", "--stage", "baselines"]],
                  minutes="900",
                  report=lambda: _mod("run_compas").report(_r("compas/table.md")),
                  tables=["compas/table.md"],
                  readme=["A frame by rule: the gap of polybenzenoid hydrocarbons"]),
        Benchmark("compas_delta",
                  "Delta-learning of the COMPAS-1D gap from the GFN2-xTB gap against cheap models "
                  "of the remainder (a ridge regression and a Gaussian kernel on ten counts and "
                  "the HOMA sum, random forests on the counts and on RDKit descriptors), and the "
                  "field model of the remainder again on the attenuation grid 0.02-20 (tutorial "
                  "35); it reads the prepared set, the kernels and the field results that compas "
                  "leaves in benchmarks/cache and benchmarks/results",
                  "run_compas_delta.py", "compas_delta",
                  compute=[["--stage", "references"], ["--stage", "fields"]],
                  needs="features",
                  # measured: 14 minutes for the references, 71 for the six field splits (one
                  # process holds about 5 GB)
                  minutes="85",
                  report=lambda: _mod("run_compas_delta").report(),
                  tables=["compas_delta/table.md"]),
        Benchmark("kpls", "kernel partial least squares against kernel ridge regression on the "
                          "Sutherland sets, each choosing its own setting by cross-validation",
                  "run_kpls.py", "kpls", compute=[[]], minutes="30",
                  report=lambda: _mod("run_kpls").report(_r("kpls/table.md")),
                  tables=["kpls/table.md"],
                  readme=["The learners (manual), Learning row of the feature table"]),
        Benchmark("kfda", "kernel Fisher discriminant analysis against C-SVC, the Gaussian-process "
                          "classifier and kernel ridge regression on the LIT-PCBA classification "
                          "sets, and the two rules for where to cut its score on the Sutherland "
                          "sets",
                  "run_kfda.py", "kfda", compute=[[]], minutes="15",
                  report=lambda: _mod("run_kfda").report(_r("kfda/table.md")),
                  tables=["kfda/table.md"],
                  readme=["Classification (manual), Learning row of the feature table"]),
        Benchmark("klr", "kernel logistic regression against the Laplace Gaussian-process "
                         "classifier (same likelihood, amplitude by cross-validation and by the "
                         "marginal likelihood), C-SVC and the kernel Fisher discriminant, on the "
                         "LIT-PCBA classification sets",
                  "run_klr.py", "klr", compute=[[]], minutes="5",
                  report=lambda: _mod("run_klr").report(_r("klr/table.md")),
                  tables=["klr/table.md"],
                  readme=["Classification (manual), Learning row of the feature table"]),
        Benchmark("lapkrr", "Laplacian-regularised kernel ridge regression: molecules without an "
                            "activity brought into the fit, measured on the eight Sutherland "
                            "sets with half the training activities hidden and on the LIT-PCBA "
                            "screening sets with the library unlabelled",
                  "run_lapkrr.py", "lapkrr", compute=[["--part", "all"]], minutes="25",
                  report=lambda: _mod("run_lapkrr").report(_r("lapkrr/table.md")),
                  tables=["lapkrr/table.md"],
                  readme=["Molecules without an activity (manual), Learning row of the "
                          "feature table"]),
    ]


# ----------------------------------------------------------------------------- the documents

#: (document, marker, how to get the text)
SPLICES = [
    (os.path.join(ROOT, "docs", "benchmark.md"), "TABLE", lambda: _read(_r("table.md"))),
    (os.path.join(ROOT, "docs", "benchmark.md"), "CIF-TABLE", lambda: _read(_r("cif/table.md"))),
    (os.path.join(ROOT, "README.md"), "MULTITASK-TABLE",
     lambda: _mod("run_multitask").readme_table(_r("multitask"))),
]


def _read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _norm(text: Optional[str]) -> Optional[str]:
    """One newline style, so that a comparison is about content.

    A table written on Windows ends its lines with CRLF and the same table written on Linux
    with LF. Two tables that differ only in that are the same table, and a reproduction run
    that reported the difference would be reporting the platform instead of the numbers.
    """
    return None if text is None else text.replace("\r\n", "\n")


def _committed(path) -> Optional[str]:
    """What the repository carries for `path`, or None when git cannot say.

    None means the question cannot be asked: there is no git here, the path is outside this
    checkout, or the file is not committed. A caller then falls back to the file on disk and
    says so, because a silent fallback is the fault this function exists to remove.
    """
    try:
        rel = os.path.relpath(path, ROOT).replace(os.sep, "/")
    except ValueError:                     # another drive on Windows: not in this checkout
        return None
    if rel.startswith(".."):
        return None
    try:
        done = subprocess.run(["git", "-C", ROOT, "show", f"HEAD:{rel}"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError:                        # no git on this machine
        return None
    if done.returncode != 0:               # not a checkout, or the file is not committed
        return None
    return done.stdout.decode("utf-8", "replace")


def splice(doc: str, tag: str, text: str) -> bool:
    """Put `text` between the markers of `tag` in `doc`; True when the document changed."""
    src = _read(doc)
    pattern = re.compile(rf"(<!-- {re.escape(tag)} -->\n).*?(<!-- /{re.escape(tag)} -->)", re.S)
    if not pattern.search(src):
        raise SystemExit(f"{os.path.relpath(doc, ROOT)} has no <!-- {tag} --> markers")
    body = text if text.endswith("\n") else text + "\n"
    new = pattern.sub(lambda m: m.group(1) + body + m.group(2), src, count=1)
    if new != src:
        with open(doc, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(new)
        return True
    return False


def _numbers(text):
    """Every number of a table, in the order it appears."""
    return [float(m) for m in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", text)]


def _moved_numbers(before, after) -> str:
    """How far the numbers of a rebuilt table moved, in one line.

    A reproduction run asks a narrower question than whether the file is the same: it asks
    whether the numbers a reader would quote are the same.  The numbers are read in the order
    they appear, so the comparison needs both versions to hold as many; a table whose shape
    changed says so instead of comparing one row with another.  Seconds and dates are numbers
    too, which is why the line gives the count as well as the largest difference.
    """
    if before is None:
        return "a table that did not exist before"
    old, new = _numbers(before), _numbers(after)
    if len(old) != len(new):
        return f"the shape changed: {len(old)} numbers before, {len(new)} now"
    pairs = [(abs(a - b), a, b) for a, b in zip(old, new) if a != b]
    if not pairs:
        return "no number moved; the text around them did"
    d, a, b = max(pairs)
    return (f"{len(pairs)} of {len(old)} numbers moved, the largest by {d:.6g} "
            f"({a:.6g} -> {b:.6g})")


def _label(path) -> str:
    """A path to print: relative to the repository, or the text of a document marker.

    A path that has no relative form is printed as it is. On Windows there is none between two
    drives, which is the case when a test points the results somewhere else, and a label is only
    ever printed: it must not be the thing that fails.
    """
    if not os.path.isabs(path):
        return path
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:                     # another drive on Windows: no relative path exists
        return path


def rebuild_tables(quiet=True, baseline="disk"):
    """Every table.md from its result files, then the documents.

    Returns ``(written, changed, moved)``: every file the rebuild wrote, those whose content is
    not what it is compared with, and one line per changed file saying how far its numbers
    moved.  ``--check`` is the statement that the second list is empty: the committed tables
    and documents are what the result files give.

    ``baseline`` says what the rebuilt table is compared with.  ``"disk"`` is the file as it
    was before the rebuild, which is what an ordinary run asks: the developer has just measured
    something and wants to know which tables the new results move.  ``"committed"`` is what the
    repository carries, which is what a reproduction run asks: a script that measures writes
    its own table, so the file on disk is already the new one and a comparison with it cannot
    fail.  Newlines are counted as equal either way.
    """
    if baseline not in ("disk", "committed"):
        raise ValueError(f"baseline is \"disk\" or \"committed\", not {baseline!r}")
    written, changed, moved = [], [], {}
    devnull = open(os.devnull, "w", encoding="utf-8")

    def _before(path):
        """What a rebuilt table is compared with, and a line when that is not what was asked."""
        if baseline == "committed":
            text = _committed(path)
            if text is not None:
                return text
            if os.path.exists(path):
                print(f"  {_label(path)}: the repository carries no version of this table; "
                      f"comparing with the file on disk")
        return _read(path) if os.path.exists(path) else None

    for b in registry():
        if b.report is None:
            continue
        before = {t: _before(_r(t)) for t in b.tables}
        try:
            if quiet:
                out, sys.stdout = sys.stdout, devnull
                try:
                    _report(b)
                finally:
                    sys.stdout = out
            else:
                _report(b)
        except SystemExit as exc:          # a report with nothing to report says so and exits
            print(f"  {b.name}: {exc}")
            continue
        except FileNotFoundError as exc:
            # The cache folder is not in the repository. A report that reads an input from it
            # cannot be rebuilt on a fresh checkout (a CI runner, a second machine). Its table
            # is left as it is, and the line says so. Any other missing file is a fault.
            parts = os.path.normpath(str(exc.filename or "")).split(os.sep)
            if "cache" not in parts:
                raise
            print(f"  {b.name}: not rebuilt, an input from the cache is missing: "
                  f"{_shown(str(exc.filename))}")
            continue
        for t in b.tables:
            written.append(_r(t))
            if os.path.exists(_r(t)) and _norm(_read(_r(t))) != _norm(before[t]):
                changed.append(_r(t))
                moved[_r(t)] = _moved_numbers(before[t], _read(_r(t)))
    for doc, tag, text in SPLICES:
        if splice(doc, tag, text()):
            written.append(doc)
            key = f"{doc} <!-- {tag} -->"
            changed.append(key)
            moved[key] = "the document's copy of a table was not the table"
    return written, changed, moved


# ----------------------------------------------------------------------------- the manifest

def _is_binary(first_bytes) -> bool:
    """Whether a file is binary, by the rule git itself uses: a zero byte near the start.

    Git looks at the first 8000 bytes of a file and treats it as binary if one of them is zero.
    The same rule decides here whether a file is hashed byte for byte or with its newlines
    normalised, so the files whose newlines git converts are exactly the files normalised here.
    """
    return b"\0" in first_bytes[:8000]


def _content_sha256(path, block=1 << 20):
    """The hash of a file's content, with CRLF counted as LF in a text file.

    Git stores a text file with LF newlines and checks it out with CRLF on Windows, so one commit
    gives different bytes on different machines. A file written by a script keeps the newlines
    that script wrote, whatever the platform. Hashing the raw bytes therefore records the history
    of the working tree rather than the content of the commit, and no fresh clone reproduces it.
    Counting CRLF as LF removes both differences: the hash of a text file is the same on every
    platform and for every way the file arrived. A binary file is hashed byte for byte.

    Returns the hash and the number of bytes hashed, which is the file's size with LF newlines.
    """
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        chunk = fh.read(max(block, 8000))
        binary = _is_binary(chunk)
        pending = b""                      # a CR held back: its LF may be in the next block
        while chunk:
            if binary:
                piece = chunk
            else:
                chunk = pending + chunk
                pending = b"\r" if chunk.endswith(b"\r") else b""
                piece = (chunk[:-1] if pending else chunk).replace(b"\r\n", b"\n")
            h.update(piece)
            size += len(piece)
            chunk = fh.read(block)
        if pending:                        # a CR at the end of the file is content, not a newline
            h.update(pending)
            size += 1
    return h.hexdigest(), size


def _text_sha256(path):
    """The hash of a text file with CRLF read as LF: what docs/make_manual.py records for the
    manual, so that a Windows checkout and a Linux one agree on whether the PDF is current."""
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def tracked(folder) -> List[str]:
    """Files under `folder` that git tracks, or every file when git is not there."""
    out = _git("ls-files", "--", folder)
    if out is not None:
        return sorted(p for p in out.splitlines() if p)
    found = []
    for base, _, files in os.walk(os.path.join(ROOT, folder)):
        for f in files:
            found.append(os.path.relpath(os.path.join(base, f), ROOT).replace(os.sep, "/"))
    return sorted(found)


def versions():
    from importlib import metadata
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def build_manifest() -> dict:
    data = {}
    for p in tracked("examples"):
        sha, size = _content_sha256(os.path.join(ROOT, p))
        data[p] = {"sha256": sha, "bytes": size}
    results = {}
    for p in tracked("benchmarks/results"):
        results[p] = _content_sha256(os.path.join(ROOT, p))[0]
    return {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "hashes": "sha256 of the file content, with CRLF counted as LF in text files; "
                  "'bytes' is the size with LF newlines",
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", "cmfqsar", "benchmarks", "examples")),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": versions(),
        "data": data,
        "results": results,
    }


def write_manifest():
    m = build_manifest()
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(m, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"manifest: {len(m['data'])} data files, {len(m['results'])} result files, "
          f"commit {m['commit'] and m['commit'][:9]}, cmfqsar {m['packages'].get('cmfqsar')}")
    return m


def check_tables(skip=()) -> List[str]:
    """Every Markdown file under benchmarks/results that is not the committed one.

    ``rebuild_tables`` compares the tables a benchmark's ``report`` builds, and that is most of
    them.  A benchmark that registers no ``report`` has none, and the run of 7 November 2026
    showed what that costs: its table can move and nothing says so.  This compares the files
    themselves with what the repository carries, so that no table is outside the comparison.

    ``skip`` is the labels ``rebuild_tables`` has already reported, so that a table is named
    once.  A file git cannot speak for is left out: a table that is not committed yet is new
    work, not a difference.
    """
    problems = []
    for folder, _dirs, files in os.walk(RESULTS):
        for name in sorted(files):
            if not name.endswith(".md"):
                continue
            path = os.path.join(folder, name)
            if _label(path) in skip:
                continue
            before = _committed(path)
            if before is None:
                continue
            after = _read(path)
            if _norm(after) != _norm(before):
                problems.append(f"the table on disk is not the one the repository carries: "
                                f"{_label(path)} -- {_moved_numbers(before, after)}")
    return problems


def check_manifest() -> List[str]:
    """Data files whose hash differs from the manifest, or that it does not know."""
    if not os.path.exists(MANIFEST):
        return ["no manifest: run --manifest"]
    old = json.load(open(MANIFEST, encoding="utf-8"))
    problems = []
    for p in tracked("examples"):
        h = _content_sha256(os.path.join(ROOT, p))[0]
        if p not in old["data"]:
            problems.append(f"not in the manifest: {p}")
        elif old["data"][p]["sha256"] != h:
            problems.append(f"changed since the manifest: {p}")
    for p in old["data"]:
        if not os.path.exists(os.path.join(ROOT, p)):
            problems.append(f"in the manifest but gone: {p}")
    return problems


def check_documents() -> List[str]:
    """What the manual is missing: a benchmark it never names, or a PDF older than its Markdown.

    Plan item G4 is a working rule -- a feature lands with its manual section and its benchmark
    script in the same commit -- and this is the part of it a program can check. A benchmark the
    manual never mentions is a measurement nobody can find; a PDF built from an older manual is a
    document that disagrees with the one in the repository.
    """
    problems = []
    manual = os.path.join(ROOT, "docs", "manual.md")
    if not os.path.exists(manual):
        return ["docs/manual.md is missing"]
    text = _read(manual)
    for b in registry():
        if not any(m in text for m in (b.name, f"results/{b.results}/", b.script)):
            problems.append(f"the manual never names the benchmark {b.name}: neither its name, "
                            f"nor results/{b.results}/, nor {b.script}")
    # the stamp docs/make_manual.py writes: comment lines, then "<sha256>  manual.md"
    pdf = os.path.join(ROOT, "docs", "CMF_manual.pdf")
    stamp = os.path.join(ROOT, "docs", "CMF_manual.sha256")
    if not os.path.exists(pdf) or not os.path.exists(stamp):
        problems.append("docs/CMF_manual.pdf or its .sha256 is missing: "
                        "run python docs/make_manual.py")
    else:
        recorded = [ln.split()[0] for ln in _read(stamp).splitlines()
                    if ln.strip() and not ln.startswith("#")]
        if not recorded or recorded[0] != _text_sha256(manual):
            problems.append("docs/CMF_manual.pdf was built from an older docs/manual.md: "
                            "run python docs/make_manual.py")
    return problems


# ----------------------------------------------------------------------------- listing, computing

def list_benchmarks():
    print(f"{'benchmark':16s} {'results':>8s} {'table':>6s}  needs      minutes  what")
    for b in registry():
        folder = _r(b.results)
        n = (len([f for f in os.listdir(folder) if f.endswith((".json", ".csv"))])
             if os.path.isdir(folder) else 0)
        have = all(os.path.exists(_r(t)) for t in b.tables)
        print(f"{b.name:16s} {n:8d} {'yes' if have else 'no':>6s}  {b.needs or '-':10s} "
              f"{b.minutes:>7s}  {b.what}")
        for k, step in enumerate(b.prepare):
            head = "input prepared by:" if k == 0 else " " * 18
            tail = " (not run by --compute)" if k == len(b.prepare) - 1 else ""
            print(f"{'':16s} {'':8s} {'':6s}  {head} python benchmarks/{step}{tail}")
        for r in b.readme:
            print(f"{'':16s} {'':8s} {'':6s}  README: {r}")
    print("\nresult tables: " + ", ".join(f"results/{t}" for b in registry() for t in b.tables))
    print("spliced into the documents: " + ", ".join(f"{os.path.relpath(d, ROOT)} <!-- {t} -->"
                                                     for d, t, _ in SPLICES))
    groups = reproduce_groups()
    total = sum(group_minutes(g) for g in groups)
    print(f"\nthe reproduction run, {sum(len(v) for v in groups.values())} benchmarks of "
          f"{REPRODUCE_MINUTES} minutes or less in {len(groups)} groups, {total / 60:.1f} "
          f"hours in all on the author's machine:")
    for g in sorted(groups):
        print(f"  group {g}: {group_minutes(g):3.0f} min  " + ", ".join(groups[g]))
    left = [b.name for b in registry() if b.name not in
            {n for names in groups.values() for n in names}]
    print(f"left out, with the reason in docs/release_checklist.md: {len(left)} benchmarks")


_FORCE = {}


def accepts_force(script: str) -> bool:
    """Whether a benchmark script has a ``--force`` option.

    Most scripts keep the result files they find and recompute only what is missing, and
    ``--force`` is how each of them is told to measure again.  A script without the option
    measures everything every time and needs nothing.  The answer is read from the source,
    because asking the script itself would import its libraries once per benchmark.
    """
    if script not in _FORCE:
        path = os.path.join(HERE, script)
        try:
            src = _read(path)
        except OSError:
            src = ""
        _FORCE[script] = ("add_argument(\"--force\"" in src
                          or "add_argument('--force'" in src)
    return _FORCE[script]


def compute(names, data_root=None, cif_root=None, orca=False, fresh=False, rebuild=True):
    wanted = registry() if names == ["all"] else [b for b in registry() if b.name in names]
    unknown = set(names) - {b.name for b in registry()} - {"all"}
    if unknown:
        raise SystemExit("unknown benchmark(s): " + ", ".join(sorted(unknown)))
    if fresh:
        own = [b.name for b in wanted if not accepts_force(b.script)]
        print(f"--fresh: --force goes to {len(wanted) - len(own)} of {len(wanted)} "
              f"benchmarks; {len(own)} measure everything by themselves"
              + (": " + ", ".join(own) if own else ""), flush=True)
    failed = []
    for b in wanted:
        for argv in b.compute:
            args = []
            skip = None
            for a in argv:
                if a == "{data-root}":
                    if not data_root:
                        skip = "needs --data-root (the Sutherland MOL2 originals)"
                    a = data_root or ""
                elif a == "{cif-root}":
                    if not cif_root:
                        skip = "needs --cif-root (the data of the 2015 CIF paper)"
                    a = cif_root or ""
                args.append(a)
            if b.needs == "orca" and not orca and any(x in ("orca", "quantum", "cdft") for x in argv) \
                    or (b.needs == "orca" and not orca and b.name in ("corrosion_qm", "cdft_kernels", "anisotropic")):
                skip = "needs ORCA (--orca)"
            if skip:
                print(f"--- {b.name} {' '.join(argv)}: skipped, {skip}", flush=True)
                continue
            if fresh and accepts_force(b.script) and "--force" not in args:
                args.append("--force")
            cmd = [sys.executable, os.path.join(HERE, b.script), *args]
            print(f"=== {b.name}: {' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd[1:])}",
                  flush=True)
            t0 = time.time()
            rc = subprocess.call(cmd, cwd=ROOT)
            print(f"--- {b.name}: exit {rc} after {(time.time() - t0) / 60:.1f} min", flush=True)
            if rc != 0:
                failed.append(f"{b.name}: {' '.join(args)} exit {rc}")
    if rebuild:
        rebuild_tables()
        write_manifest()
    else:
        print("--no-rebuild: the tables and the manifest are as they were; --check now "
              "compares them with what these result files give", flush=True)
    if failed:
        raise SystemExit("these scripts failed, so their results are the committed ones:\n  "
                         + "\n  ".join(failed))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--compute", nargs="+", metavar="NAME")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--cif-root", default=None)
    ap.add_argument("--orca", action="store_true")
    ap.add_argument("--fresh", action="store_true",
                    help="with --compute: pass --force to every script that has the option, "
                         "so the measurement is made again instead of the result files on "
                         "disk being reused")
    ap.add_argument("--no-rebuild", dest="rebuild", action="store_false",
                    help="with --compute: leave the tables and the manifest as they are, so "
                         "that a --check afterwards compares them with what the new result "
                         "files give")
    ap.add_argument("--reproduce", metavar="GROUP",
                    help="measure one group of the reproduction run again and leave the "
                         "tables and the manifest for a --check afterwards: --compute with "
                         "--fresh and --no-rebuild")
    ap.add_argument("--against-commit", action="store_true",
                    help="with --check: compare every table with the one the repository "
                         "carries instead of with the file on disk, which is what a "
                         "reproduction run asks, since a script rewrites its own table while "
                         "it measures")
    args = ap.parse_args(argv)
    if (args.fresh or not args.rebuild) and not (args.compute or args.reproduce):
        ap.error("--fresh and --no-rebuild are options of --compute")
    if args.against_commit and not args.check:
        ap.error("--against-commit is an option of --check")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if args.reproduce:
        names = reproduce_group(args.reproduce)
        print(f"reproduction group {args.reproduce}: {len(names)} benchmarks, "
              f"{group_minutes(args.reproduce):.0f} minutes on the author's machine",
              flush=True)
        compute(names, args.data_root, args.cif_root, args.orca, fresh=True, rebuild=False)
    if args.compute:
        compute(args.compute, args.data_root, args.cif_root, args.orca,
                fresh=args.fresh, rebuild=args.rebuild)
    changed, moved = [], {}
    if args.tables or args.check:
        written, changed, moved = rebuild_tables(
            baseline="committed" if args.against_commit else "disk")
        print("tables rebuilt: " + ", ".join(_label(w) for w in written))
        if changed:
            print("changed by the rebuild:")
            for c in changed:
                print(f"  {_label(c)}: {moved.get(c, '')}")
    if args.manifest:
        write_manifest()
    if args.check:
        problems = check_manifest() + check_documents()
        problems += [f"table or document was not what its result files give: {_label(c)}"
                     + (f" -- {moved[c]}" if moved.get(c) else "") for c in changed]
        if args.against_commit:
            problems += check_tables(skip={_label(c) for c in changed})
        if problems:
            print("CHECK FAILED")
            for p in problems:
                print("  " + p)
            return 1
        passed = ("check passed: tables and documents match their result files, every benchmark "
                  "is named in the manual, the manual PDF is current, data matches the manifest")
        if args.against_commit:
            passed += "; every table is the one the repository carries"
        print(passed)
    if not (args.compute or args.reproduce or args.tables or args.manifest or args.check) \
            or args.list:
        list_benchmarks()
    return 0


if __name__ == "__main__":
    sys.exit(main())

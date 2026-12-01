#!/usr/bin/env python
"""
Relax molecules on the UMA potential and store the atom features (plan item ND5).

This script runs in the WSL environment ``~/uma-env`` (see ``examples/corrosion_fe110``): it
needs ``fairchem-core``, ``ase``, NumPy and a GPU. It loads ``cmfqsar/mlip.py`` from its file,
so the package ``cmfqsar`` is not imported.

The input is the file that ``benchmarks/run_mlip.py --stage dump`` writes:

    names      one string per molecule
    counts     the number of atoms of every molecule
    numbers    the atomic numbers of all atoms, one after the other
    positions  the positions of all atoms in Å, shape (atoms, 3)
    charges    the formal charge of every molecule

Usage (from the repository folder, inside WSL)
    python benchmarks/uma_relax_wsl.py molecules.npz relaxed.npz
    python benchmarks/uma_relax_wsl.py molecules.npz features.npz --features-only

``--features-only`` does not move the atoms: it stores the features at the given positions,
for the molecules that train the charge head. The output has the same layout in both modes:
``positions`` (after the relaxation), ``features_start`` and ``features_end`` (atoms, 384),
and one number or string per molecule: ``energy_start``, ``energy_end``, ``steps``,
``converged``, ``seconds``, ``seconds_single`` (the first forward pass), ``error``. A molecule
that failed has an empty row of features (NaN) and its message in ``error``.
"""
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _load_module():
    path = os.path.join(ROOT, "cmfqsar", "mlip.py")
    spec = importlib.util.spec_from_file_location("cmf_mlip_standalone", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(argv):
    args = [a for a in argv[1:] if not a.startswith("--")]
    only = "--features-only" in argv
    if len(args) != 2:
        raise SystemExit(__doc__)
    M = _load_module()
    z = np.load(args[0], allow_pickle=False)
    names, counts = [str(n) for n in z["names"]], z["counts"].astype(int)
    numbers, positions, charges = z["numbers"].astype(int), z["positions"], z["charges"].astype(int)
    ends = np.cumsum(counts)
    starts = ends - counts
    mols = [{"numbers": numbers[s:e], "positions": positions[s:e], "charge": int(c)}
            for s, e, c in zip(starts, ends, charges)]
    t0 = time.time()
    log = lambda s: print(s, flush=True)  # noqa: E731
    res = M.relax_molecules(mols, max_steps=0 if only else M.MAX_STEPS, log=log)
    nan = lambda r: np.full((len(r["positions"]), 384), np.nan, np.float32)  # noqa: E731
    fs = [r["features_start"] if r["features_start"] is not None else nan(r) for r in res]
    fe = [r["features_end"] if r["features_end"] is not None else nan(r) for r in res]
    np.savez_compressed(
        args[1], names=np.array(names), counts=counts,
        positions=np.concatenate([r["positions"] for r in res]).astype(float),
        features_start=np.concatenate(fs).astype(np.float32),
        features_end=np.concatenate(fe).astype(np.float32),
        energy_start=np.array([r["energy_start"] for r in res]),
        energy_end=np.array([r["energy_end"] for r in res]),
        steps=np.array([r["steps"] for r in res]), converged=np.array([r["converged"] for r in res]),
        seconds=np.array([r["seconds"] for r in res]),
        seconds_single=np.array([r["seconds_single"] for r in res]),
        error=np.array([r["error"] for r in res]),
        model=np.array(M.MODEL), task=np.array(M.TASK), only=np.array(only))
    bad = sum(1 for r in res if r["error"])
    print(f"{len(mols)} molecules in {time.time() - t0:.0f} s, {bad} failed -> {args[1]}", flush=True)


if __name__ == "__main__":
    main(sys.argv)

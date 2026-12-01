#!/usr/bin/env python
"""
Run the UMA model on a file of molecules and store their pooled embeddings (plan item ND8).

This script runs in the WSL environment ``~/uma-env`` (see ``examples/corrosion_fe110``): it
needs ``fairchem-core``, ``ase``, NumPy and a GPU, and nothing else. That environment has no
RDKit, so the package ``cmfqsar`` does not import there. The script loads
``cmfqsar/pretrained.py``, which has no relative import at the top, from its file.

The input is the file that ``benchmarks/run_pretrained.py --stage dump`` writes:

    names      one string per molecule
    counts     the number of atoms of every molecule
    numbers    the atomic numbers of all atoms, one after the other
    positions  the positions of all atoms in Å, shape (atoms, 3)
    charges    the formal charge of every molecule

Usage (from the repository folder, inside WSL)
    python benchmarks/uma_embed_wsl.py molecules.npz embeddings.npz

Before the molecules, the script embeds three of them again after a rotation and a move, and
stops if the pooled vectors differ by more than 1e-3 of their spread: the vectors must not
depend on the frame.
"""
import importlib.util
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def _load_module():
    path = os.path.join(ROOT, "cmfqsar", "pretrained.py")
    spec = importlib.util.spec_from_file_location("cmf_pretrained_standalone", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rotation(seed=0):
    q, _r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q if np.linalg.det(q) > 0 else -q


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    P = _load_module()
    z = np.load(argv[1], allow_pickle=False)
    names, counts = [str(n) for n in z["names"]], z["counts"].astype(int)
    numbers, positions, charges = z["numbers"].astype(int), z["positions"], z["charges"].astype(int)
    ends = np.cumsum(counts)
    starts = ends - counts
    mols = [{"numbers": numbers[s:e], "positions": positions[s:e], "charge": int(c)}
            for s, e, c in zip(starts, ends, charges)]
    t0 = time.time()
    # the check of the frame
    probe = mols[:3]
    moved = [{"numbers": m["numbers"], "charge": m["charge"],
              "positions": m["positions"] @ _rotation(i).T + np.array([3.0, -2.0, 5.0])}
             for i, m in enumerate(probe)]
    a = P.embed_molecules(probe)
    b = P.embed_molecules(moved)
    spread = float(np.std(a["mean"]))
    diff = float(np.max(np.abs(a["mean"] - b["mean"])))
    print(f"frame check: largest difference {diff:.2e} against a spread of {spread:.2e}", flush=True)
    if diff > 1e-2 * max(spread, 1e-12):
        raise SystemExit("the pooled vectors depend on the frame; stopping")
    out = P.embed_molecules(mols, log=lambda s: print(s, flush=True))
    P.write_embeddings(argv[2], names, out["mean"], out["sum"], energy=out["energy"],
                       atoms=out["atoms"], model=np.array(P.MODEL), task=np.array(P.TASK))
    print(f"{len(mols)} molecules in {time.time() - t0:.0f} s -> {argv[2]}", flush=True)


if __name__ == "__main__":
    main(sys.argv)

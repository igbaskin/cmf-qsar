"""The conductivity model on CALiSol-23: the structures and the reading rule (plan item BT9)."""
import os
import sys

import numpy as np
from rdkit import Chem

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "benchmarks"))
import run_calisol as C  # noqa: E402


def test_every_solvent_has_a_valid_structure():
    assert len(C.SMILES) == 38
    assert all(Chem.MolFromSmiles(s) is not None for s in C.SMILES.values())


def test_counts_tell_the_carbonates_apart():
    mols = [Chem.AddHs(Chem.MolFromSmiles(C.SMILES[s])) for s in ("EC", "PC", "TFP")]
    t = C.count_table(mols)
    assert t.shape == (3, 16)
    assert t[1, 0] > t[0, 0]                                  # PC is heavier than EC
    assert t[2, 8 + C.ELEMENTS.index("P")] == 1 and t[2, 8 + C.ELEMENTS.index("F")] == 9


def test_group_errors_give_every_group_one_number():
    e = C.group_errors(np.array([1.0, 3.0, 5.0]), np.array(["a", "a", "b"]))
    assert e == {"a": 2.0, "b": 5.0}


def test_better_needs_five_percent_and_an_interval_below_zero():
    b = {str(i): 1.0 for i in range(30)}
    assert C.better({k: 0.5 for k in b}, b)
    assert not C.better({k: 0.97 for k in b}, b)             # less than 5 % lower
    mixed = {k: (0.2 if int(k) % 2 else 1.7) for k in b}     # lower on average, not reliably
    assert not C.better(mixed, b)

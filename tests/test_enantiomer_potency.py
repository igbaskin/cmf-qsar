"""Handedness channels and the potency itself (the first part of the gate of item MC3).

No test needs the download.  The molecules are embedded here.
"""
import os
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import run_chirality as C  # noqa: E402
import run_enantiomer_potency as P  # noqa: E402
import run_enantiomers as E  # noqa: E402

SMILES = ("CC(C)NC[C@H](O)COc1cccc2ccccc12", "C[C@H](O)C(=O)O", "C[C@H](N)C(=O)O",
          "CC[C@H](C)O", "C[C@H](Cl)C(=O)O", "CC(C)[C@H](N)C(=O)O")
MIRROR = np.array([1.0, 1.0, -1.0])


@pytest.fixture(scope="module")
def series():
    mols, names = [], []
    for k, smiles in enumerate(SMILES):
        first = Chem.AddHs(Chem.MolFromSmiles(smiles))
        assert AllChem.EmbedMolecule(first, randomSeed=11 + k) == 0
        second = Chem.Mol(first)
        second.GetConformer().SetPositions(first.GetConformer().GetPositions() * MIRROR)
        mols += [first, second]
        names += [f"m{k}a", f"m{k}b"]
    d = {"mols": mols, "names": names, "centres": [E.stereocentres(m) for m in mols]}
    mf, n_fields = E.fields_of(d)
    return d, mf, n_fields


def test_every_block_changes_sign_under_reflection(series):
    d, mf, n_fields = series
    blocks = P.blocks_of(d, mf, n_fields)
    assert blocks[P.TWO].shape == (len(mf), 0)
    for name in P.BLOCKS:
        S = blocks[name]
        assert np.abs(S).max() > 0
        assert np.allclose(S[0::2], -S[1::2], rtol=1e-9, atol=1e-12)


def test_the_control_block_is_the_one_of_the_published_run(series):
    d, mf, n_fields = series
    ours = E.kernels_with(mf, n_fields, P.blocks_of(d, mf, n_fields)[P.EVERY])
    published = C._kernels(mf, n_fields, "stereo")
    for a, b in zip(ours, published):
        assert np.allclose(a, b)


def test_the_two_blocks_side_by_side_have_equal_shares(series):
    d, mf, n_fields = series
    both = P.blocks_of(d, mf, n_fields)[P.BOTH]
    stereo = P.R.standard(P.blocks_of(d, mf, n_fields)[P.STEREO]).shape[1]
    assert both.shape[1] > stereo > 0
    left, right = np.sum(both[:, :stereo] ** 2), np.sum(both[:, stereo:] ** 2)
    assert left == pytest.approx(right, rel=1e-9)


def test_reading_a_result():
    def variant(q2, right):
        got = {"q2": [q2, q2], "sse": [1.0, 1.0], "n": [4, 4],
               "right": {m: [right, right] for m in P.MARGINS},
               "of": {m: [2, 2] for m in P.MARGINS}}
        return {P.MAIN: got, P.SECOND: got}
    rows = [{"target": f"t{k}", "pairs": 2, "molecules": 4,
             "variants": {P.TWO: variant(0.0, 1.0), P.EVERY: variant(-0.1, 1.0),
                          P.STEREO: variant(0.2 + 0.01 * k, 2.0), P.SHAPE: variant(-0.2, 1.0),
                          P.BOTH: variant(0.0, 1.5)}} for k in range(6)]
    r = P.read({"seeds": [0, 1], "targets": rows})
    assert r["gains"][P.MAIN] == [P.STEREO]
    assert r["rules"][P.MAIN][P.STEREO]["better"] == 6
    assert r["rules"][P.MAIN][P.TWO]["rmse"] == pytest.approx(0.5)
    assert r["rules"][P.MAIN][P.STEREO]["named"]["margin 0.0"]["share"] == 1.0
    assert r["expectations"]["2"] is False and r["expectations"]["4"] is True
    assert P.interval([1.0, 1.0, 1.0])["low"] == 1.0

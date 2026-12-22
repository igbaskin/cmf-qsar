"""The size of the handedness block, chosen inside the training part (item MC3).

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

import run_enantiomer_potency as P  # noqa: E402
import run_enantiomer_share as S  # noqa: E402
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


def test_the_block_carries_the_share_it_was_given():
    """The factor is what makes the block's squared norm the share asked for."""
    for share in (0.1, 0.25, 0.5):
        f = S.block_scale(200, 20, share)
        field, block = 200.0, 20 * f * f
        assert block / (field + block) == pytest.approx(share, rel=1e-12)
    assert S.block_scale(200, 20, 0.0) == 0.0
    assert S.block_scale(200, 0, 0.5) == 0.0


def test_the_half_share_is_the_factor_of_the_published_run():
    assert S.block_scale(200, 20, 0.5) == pytest.approx(np.sqrt(200 / 20), rel=1e-12)


def test_the_kernels_at_the_edges_of_the_grid_are_the_known_ones(series):
    """Share 0 is the two-point kernel; share 0.5 is the kernel of the earlier runs."""
    d, mf, n_fields = series
    block = P.blocks_of(d, mf, n_fields)[P.STEREO]
    ks, labels = S.kernels_for_shares(mf, n_fields, block, shares=(0.0, 0.5))
    assert [lab["share"] for lab in labels[:2]] == [0.0, 0.5]
    assert len(ks) == 2 * len(labels) // 2 * 1 and len(ks) == len(labels)
    two = E.kernels_with(mf, n_fields, np.zeros((len(mf), 0)))
    half = E.kernels_with(mf, n_fields, block)
    for g in range(len(two)):
        assert np.allclose(ks[2 * g], two[g])
        assert np.allclose(ks[2 * g + 1], half[g])


def test_every_grid_and_share_gets_its_own_kernel(series):
    d, mf, n_fields = series
    block = P.blocks_of(d, mf, n_fields)[P.SHAPE]
    ks, labels = S.kernels_for_shares(mf, n_fields, block)
    assert len(ks) == len(labels) == 3 * len(S.SHARES)
    assert sorted({lab["share"] for lab in labels}) == sorted(S.SHARES)
    # a larger share moves the kernel further from the two-point kernel of the same grid
    off = [float(np.max(np.abs(ks[k] - ks[0]))) for k in range(len(S.SHARES))]
    assert off[0] == 0.0
    assert all(b > a for a, b in zip(off, off[1:]))


def test_reading_a_result():
    def variant(q2, right, picked):
        got = {"q2": [q2, q2], "sse": [1.0, 1.0], "n": [4, 4], "shares": [picked, picked],
               "right": {m: [right, right] for m in S.MARGINS},
               "of": {m: [2, 2] for m in S.MARGINS}}
        return {S.MAIN: got, S.SECOND: got}
    rows = [{"target": f"t{k}", "pairs": 2, "molecules": 4,
             "variants": {S.TWO: dict(variant(0.0, 1.0, [0.0]), columns=0),
                          P.STEREO: dict(variant(-0.01, 1.0, [0.0, 0.0, 0.25]), columns=25),
                          P.SHAPE: dict(variant(0.2 + 0.01 * k, 2.0, [0.5]), columns=20),
                          P.BOTH: dict(variant(0.0, 1.5, [0.0]), columns=45)}}
            for k in range(6)]
    r = S.read({"seeds": [0, 1], "shares": list(S.SHARES), "targets": rows})
    assert r["gains"][S.MAIN] == [P.SHAPE]
    assert r["chosen"][S.MAIN][P.STEREO]["0"] == pytest.approx(2 / 3)
    assert r["chosen"][S.MAIN][P.SHAPE]["0.5"] == 1.0
    assert r["rules"][S.MAIN][P.SHAPE]["better"] == 6
    assert r["rules"][S.MAIN][S.TWO]["rmse"] == pytest.approx(0.5)
    assert r["expectations"]["3"] is False      # one block gains
    assert r["expectations"]["2"] is False      # the shape block chose 0.5 everywhere
    assert r["expectations"]["5"] is False      # the gaining block's interval is clear of zero

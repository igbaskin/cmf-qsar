"""Tests of the transformer on atoms of plan item ND4d (``cmfqsar/transformer3d.py``).

Each test is made against something that does not use the training: a rotation of the
coordinates, a change of the order of the atoms, a different padding, or a task whose answer is
known.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from cmfqsar import transformer3d as T  # noqa: E402


def _molecule(rng, n):
    """A set of atoms: elements 1 and 6, random coordinates, a chain as the bond graph."""
    z = rng.choice([1, 6], size=n)
    z[:2] = [1, 6]                      # both elements are always present
    xyz = rng.normal(scale=2.0, size=(n, 3)).astype(np.float32)
    path = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]).astype(np.int16)
    return z, xyz, path


def _pack(items):
    n = len(items)
    top = max(len(z) for z, _, _ in items)
    data = {"z": np.zeros((n, top), np.int16), "xyz": np.zeros((n, top, 3), np.float32),
            "path": np.zeros((n, top, top), np.int16),
            "n_atoms": np.array([len(z) for z, _, _ in items], np.int32)}
    for k, (z, xyz, path) in enumerate(items):
        a = len(z)
        data["z"][k, :a] = z
        data["xyz"][k, :a] = xyz
        data["path"][k, :a, :a] = path
    return data


def _model(bias="euclid", dim=32, layers=2, heads=4):
    torch.manual_seed(3)
    return T.make_model(dim=dim, layers=layers, heads=heads, bias=bias).double()


def _predict(model, data):
    return T.predict(model, data, np.arange(len(data["n_atoms"])), device="cpu")


def test_the_prediction_does_not_change_when_the_molecule_is_moved_or_turned():
    rng = np.random.default_rng(0)
    z, xyz, path = _molecule(rng, 9)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    moved = (xyz.astype(np.float64) @ q.T + np.array([5.0, -3.0, 2.0])).astype(np.float32)
    model = _model()
    a = _predict(model, _pack([(z, xyz, path)]))
    b = _predict(model, _pack([(z, moved, path)]))
    # a float32 rounding of the coordinates is all that may differ
    assert abs(a[0] - b[0]) < 1e-4


def test_the_prediction_does_not_change_when_the_atoms_are_listed_in_another_order():
    rng = np.random.default_rng(1)
    z, xyz, path = _molecule(rng, 8)
    order = rng.permutation(8)
    model = _model("graph")
    a = _predict(model, _pack([(z, xyz, path)]))
    b = _predict(model, _pack([(z[order], xyz[order], path[np.ix_(order, order)])]))
    assert abs(a[0] - b[0]) < 1e-9
    model = _model("euclid")
    a = _predict(model, _pack([(z, xyz, path)]))
    b = _predict(model, _pack([(z[order], xyz[order], path[np.ix_(order, order)])]))
    assert abs(a[0] - b[0]) < 1e-9


def test_a_larger_neighbour_in_the_batch_does_not_change_the_prediction():
    rng = np.random.default_rng(2)
    small = _molecule(rng, 5)
    large = _molecule(rng, 14)
    model = _model()
    alone = _predict(model, _pack([small]))
    together = _predict(model, _pack([small, large]))
    assert abs(alone[0] - together[0]) < 1e-9


def test_the_prediction_is_the_mean_of_the_numbers_of_the_atoms():
    rng = np.random.default_rng(3)
    items = [_molecule(rng, 6), _molecule(rng, 11)]
    data = _pack(items)
    model = _model()
    pred = _predict(model, data)
    parts = T.atom_contributions(model, data, [0, 1], device="cpu")
    assert [len(p) for p in parts] == [6, 11]
    for p, c in zip(pred, parts):
        assert abs(p - c.mean()) < 1e-9


def test_the_graph_model_ignores_the_coordinates_and_the_euclid_model_the_paths():
    rng = np.random.default_rng(4)
    z, xyz, path = _molecule(rng, 7)
    other_xyz = rng.normal(size=xyz.shape).astype(np.float32)
    other_path = path[::-1, ::-1].copy() + 1
    g = _model("graph")
    assert abs(_predict(g, _pack([(z, xyz, path)]))[0]
               - _predict(g, _pack([(z, other_xyz, path)]))[0]) < 1e-12
    e = _model("euclid")
    assert abs(_predict(e, _pack([(z, xyz, path)]))[0]
               - _predict(e, _pack([(z, xyz, other_path)]))[0]) < 1e-12
    # and each one does read what it is built to read
    assert abs(_predict(e, _pack([(z, xyz, path)]))[0]
               - _predict(e, _pack([(z, other_xyz, path)]))[0]) > 1e-6
    assert abs(_predict(g, _pack([(z, xyz, path)]))[0]
               - _predict(g, _pack([(z, xyz, other_path)]))[0]) > 1e-6


def test_the_model_without_distances_reads_only_the_elements():
    rng = np.random.default_rng(5)
    z, xyz, path = _molecule(rng, 7)
    other_xyz = rng.normal(size=xyz.shape).astype(np.float32)
    m = _model("none")
    assert abs(_predict(m, _pack([(z, xyz, path)]))[0]
               - _predict(m, _pack([(z, other_xyz, path[::-1])]))[0]) < 1e-12


def test_it_learns_a_distance_weighted_share_of_carbon_which_the_elements_alone_cannot_give():
    # target: for every atom, the share of carbon among the other atoms with the weights
    # exp(-d^2 / 2); then the mean over the atoms
    rng = np.random.default_rng(6)
    items, y = [], []
    for _ in range(480):
        n = int(rng.integers(6, 11))
        z, xyz, path = _molecule(rng, n)
        d = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        w = np.exp(-d ** 2 / 2.0)
        np.fill_diagonal(w, 0.0)
        y.append(float(np.mean((w @ (z == 6)) / w.sum(1))))
        items.append((z, xyz, path))
    data, y = _pack(items), np.array(y)
    split = {"train": np.arange(320), "valid": np.arange(320, 400),
             "test": np.arange(400, 480)}
    baseline = float(np.mean(np.abs(y[split["test"]] - y[split["train"]].mean())))
    errors = {}
    for bias in ("euclid", "none"):
        out = T.train(data, y, split, dim=32, layers=2, heads=4, bias=bias, epochs=120,
                      batch_size=32, lr=2e-3, patience=120, seed=0, device="cpu")
        errors[bias] = float(np.mean(np.abs(out["pred"][split["test"]] - y[split["test"]])))
    assert errors["euclid"] < 0.5 * baseline, (errors, baseline)
    assert errors["euclid"] < 0.7 * errors["none"], errors
    assert out["weights"] > 1000


def test_a_cut_training_part_uses_that_many_rows_and_the_same_split_otherwise():
    rng = np.random.default_rng(7)
    items = [_molecule(rng, 6) for _ in range(40)]
    y = rng.normal(size=40)
    split = {"train": np.arange(24), "valid": np.arange(24, 32), "test": np.arange(32, 40)}
    out = T.train(_pack(items), y, split, dim=16, layers=1, heads=2, epochs=2, batch_size=8,
                  patience=5, seed=1, device="cpu", train_rows=10)
    assert out["train_rows"] == 10 and len(out["pred"]) == 40


def test_the_atoms_of_a_molecule_are_packed_with_their_bond_paths():
    chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem
    mols = []
    for smi in ("CC", "C"):
        m = chem.AddHs(chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=7)
        mols.append(m)
    p = T.pack_molecules(mols)
    assert p["z"].shape == (2, 8) and list(p["n_atoms"]) == [8, 5]
    ethane = p["path"][0]
    assert ethane[0, 1] == 1 and ethane[0, 2] == 1          # C-C and C-H
    assert ethane[2, 3] == 2                                # two H on the same carbon
    assert ethane[2, 5] == 3                                # H on one carbon, H on the other
    assert p["path"][1, 6:].sum() == 0 and p["z"][1, 5:].sum() == 0   # padding

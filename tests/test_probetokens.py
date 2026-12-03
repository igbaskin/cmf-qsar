"""Learned probe tokens, plan item ND4c (cmfqsar/probetokens.py)."""
import dataclasses
import math
import os

import numpy as np
import pytest

from cmfqsar import AtomTable, FieldSet, build_fields, load_dataset
from cmfqsar import amplitudes as A
from cmfqsar import learnable as L
from cmfqsar import probetokens as PT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
needs_torch = pytest.mark.skipif(not PT.available(), reason="PyTorch is not installed")
ALPHAS = np.array([0.3, 0.7, 1.2])


@pytest.fixture(scope="module")
def series():
    """Thirty molecules of the ACE series with three fields (one of them steric)."""
    ds = load_dataset(os.path.join(ROOT, "examples", "sutherland", "ACE.sdf"))
    fs = FieldSet.create(physchem=["electrostatic", "steric", "hba"], alpha=0.5,
                         charge_model="file")
    for spec, a in zip(fs.specs, ALPHAS):
        spec.alpha = float(a)
    mols, names = ds.mols[:30], ds.names[:30]
    table = AtomTable.from_molecules([build_fields(m, fs, n) for m, n in zip(mols, names)])
    y = np.asarray(ds.activity, float)[:30]
    order = np.random.RandomState(0).permutation(30)
    return {"graph": A.pack_graph(table, fs.specs), "y": y, "train": np.sort(order[:20]),
            "valid": np.sort(order[20:25]), "test": np.sort(order[25:])}


def _fit(s, **kw):
    args = dict(probes=12, alpha=ALPHAS, lam=0.05, normalize="cosine", steps=6, seed=1,
                predict=s["test"])
    args.update(kw)
    return PT.train(s["graph"], s["y"], s["train"], s["valid"], **args)


@needs_torch
def test_the_probes_start_on_atoms_of_training_molecules(series):
    g, tr = series["graph"], series["train"]
    centres, base = PT.initial_probes(g, tr, 15, seed=3)
    f = PT.anchor_field(g)
    assert g["kinds"][f] == "steric" and centres.shape == (15, 3) and base.shape == (15,)
    atoms = {tuple(np.round(p, 9)) for r in tr
             for p, w in zip(np.asarray(g["xyz"][f])[r], np.asarray(g["w"][f])[r]) if w != 0.0}
    assert all(tuple(np.round(p, 9)) in atoms for p in centres)
    assert np.all(base > 0) and len({tuple(p) for p in np.round(centres, 9)}) == 15
    again, _ = PT.initial_probes(g, tr, 15, seed=3)
    assert np.array_equal(centres, again)
    few, _ = PT.initial_probes(g, tr, 10 ** 6, seed=3)
    assert 15 < len(few) < 10 ** 6                    # no more probes than atoms


@needs_torch
def test_a_response_is_the_overlap_with_a_landmark_of_one_atom(series):
    import torch
    g = series["graph"]
    centres, base = PT.initial_probes(g, series["train"], 6, seed=0)
    theta = np.linspace(-0.4, 0.5, 6)
    rows = np.array([2, 5, 9])
    for f, (kind, alpha) in enumerate(zip(g["kinds"], ALPHAS)):
        x, w, c = (torch.as_tensor(np.asarray(g[k][f], float)[rows]) for k in ("xyz", "w", "c"))
        # the overlap of an ordinary field has no width factor: it is the case t = 1
        t = np.exp(theta) * base if kind == "steric" else np.ones(6)
        got = PT._block(x, w, c, torch.as_tensor(centres), torch.as_tensor(t), alpha).numpy()
        E = A._pair_overlap(x, c, torch.as_tensor(centres)[:, None, :],
                            torch.as_tensor(t)[:, None], alpha, kind)       # (b*A, probes, 1)
        want = torch.einsum("bap,ba->bp", E[:, :, 0].reshape(3, -1, 6), w).numpy()
        assert np.allclose(got, want, rtol=1e-10, atol=1e-12), kind


@needs_torch
def test_the_autograd_derivative_of_the_responses_is_exact(series):
    import torch
    g = series["graph"]
    rows = np.array([1, 4, 8, 11])
    blocks = PT._tensors(g, rows, torch.device("cpu"), torch.float64)
    centres, base = PT.initial_probes(g, series["train"], 5, seed=2)
    centres = torch.as_tensor(centres, dtype=torch.float64).requires_grad_(True)
    theta = torch.as_tensor(np.linspace(-0.3, 0.3, 5), dtype=torch.float64).requires_grad_(True)
    base = torch.as_tensor(base, dtype=torch.float64)

    def fun(c, th):
        R = PT._responses(blocks, ALPHAS, c, th, base, g["kinds"], 200.0, True)
        Rn, _ = PT._normalise(R, "cosine")
        return (Rn ** 2 * torch.arange(1, 4, dtype=torch.float64)[None, :, None]).sum(-1)

    assert torch.autograd.gradcheck(fun, (centres, theta), eps=1e-6, atol=1e-6, rtol=1e-5)


@needs_torch
def test_the_features_do_not_change_when_molecules_and_probes_move_together(series):
    res = _fit(series, steps=0)
    shift = np.array([3.0, -2.0, 5.0])
    moved = dict(series["graph"], xyz=[np.asarray(x, float) + shift for x in series["graph"]["xyz"]])
    res2 = dataclasses.replace(res, centres=res.centres + shift)
    assert np.allclose(PT.features(res, series["graph"]), PT.features(res2, moved), atol=1e-9)
    assert np.allclose(PT.predict(res, series["graph"], series["test"]),
                       PT.predict(res2, moved, series["test"]), atol=1e-9)


@needs_torch
@pytest.mark.parametrize("normalize", ["cosine", "mean"])
def test_the_weights_are_the_closed_form_ridge_solution(series, normalize):
    res = _fit(series, steps=0, learn_probes=False, learn_lam=False, normalize=normalize)
    tr = series["train"]
    Z = PT.features(res, series["graph"], tr)
    y = series["y"][tr]
    n = len(tr)
    s, v = Z.sum(0), Z.T @ y
    Amat = Z.T @ Z - np.outer(s, s) / n + 0.05 * np.eye(Z.shape[1])
    Amat = Amat + 1e-10 * Amat.diagonal().mean() * np.eye(Z.shape[1])
    w = np.linalg.solve(Amat, v - s * y.sum() / n)
    assert np.allclose(res.coef, w, rtol=1e-6, atol=1e-8)
    assert np.isclose(res.bias, (y.sum() - s @ w) / n, atol=1e-8)
    assert np.allclose(PT.predict(res, series["graph"], tr), Z @ w + res.bias, atol=1e-8)
    assert np.allclose(res.pred[series["test"]], PT.predict(res, series["graph"], series["test"]))


@needs_torch
def test_the_cofield_reproduces_the_prediction_as_a_sum_of_gaussians(series):
    res = _fit(series, normalize="mean", steps=3)
    g = series["graph"]
    rows = series["test"]
    total = np.full(len(rows), res.bias)
    for f in range(len(g["names"])):
        centres, coef, t = PT.cofield_gaussians(res, f)
        x, w, c = (np.asarray(g[k][f], float)[rows] for k in ("xyz", "w", "c"))
        d2 = ((x[:, :, None, :] - centres[None, None]) ** 2).sum(-1)
        s = c[:, :, None] + t[None, None, :]
        z = (2.0 * math.pi / res.alpha[f]) / s
        E = np.exp(-res.alpha[f] * c[:, :, None] * t[None, None] / (2.0 * s) * d2) * z ** 1.5
        r = np.einsum("ba,bap->bp", w, E)
        total += (r * coef[None, :]).sum(1) / res.scale[f]
    assert np.allclose(total, PT.predict(res, g, rows), atol=1e-8)


@needs_torch
def test_training_the_probes_lowers_the_criterion_and_is_repeatable(series):
    res = _fit(series, steps=8)
    cv = [h["cv"] for h in res.history]
    assert res.evaluations >= 3 and min(cv) < cv[0]
    assert res.moves().max() > 0 and np.all(res.moves() <= PT.CENTRE_BOUND + 1e-9)
    assert np.all(np.abs(res.theta) <= PT.WIDTH_BOUND + 1e-9)
    again = _fit(series, steps=8)
    assert np.array_equal(res.pred[series["test"]], again.pred[series["test"]])
    fixed = _fit(series, steps=8, learn_probes=False)
    assert np.array_equal(fixed.centres, fixed.centres0) and np.all(fixed.theta == 0)
    assert fixed.start["weights"] == 1 and res.start["weights"] == 12 * 4 + 1


@needs_torch
def test_the_second_layer_starts_close_to_the_first_and_has_no_cofield(series):
    one = _fit(series, steps=0)
    two = _fit(series, steps=0, depth=2)
    assert abs(two.history[0]["cv"] - one.history[0]["cv"]) < 0.05 * one.history[0]["cv"]
    assert two.W.shape == (36, PT.HIDDEN) and two.a.shape == (PT.HIDDEN,)
    assert PT.features(two, series["graph"]).shape[1] == 36 + PT.HIDDEN
    trained = _fit(series, steps=4, depth=2)
    assert np.all(np.isfinite(trained.pred[series["test"]]))
    with pytest.raises(ValueError, match="no co-field"):
        PT.cofield_gaussians(two, 0)


@needs_torch
def test_wrong_settings_are_refused(series):
    with pytest.raises(ValueError, match="depth"):
        _fit(series, depth=3)
    with pytest.raises(ValueError, match="normalize"):
        _fit(series, normalize="other", steps=0)

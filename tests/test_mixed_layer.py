"""The mixed kernel layer: the linear kernel plus a Gaussian one, with the weights set by the evidence.

What has to hold: the layer is the weighted sum it says it is; its weights come from the
activities and are therefore derived again inside every fold of a cross-validation; it is searched
by the evidence and refuses a cross-validated search; it refuses what its weights cannot serve
(classification, support-vector learners, a warped activity, site models); it survives saving.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from cmfqsar import model as cm  # noqa: E402
from cmfqsar.dataio import load_model, save_model  # noqa: E402
from cmfqsar.fields import AtomTable, FieldSet, build_fields  # noqa: E402
from cmfqsar.model import (CMFModel, MIXED_MAX_ROWS, grid_search, mix_apply,  # noqa: E402
                           mixed_layer_weights, nested_cv)

SMILES = ["c1ccccc1O", "c1ccccc1N", "c1ccccc1C", "c1ccccc1Cl", "c1ccccc1F",
          "c1ccc(F)cc1O", "c1ccc(C)cc1O", "c1ccc(Cl)cc1N", "c1ccc(O)cc1C",
          "c1ccc(N)cc1C", "c1ccc(Cl)cc1C", "c1ccc(F)cc1N", "c1ccccc1Br",
          "c1ccc(C)cc1C", "CCCCO", "CCCCN", "CCCOC", "CCCCC", "CCOCC", "CCCCF"]


def _dataset():
    from rdkit import Chem
    from rdkit.Chem import AllChem
    fs = FieldSet.create(physchem=["steric", "electrostatic"], alpha=0.6)
    mf = []
    for i, s in enumerate(SMILES):
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        p = AllChem.ETKDGv3()
        p.randomSeed = 7 + i
        AllChem.EmbedMolecule(m, p)
        AllChem.MMFFOptimizeMolecule(m)
        Chem.SanitizeMol(m)
        mf.append(build_fields(m, fs, f"m{i}"))
    n_atoms = np.array([m.coords.shape[0] for m in mf], float)
    y = (n_atoms - n_atoms.mean()) / n_atoms.std()
    y = y + 0.4 * y * np.roll(y, 1) + 0.05 * np.random.RandomState(3).normal(size=len(y))
    return mf, y, fs


@pytest.fixture(scope="module")
def data():
    return _dataset()


def _fit(data, layer="mixed", **kw):
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    m = CMFModel(fieldset=fs.copy(), method=kw.pop("method", "krr"),
                 params=kw.pop("params", {"lam": 0.01}), normalize=kw.pop("normalize", True),
                 kernel_layer=layer, **kw)
    m.fit(table, y, cv_folds=kw.pop("cv_folds", 0))
    return m, table, y


def test_the_layer_is_the_weighted_sum_of_the_linear_and_the_gaussian_kernel(data):
    m, table, y = _fit(data, normalize=False)
    K = m.joint_kernel(m.K_fields_train)
    d = np.diag(K)
    w_lin, w_gauss = m.mixed_weights()
    g = m.gamma_scale_
    expected = w_lin * K + w_gauss * np.exp(-g * np.maximum(d[:, None] + d[None, :] - 2 * K, 0))
    assert np.allclose(m.apply_layer(K, d, d), expected)
    assert w_lin >= 0.0 and w_gauss >= 0.0 and w_lin + w_gauss > 0.0
    # the diagonal the learner sees, from the linear one
    assert np.allclose(m.self_after_layer(d), np.diag(m.apply_layer(K, d, d)))


def test_the_weights_follow_the_activity(data):
    """A target that is a sum over the atoms asks for the linear kernel, a curved one for the Gaussian."""
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    base = CMFModel(fieldset=fs.copy(), normalize=True)
    base.prepare_training_kernels(table)
    K = base.joint_kernel(base.K_fields_train)
    rs = np.random.RandomState(0)
    lin = K @ rs.normal(size=len(K))
    lin = (lin - lin.mean()) / lin.std()
    d2 = np.diag(K)[:, None] + np.diag(K)[None, :] - 2 * K
    curved = np.sin(4.0 * lin) + 0.0 * lin
    w_lin_l, w_gauss_l, _ = mixed_layer_weights(K, lin)
    w_lin_c, w_gauss_c, _ = mixed_layer_weights(K, curved)
    assert w_gauss_c / (w_lin_c + w_gauss_c) > w_gauss_l / (w_lin_l + w_gauss_l)
    assert d2.shape == K.shape


def test_a_subset_is_used_when_there_are_too_many_molecules(data, monkeypatch):
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    base = CMFModel(fieldset=fs.copy(), normalize=True)
    base.prepare_training_kernels(table)
    K = base.joint_kernel(base.K_fields_train)
    seen = []
    import cmfqsar.mixing as mx
    real = mx.evidence_mixing

    def spy(stack, yy, **kw):
        seen.append(stack.shape[1])
        return real(stack, yy, **kw)

    monkeypatch.setattr(mx, "evidence_mixing", spy)
    a = mixed_layer_weights(K, y, max_rows=12)
    b = mixed_layer_weights(K, y, max_rows=12)
    assert seen == [12, 12] and a == b                  # a fixed subset, the same every time
    assert MIXED_MAX_ROWS >= 1000


def test_the_cross_validation_derives_the_weights_inside_every_fold(data, monkeypatch):
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    sizes = []
    real = cm.mixed_layer_weights

    def spy(K, yy, *a, **kw):
        sizes.append(len(yy))
        return real(K, yy, *a, **kw)

    monkeypatch.setattr(cm, "mixed_layer_weights", spy)
    m = CMFModel(fieldset=fs.copy(), method="krr", params={"lam": 0.01}, normalize=True,
                 kernel_layer="mixed")
    m.fit(table, y, cv_folds=5, cv_seed=0)
    n = len(y)
    assert sizes[0] == n                                # the final model: all molecules
    folds = sizes[1:]
    assert len(folds) == 5 and all(0 < s < n for s in folds)
    assert sum(n - s for s in folds) == n               # every molecule is left out once
    assert np.isfinite(m.stats.q2)


def test_predictions_and_a_saved_model_agree(data, tmp_path):
    mf, y, fs = data
    m, table, _ = _fit(data)
    test = AtomTable.from_molecules(mf[:5])
    path = os.path.join(str(tmp_path), "m.cmf")
    save_model(path, m)
    loaded, _extra = load_model(path)
    assert loaded.kernel_layer == "mixed"
    assert loaded.mixed_weights() == pytest.approx(m.mixed_weights())
    assert np.allclose(loaded.predict(test), m.predict(test))
    assert np.allclose(m.predict(table), m.learner_.predict(m.apply_layer(
        m.joint_kernel(m.K_fields_train), m.base_diag_, m.base_diag_)))


def test_the_search_needs_the_evidence_and_sets_the_weights(data):
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    m = CMFModel(fieldset=fs.copy(), method="krr", normalize=True, kernel_layer="mixed")
    with pytest.raises(ValueError, match="evidence"):
        grid_search(table, y, m, [0.6], lams=(0.01, 0.1), select="cv")
    res = grid_search(table, y, m, [0.5, 0.8], lams=(0.01, 0.1), select="evidence")
    assert res.best_params["lam"] in (0.01, 0.1)
    assert m.mixed_weights()[0] + m.mixed_weights()[1] > 0
    with pytest.raises(ValueError, match="mixed"):
        grid_search(table, y, CMFModel(fieldset=fs.copy(), kernel_layer="mixed"), [0.6],
                    lams=(0.1,), select="evidence", optimize_h=True)


def test_external_cross_validation_runs_with_the_evidence(data):
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    template = CMFModel(fieldset=fs.copy(), method="krr", normalize=True, kernel_layer="mixed")
    res = nested_cv(table, y, template, [0.6], lams=(0.01, 0.1), outer_folds=4, inner_folds=4,
                    seed=0, select="evidence", precompute=False)
    assert np.isfinite(res.q2_ex) and len(res.y_pred) == len(y)
    with pytest.raises(ValueError, match="evidence"):
        nested_cv(table, y, template, [0.6], lams=(0.01,), outer_folds=3, inner_folds=3,
                  seed=0, precompute=False)


@pytest.mark.parametrize("kwargs, text", [
    (dict(method="svr"), "krr or gp"),
    (dict(method="krr", warp=2), "monotone"),
])
def test_what_the_weights_cannot_serve_is_refused(data, kwargs, text):
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    m = CMFModel(fieldset=fs.copy(), kernel_layer="mixed", normalize=True, **kwargs)
    with pytest.raises(ValueError, match=text):
        m.fit(table, y, cv_folds=0)


def test_a_classifier_is_refused(data):
    mf, y, fs = data
    table = AtomTable.from_molecules(mf)
    m = CMFModel(fieldset=fs.copy(), task="classification", method="svc", kernel_layer="mixed",
                 normalize=True)
    with pytest.raises(ValueError, match="regression"):
        m.fit(table, (y > 0).astype(float), cv_folds=0)


def test_a_model_without_weights_says_so(data):
    mf, y, fs = data
    m = CMFModel(fieldset=fs.copy(), kernel_layer="mixed")
    with pytest.raises(RuntimeError, match="weights"):
        m.mixed_weights()


def test_mix_apply_is_the_sum_of_its_two_terms():
    rs = np.random.RandomState(1)
    X = rs.randn(6, 4)
    K = X @ X.T
    d = np.diag(K)
    got = mix_apply(K, d, d, 0.3, 0.7, 0.05)
    d2 = d[:, None] + d[None, :] - 2 * K
    assert np.allclose(got, 0.3 * K + 0.7 * np.exp(-0.05 * d2))


def test_the_command_builds_a_mixed_model(tmp_path, capsys):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from cmfqsar.cli import main
    sdf = os.path.join(str(tmp_path), "train.sdf")
    with Chem.SDWriter(sdf) as w:
        for k, smi in enumerate(SMILES[:12]):
            mol = Chem.AddHs(Chem.MolFromSmiles(smi))
            p = AllChem.ETKDGv3()
            p.randomSeed = k + 1
            AllChem.EmbedMolecule(mol, p)
            mol.SetProp("_Name", f"m{k}")
            mol.SetProp("activity", f"{4.0 + 0.5 * k + 0.05 * k * k:.2f}")
            w.write(mol)
    out = os.path.join(str(tmp_path), "m.cmf")
    common = ["build", sdf, "--activity", "activity", "--fields", "electrostatic,steric",
              "--alphas", "0.5", "--lams", "0.01,0.1", "--kernel-layer", "mixed", "--save", out]
    with pytest.raises(ValueError, match="evidence"):
        main(common)
    main(common + ["--select", "evidence"])
    assert os.path.exists(out)
    loaded, _extra = load_model(out)
    assert loaded.kernel_layer == "mixed" and loaded.mixed_weights()[0] >= 0.0

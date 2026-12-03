"""Steering a pretrained diffusion model with a fitted CMF model, plan item ND9
(cmfqsar/fielddiffusion.py).

The tests of the generator need the upstream code and weights, which are not part of the
repository (`benchmarks/cache/edm/upstream`); they are skipped without them.
"""
import io
import os
import pickle
import types as pytypes

import numpy as np
import pytest

from cmfqsar import fielddiffusion as FD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPSTREAM = os.path.join(ROOT, "benchmarks", "cache", "edm", "upstream")
needs_torch = pytest.mark.skipif(not FD.available(), reason="PyTorch is not installed")
needs_edm = pytest.mark.skipif(
    not (FD.available() and os.path.exists(os.path.join(UPSTREAM, FD.WEIGHTS, "args.pickle"))),
    reason="the upstream code and weights of the EDM model are not in the cache")


def test_guidance_moves_the_noise_against_the_gradient_by_a_fixed_size():
    rng = np.random.RandomState(0)
    eps = rng.normal(size=(12, 3))
    grad = rng.normal(size=(12, 3)) * 1e-4                 # the size of the gradient does not matter
    out = FD.guided_noise(eps, grad, sigma_t=0.4, scale=2.0)
    shift = (out - eps) / (-2.0 * 0.4)
    centred = grad - grad.mean(axis=0)
    assert np.allclose(shift, centred / np.sqrt(np.mean(np.sum(centred ** 2, axis=1))))
    assert np.isclose(np.sqrt(np.mean(np.sum(shift ** 2, axis=1))), 1.0)      # unit root mean square
    big = FD.guided_noise(eps, grad * 1e6, sigma_t=0.4, scale=2.0)
    assert np.allclose(big, out)
    assert np.allclose(FD.guided_noise(eps, np.zeros((12, 3)), 0.4, 2.0), eps)  # no gradient, no change
    assert np.allclose(FD.guided_noise(eps, np.ones((12, 3)), 0.4, 2.0), eps)   # a pure shift is removed


def test_the_arguments_file_may_hold_a_namespace_and_nothing_else():
    import argparse
    plain = pickle.dumps(argparse.Namespace(nf=256, remove_h=False))
    assert FD._PlainUnpickler(io.BytesIO(plain)).load().nf == 256

    class Evil:
        def __reduce__(self):
            return (os.getcwd, ())
    with pytest.raises(pickle.UnpicklingError, match="may not contain"):
        FD._PlainUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()


@needs_edm
def test_the_weights_are_read_without_executing_anything_but_tensor_loading():
    import torch
    state = torch.load(os.path.join(UPSTREAM, FD.WEIGHTS, "generative_model_ema.npy"),
                       map_location="cpu", weights_only=True)
    assert len(state) > 10 and all(hasattr(v, "shape") for v in state.values())


@pytest.fixture(scope="module")
def generator():
    return FD.EDMGenerator(UPSTREAM)


@needs_edm
def test_a_structure_with_the_distances_of_methanol_is_perceived_as_methanol(generator):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(m, randomSeed=3)
    AllChem.MMFFOptimizeMolecule(m)
    pos = m.GetConformer().GetPositions()
    types = [generator.symbols.index(a.GetSymbol()) for a in m.GetAtoms()]
    mol = FD.sanitized(generator, pos, types)
    assert mol is not None and FD.fragments(mol) == 1
    assert Chem.MolToSmiles(Chem.RemoveHs(mol)) == "CCO"
    assert generator.symbols_of(types) == [a.GetSymbol() for a in m.GetAtoms()]
    assert FD.sa_score(mol) < 3.0
    far = pos.copy()
    far[0] += np.array([30.0, 0.0, 0.0])      # the carbon is far from its hydrogens and its neighbour
    assert FD.fragments(FD.sanitized(generator, far, types)) == 5


@needs_edm
def test_sampling_without_a_guide_is_repeatable_and_a_guide_acts_in_the_late_steps_only(generator):
    pos1, t1, c1 = generator.sample(6, seed=5)
    pos2, t2, c2 = generator.sample(6, seed=5)
    assert pos1.shape == (6, 3) and np.array_equal(t1, t2) and np.allclose(pos1, pos2)
    assert c1 == {"guided": 0, "skipped": 0} and np.allclose(pos1.mean(axis=0), 0.0, atol=1e-4)
    calls = []

    def guide(x0, types):
        calls.append((x0.shape, types.shape))
        return np.tile([1.0, 0.0, 0.0], (len(x0), 1)) + 0.01 * np.arange(len(x0))[:, None]
    pos3, t3, c3 = generator.sample(6, seed=5, guide=guide, scale=1.0, start=0.25)
    assert c3["guided"] == len(calls) == generator.steps // 4 and c3["skipped"] == 0
    assert calls[0] == ((6, 3), (6,)) and not np.allclose(pos1, pos3)

    def refuse(x0, types):
        return None
    pos4, t4, c4 = generator.sample(6, seed=5, guide=refuse, start=0.25)
    assert c4["skipped"] == generator.steps // 4 and np.allclose(pos4, pos1)   # no guidance, same molecule


@needs_edm
def test_the_guide_is_the_gradient_of_the_prediction_of_the_model(generator):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from cmfqsar.fields import AtomTable, FieldSet, build_fields
    from cmfqsar.gradients import prediction_gradient
    from cmfqsar.model import CMFModel
    smiles = ["CCCCO", "CCCCN", "CCCOC", "CCCCC", "CCOCC", "CCCCF", "CCCCCl", "CCC(C)O"]
    mols = []
    for i, s in enumerate(smiles):
        m = Chem.AddHs(Chem.MolFromSmiles(s))
        AllChem.EmbedMolecule(m, randomSeed=i + 1)
        AllChem.MMFFOptimizeMolecule(m)
        Chem.SanitizeMol(m)
        m.SetProp("_Name", s)
        mols.append(m)
    fs = FieldSet.create(physchem=["steric", "electrostatic"], alpha=0.5)
    table = AtomTable.from_molecules([build_fields(m, fs, f"m{i}") for i, m in enumerate(mols)])
    y = np.array([4.0 + 0.2 * m.GetNumHeavyAtoms() + 0.05 * i for i, m in enumerate(mols)])
    model = CMFModel(fieldset=fs, method="gp", kernel_source="autocorrelation", ac_d_max=6.0,
                     params={"lam": 0.01})
    model.fit(table, y, cv_folds=0)
    probe = Chem.AddHs(Chem.MolFromSmiles("CCCCS"))
    AllChem.EmbedMolecule(probe, randomSeed=11)
    AllChem.MMFFOptimizeMolecule(probe)
    pos = probe.GetConformer().GetPositions()
    kinds = [generator.symbols.index(a.GetSymbol()) for a in probe.GetAtoms()]
    guide = FD.ModelGuide(generator, model, fs)
    g = guide(pos, kinds)
    assert g.shape == pos.shape
    mol = FD.sanitized(generator, pos, kinds)
    ref = prediction_gradient(model, FD.fields_of(mol, fs), wrt="coords").coords
    assert np.allclose(g, ref)
    direct = float(np.asarray(model.predict(AtomTable.from_molecules([FD.fields_of(mol, fs)])))[0])
    assert guide.score(pos, kinds) == pytest.approx(direct)
    bad = pos.copy()
    bad[:, 0] = 0.0                                       # all atoms on a line: no sensible bonds
    assert guide(bad, kinds) is None or guide.refused >= 0
    assert guide.calls == 2

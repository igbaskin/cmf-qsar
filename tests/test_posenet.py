"""A network that predicts the pose of a molecule in the frame of a series (plan item ND6)."""
import os
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

from cmfqsar import posenet as PN
from cmfqsar.fields import AtomTable, FieldSet, build_fields
from cmfqsar.kernels import atom_kernel_block

needs_torch = pytest.mark.skipif(not PN.available(), reason="PyTorch is not installed")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIELDS = ["electrostatic", "steric", "hydrophobic", "hba", "hbd"]


def _fieldset():
    return FieldSet.create(physchem=FIELDS, alpha=0.5, charge_model="gasteiger",
                           param_scheme="rdkit")


@pytest.fixture(scope="module")
def series():
    mols = [m for m in Chem.SDMolSupplier(os.path.join(ROOT, "examples", "openff", "jnk1.sdf"),
                                          removeHs=False) if m is not None][:8]
    fs = _fieldset()
    return fs, mols, [PN.featurise(m, fs, f"m{i}") for i, m in enumerate(mols)]


def _rot(seed=0):
    return Rotation.random(random_state=seed).as_matrix()


# ------------------------------------------------------------------ the molecule as the network sees it

def test_featurise_gives_the_invariant_features_of_the_heavy_atoms(series):
    fs, mols, pms = series
    pm = pms[0]
    n_heavy = sum(1 for a in mols[0].GetAtoms() if a.GetAtomicNum() > 1)
    assert pm.feats.shape == (n_heavy, PN.N_FEAT)
    assert pm.n_atoms == mols[0].GetNumAtoms() and pm.n_heavy == n_heavy
    assert pm.wall.shape == (pm.n_atoms, PN.N_FIELDS)
    assert np.allclose(pm.feats[:, :len(PN.ELEMENTS) + 1].sum(1), 1.0)      # one element each
    assert np.allclose(pm.xheavy, pm.xall[pm.heavy])


def test_featurise_does_not_depend_on_the_pose_of_the_molecule(series):
    fs, mols, pms = series
    m = Chem.Mol(mols[1])
    x = np.array(m.GetConformer().GetPositions()) @ _rot(2).T + 7.0
    m.GetConformer().SetPositions(x)
    again = PN.featurise(m, fs, "moved")
    assert np.allclose(again.feats, pms[1].feats, atol=1e-6)
    assert np.allclose(again.wall, pms[1].wall, atol=1e-9)


def test_featurise_refuses_other_field_sets_and_huge_molecules():
    fs = FieldSet.create(physchem=["electrostatic", "steric"], alpha=0.5)
    m = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(m, randomSeed=1)
    with pytest.raises(ValueError):
        PN.featurise(m, fs)
    big = Chem.AddHs(Chem.MolFromSmiles("C" * (PN.MAX_HEAVY + 5)))
    AllChem.EmbedMolecule(big, randomSeed=1)
    with pytest.raises(ValueError):
        PN.featurise(big, _fieldset())


def test_generated_conformations_have_the_atoms_of_the_molecule(series):
    fs, mols, _ = series
    pm = PN.featurise(mols[0], fs, "x", conformers=2)
    assert len(pm.conformers) == 2
    assert all(c.shape == pm.xall.shape for c in pm.conformers)
    assert not np.allclose(pm.conformers[0], pm.xall)


def test_with_coords_checks_the_shape(series):
    _, _, pms = series
    moved = pms[0].with_coords(pms[0].xall + 1.0)
    assert np.allclose(moved.xall, pms[0].xall + 1.0)
    with pytest.raises(ValueError):
        pms[0].with_coords(pms[0].xall[:-1])


# ------------------------------------------------------------------ the geometry

@needs_torch
def test_kabsch_recovers_a_rigid_motion_exactly():
    import torch
    rng = np.random.RandomState(0)
    y = rng.normal(size=(2, 12, 3)) * 2
    R = np.stack([_rot(1), _rot(2)])
    t = np.einsum("bij,bnj->bni", R, y) + np.array([[3.0, -1.0, 2.0], [0.5, 0.5, -4.0]])[:, None]
    Rp, yb, tb = PN.weighted_kabsch(torch.tensor(y), torch.tensor(t), torch.ones(2, 12))
    back = PN.apply_motion(torch.tensor(y), Rp, yb, tb).numpy()
    assert np.allclose(back, t, atol=1e-9)
    assert np.allclose(torch.linalg.det(Rp).numpy(), 1.0)


@needs_torch
def test_kabsch_never_returns_a_mirror_image():
    import torch
    rng = np.random.RandomState(1)
    y = rng.normal(size=(1, 10, 3)) * 2
    t = y * np.array([1.0, 1.0, -1.0])                  # the mirror image of y
    Rp, _, _ = PN.weighted_kabsch(torch.tensor(y), torch.tensor(t), torch.ones(1, 10))
    assert float(torch.linalg.det(Rp)) == pytest.approx(1.0)


@needs_torch
def test_kabsch_ignores_atoms_of_weight_zero():
    import torch
    rng = np.random.RandomState(2)
    y = rng.normal(size=(1, 14, 3)) * 2
    R = _rot(5)
    t = y @ R.T + 1.0
    t[:, -3:] += 9.0                                     # three atoms are somewhere else
    w = np.ones((1, 14))
    w[:, -3:] = 0.0
    Rp, yb, tb = PN.weighted_kabsch(torch.tensor(y), torch.tensor(t), torch.tensor(w))
    back = PN.apply_motion(torch.tensor(y), Rp, yb, tb).numpy()
    assert np.allclose(back[:, :-3], t[:, :-3], atol=1e-9)


@needs_torch
def test_the_kernel_is_the_kernel_of_the_engine(series):
    import torch
    fs, mols, pms = series
    a, b = pms[0], pms[1]
    mfa, mfb = build_fields(mols[0], fs, "a"), build_fields(mols[1], fs, "b")
    ref = atom_kernel_block(mfa.coords, mfa.weights, mfa.radii,
                            AtomTable.from_molecules([mfb]), fs.specs).sum(axis=1)[:, 0]
    T = lambda v: torch.as_tensor(np.asarray(v)[None], dtype=torch.float64)  # noqa: E731
    got = PN.field_kernel(T(a.xall), T(a.wall), T(a.rall), T(b.xall), T(b.wall), T(b.rall), 0.5,
                          [s.kind for s in fs.specs])[0].numpy()
    assert np.allclose(got, ref, rtol=1e-10)


@needs_torch
def test_the_kernel_distance_is_zero_for_the_same_pose_and_grows_with_the_move(series):
    import torch
    fs, _, pms = series
    pm = pms[2]
    kinds = [s.kind for s in fs.specs]
    T = lambda v: torch.as_tensor(np.asarray(v)[None], dtype=torch.float64)  # noqa: E731
    d = []
    for shift in (0.0, 0.5, 1.5, 4.0):
        moved = pm.xall + np.array([shift, 0.0, 0.0])
        d.append(float(PN.kernel_distance(T(moved), T(pm.xall), T(pm.wall), T(pm.rall), 0.5,
                                          kinds)))
    assert d[0] == pytest.approx(0.0, abs=1e-12)
    assert d[0] < d[1] < d[2] < d[3] <= 1.0 + 1e-9


@needs_torch
def test_the_kernel_distance_has_the_gradient_of_a_finite_difference(series):
    import torch
    fs, _, pms = series
    pm = pms[3]
    kinds = [s.kind for s in fs.specs]
    T = lambda v: torch.as_tensor(np.asarray(v)[None], dtype=torch.float64)  # noqa: E731
    x = T(pm.xall + 0.7).clone().requires_grad_(True)
    d = PN.kernel_distance(x, T(pm.xall), T(pm.wall), T(pm.rall), 0.5, kinds)
    d.backward()
    g = x.grad[0, 0, 0].item()
    h = 1e-5
    up = x.detach().clone()
    up[0, 0, 0] += h
    dn = x.detach().clone()
    dn[0, 0, 0] -= h
    num = (float(PN.kernel_distance(up, T(pm.xall), T(pm.wall), T(pm.rall), 0.5, kinds)) -
           float(PN.kernel_distance(dn, T(pm.xall), T(pm.wall), T(pm.rall), 0.5, kinds))) / (2 * h)
    assert g == pytest.approx(num, rel=1e-5, abs=1e-9)


@needs_torch
def test_the_kernel_distance_supports_only_gauss_and_steric_fields():
    import torch
    z = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError):
        PN.field_kernel(z, torch.zeros(1, 2, 1), torch.ones(1, 2), z, torch.zeros(1, 2, 1),
                        torch.ones(1, 2), 0.5, ["efield"])


# ------------------------------------------------------------------ the network

@needs_torch
def test_the_predicted_pose_does_not_depend_on_the_pose_the_molecule_arrives_in(series):
    import torch
    fs, _, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=3)
    net.net.double()                       # in single precision the noise is 1e-3 A; the exact
    net.dtype = torch.float64              # property is tested in double precision
    q, t = pms[3], pms[0]
    moved = q.xall @ _rot(4).T + np.array([5.0, -3.0, 8.0])
    p1, c1 = net.predict([q], t)
    p2, c2 = net.predict([q], t, coords=[moved])
    assert np.abs(p1[0] - p2[0]).max() < 1e-8
    assert abs(c1[0] - c2[0]) < 1e-8


@needs_torch
def test_the_prediction_is_a_rigid_placement_of_the_molecule(series):
    fs, _, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=3)
    q = pms[4]
    p, _ = net.predict([q], pms[0])
    d0 = np.linalg.norm(q.xall[:, None] - q.xall[None], axis=2)
    d1 = np.linalg.norm(p[0][:, None] - p[0][None], axis=2)
    assert np.abs(d0 - d1).max() < 1e-3                  # every distance inside the molecule is kept


@needs_torch
def test_a_molecule_gets_the_same_answer_alone_and_in_a_batch(series):
    fs, _, pms = series
    import torch
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=1)
    net.net.double()                                       # in single precision the noise of the
    net.dtype = torch.float64                              # fit (0.01 A) hides a leak of the mask
    alone, c_alone = net.predict([pms[1]], pms[0])
    many, c_many = net.predict([pms[5], pms[1], pms[6]], pms[0])
    assert np.abs(alone[0] - many[1]).max() < 1e-8        # padding does not change the answer
    assert abs(c_alone[0] - c_many[1]) < 1e-8


@needs_torch
def test_training_lowers_the_kernel_distance(series):
    fs, _, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=0)
    net.fit([pms], epochs=12, pairs_per_epoch=40, batch=8, lr=3e-3, seed=0)
    first, last = net.history[0].kernel_distance, net.history[-1].kernel_distance
    assert last < 0.7 * first
    assert all(np.isfinite(h.loss) for h in net.history)


@needs_torch
def test_the_state_survives_a_round_trip_through_a_file(series, tmp_path):
    fs, _, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=2)
    net.threshold = 0.123
    path = str(tmp_path / "net.pt")
    net.save(path)
    again = PN.PoseNetwork.load(path, fs)
    a, ca = net.predict([pms[1]], pms[0])
    b, cb = again.predict([pms[1]], pms[0])
    assert again.threshold == pytest.approx(0.123)
    assert np.allclose(a[0], b[0], atol=1e-6) and np.allclose(ca, cb, atol=1e-6)


@needs_torch
def test_place_in_frame_sets_the_coordinates_of_rdkit_molecules(series):
    fs, mols, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=2)
    m = Chem.Mol(mols[2])
    before = np.array(m.GetConformer().GetPositions())
    conf = PN.place_in_frame([m], net, pms[0], fs)
    after = np.array(m.GetConformer().GetPositions())
    assert len(conf) == 1 and np.isfinite(conf[0])
    assert not np.allclose(before, after)
    assert np.allclose(np.linalg.norm(before[:, None] - before[None], axis=2),
                       np.linalg.norm(after[:, None] - after[None], axis=2), atol=1e-3)


@needs_torch
def test_training_refuses_a_set_with_no_pair():
    fs = _fieldset()
    net = PN.PoseNetwork(fs, dim=16, layers=1, cross=1, heads=2, iters=1)
    with pytest.raises(ValueError):
        net.fit([[]], epochs=1)


# ------------------------------------------------------------------ the confidence threshold

@needs_torch
def test_the_threshold_is_the_largest_confidence_that_keeps_the_precision():
    fs = _fieldset()
    net = PN.PoseNetwork(fs, dim=16, layers=1, cross=1, heads=2, iters=1)
    conf = np.linspace(0.0, 1.0, 100)
    correct = conf < 0.5                                  # right below 0.5, wrong above
    thr = net.calibrate(conf, correct, precision=0.95, min_share=0.10)
    assert 0.45 <= thr <= 0.55
    assert net.threshold == thr


@needs_torch
def test_no_threshold_when_no_confidence_reaches_the_precision():
    fs = _fieldset()
    net = PN.PoseNetwork(fs, dim=16, layers=1, cross=1, heads=2, iters=1)
    conf = np.linspace(0.0, 1.0, 100)
    thr = net.calibrate(conf, np.zeros(100, bool))
    assert thr == PN.CONFIDENCE_FLOOR
    thr2 = net.calibrate(conf, np.arange(100) == 0, precision=0.95, min_share=0.10)
    assert thr2 == PN.CONFIDENCE_FLOOR                    # right, but for less than 10 % of the poses


# ------------------------------------------------------------------ the benchmark

@pytest.fixture(scope="module")
def bench():
    sys.path.insert(0, os.path.join(ROOT, "benchmarks"))
    import run_posenet
    return run_posenet


def test_a_protein_is_matched_by_name(bench):
    assert bench.same_protein("bace1", "bace") and bench.same_protein("hif2alpha", "hif2a")
    assert not bench.same_protein("cdk2", "cdk8") and not bench.same_protein("", "bace")


def test_the_training_groups_hold_out_the_judged_molecules_and_the_protein(bench, series):
    fs, mols, pms = series
    pool = {"openff/a": {"protein": "jnk1", "mols": list(pms)},
            "ross/x/b": {"protein": "p38", "mols": [PN.featurise(m, fs, f"b{i}")
                                                     for i, m in enumerate(mols)]}}
    banned = {pms[0].smiles, pms[1].smiles}
    groups, val, info = bench.training_groups(pool, banned, exclude_protein="p38")
    smiles = {m.smiles for g in groups for m in g} | {q.smiles for q, _ in val}
    assert not smiles & banned                            # no judged molecule
    assert info["series"] == 1                            # the series of p38 is out
    groups2, _, info2 = bench.training_groups(pool, banned)
    assert info2["series"] == 2


def test_the_interval_of_a_difference_is_that_of_the_paired_values(bench):
    rng = np.random.RandomState(0)
    a = rng.normal(size=400) + 0.5
    b = rng.normal(size=400)
    mean, lo, hi = bench.bootstrap_difference(a, b)
    assert lo < mean < hi and lo > 0                      # a is clearly above b
    mean2, lo2, hi2 = bench.bootstrap_difference(a, a)
    assert (mean2, lo2, hi2) == (0.0, 0.0, 0.0)


def _record(rmsd_s, rmsd_p, sec_s, sec_p, se_s, se_p):
    n = len(rmsd_s)
    obs = np.zeros(n)

    def row(r, sec, se):
        return {"rmsd": list(r), "seconds": list(sec), "pred": list(np.sqrt(se))}
    return {"n": n, "observed": list(obs), "train_mean": 0.0, "trusted": [True] * n,
            "rows": {"search": row(rmsd_s, sec_s, se_s), "pipeline": row(rmsd_p, sec_p, se_p)}}


def test_the_gate_is_met_when_the_pipeline_is_as_accurate_cheaper_and_not_worse(bench):
    n = 40
    rec = _record([0.1] * n, [0.1] * (n - 1) + [3.0], [1.5] * n, [0.3] * n,
                  np.full(n, 1.0), np.full(n, 1.0))
    g = bench.gate_verdict({"a": rec})
    assert g["met"] and g["i_accuracy"] and g["i_cost"] and g["ii_prediction"]
    assert g["factor"] == pytest.approx(5.0)


def test_the_gate_fails_on_cost_on_accuracy_and_on_the_prediction(bench):
    n = 40
    slow = bench.gate_verdict({"a": _record([0.1] * n, [0.1] * n, [1.0] * n, [1.2] * n,
                                            np.ones(n), np.ones(n))})
    assert not slow["i_cost"] and not slow["met"]
    lost = bench.gate_verdict({"a": _record([0.1] * n, [3.0] * 10 + [0.1] * 30, [1.0] * n,
                                            [0.2] * n, np.ones(n), np.ones(n))})
    assert not lost["i_accuracy"] and not lost["met"]
    worse = bench.gate_verdict({"a": _record([0.1] * n, [0.1] * n, [1.0] * n, [0.2] * n,
                                             np.ones(n), np.full(n, 4.0))})
    assert worse["i_accuracy"] and worse["i_cost"] and not worse["ii_prediction"]
    assert not worse["met"]


def test_the_fixed_settings_of_the_benchmark_are_those_it_states(bench):
    assert bench.ACCEPT == 1.0 and bench.PRECISION == 0.95 and bench.MIN_TRUSTED == 0.10
    assert bench.REFINE == {"restarts": 2, "max_rotation_deg": 30.0}
    assert bench.SEARCH == {"restarts": 20, "max_rotation_deg": 180.0}
    assert len(bench.SETS) == 16


def _rows(rmsd, sec, se=1.0):
    n = len(rmsd)
    return {"rmsd": list(rmsd), "seconds": [sec] * n, "pred": [float(np.sqrt(se))] * n}


def test_the_network_adds_value_only_if_no_blind_control_of_the_same_cost_comes_close(bench):
    n = 40
    rec = {"n": n, "observed": [0.0] * n, "train_mean": 0.0, "trusted": [True] * n,
           "rows": {"pipeline": _rows([0.1] * n, 0.46),
                    "blind_refine": _rows([5.0] * n, 0.45),
                    "search_2": _rows([0.1] * 20 + [5.0] * 20, 0.30),
                    "search_5": _rows([0.1] * n, 0.80)}}
    v = bench.control_verdict({"a": rec})
    assert v["adds_value"] and v["best_cheaper"] == "search_2"      # search_5 costs more, so it is no control
    assert v["cheapest_close"] == "search_5"
    rec["rows"]["search_3"] = _rows([0.1] * n, 0.44)                # as good and cheaper
    v = bench.control_verdict({"a": rec})
    assert not v["adds_value"] and v["best_cheaper"] == "search_3"
    assert v["cheapest_close"] == "search_3"


def test_the_generated_gate_counts_molecules_near_the_rigid_limit(bench):
    n = 40
    limit = [2.0] * n
    rec = {"n": n, "observed": [0.0] * n, "train_mean": 0.0, "trusted": [True] * n, "limit": limit,
           "rows": {"search": _rows([2.2] * n, 3.0), "pipeline": _rows([2.3] * n, 0.5),
                    "net": _rows([3.5] * n, 0.01)}}
    g = bench.generated_verdict({"a": rec})
    assert g["share"] == {"search": 1.0, "pipeline": 1.0, "net": 0.0}   # 0.5 A of the limit of 2.0
    assert g["met"] and g["factor"] == pytest.approx(6.0)
    rec["rows"]["pipeline"] = _rows([3.0] * 10 + [2.3] * 30, 0.5)
    g = bench.generated_verdict({"a": rec})
    assert not g["i_accuracy"] and not g["met"]
    rec["limit"] = [float("nan")] * n                                   # nothing to judge against
    assert bench.near_limit({"rmsd": [1.0] * n, "limit": rec["limit"]}).size == 0


def test_the_controls_are_those_the_benchmark_states(bench):
    assert bench.CONTROLS[0] == ("blind_refine", bench.REFINE)
    assert [k for k, _ in bench.CONTROLS[1:]] == ["search_1", "search_2", "search_3", "search_5"]
    assert all(c["max_rotation_deg"] == 180.0 for k, c in bench.CONTROLS[1:])
    assert bench.NEAR_LIMIT == 0.5


def _gen_records(tmp_path, bench, near_new, near_old, near_mcs, crystal_new=1.0, crystal_old=1.0,
                 se_net=1.0, se_mcs=1.0, n=40, tags=None):
    """Judge records of the four tags that gentrain_verdict reads, for one set."""
    import json
    name = bench.SETS[0]
    d = tmp_path / "judge"
    d.mkdir()
    limit = [2.0] * n

    def near(share):                       # rmsd within 0.5 A of the limit for this share of molecules
        k = int(round(share * n))
        return [2.2] * k + [4.0] * (n - k)

    def crystal(share):
        k = int(round(share * n))
        return [0.3] * k + [3.0] * (n - k)

    def rec(rows, lim=None):
        return {"n": n, "observed": [0.0] * n, "train_mean": 0.0, "trusted": [True] * 30 + [False] * 10,
                "limit": lim, "rows": rows}
    gen_new = rec({"net": _rows(near(near_new), 0.02, se_net), "refine": _rows(near(near_new), 0.4),
                   "pipeline": _rows(near(near_new), 0.4)}, limit)
    gen_old = rec({"net": _rows(near(near_old), 0.02), "mcs": _rows(near(near_mcs), 0.4, se_mcs)}, limit)
    cr_new = rec({"net": _rows(crystal(crystal_new), 0.02), "pipeline": _rows(crystal(1.0), 0.4)})
    cr_old = rec({"net": _rows(crystal(crystal_old), 0.02)})
    tags = tags or bench.GEN_VERDICT_TAGS
    for tag, r in ((tags[0], gen_new), (tags[1], gen_old), (tags[2], cr_new), (tags[3], cr_old)):
        (d / f"{name}__{tag}.json").write_text(json.dumps(r), encoding="utf-8")
    return str(tmp_path)


def test_training_with_generated_conformations_must_beat_the_better_of_net_and_mcs(bench, tmp_path):
    res = _gen_records(tmp_path, bench, near_new=0.95, near_old=0.80, near_mcs=0.85)
    v = bench.gentrain_verdict(res)
    assert v["share_new"] == pytest.approx(0.95) and v["best"] == "mcs"
    assert v["g1"] and v["g2"] and v["g3"] and v["met"]
    assert v["trusted"] == pytest.approx(0.75)


def test_the_generated_training_fails_on_a_small_gain_on_harm_and_on_the_prediction(bench, tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    small = bench.gentrain_verdict(_gen_records(a, bench, 0.875, 0.80, 0.85))     # 2.5 points above mcs
    assert not small["g1"] and not small["met"]
    b = tmp_path / "b"
    b.mkdir()
    harm = bench.gentrain_verdict(_gen_records(b, bench, 0.95, 0.80, 0.85, crystal_new=0.90,
                                               crystal_old=1.0))
    assert harm["g1"] and not harm["g2"] and not harm["met"]
    c = tmp_path / "c"
    c.mkdir()
    worse = bench.gentrain_verdict(_gen_records(c, bench, 0.95, 0.80, 0.85, se_net=9.0, se_mcs=1.0))
    assert worse["g1"] and not worse["g3"] and not worse["met"]


def test_the_generated_training_is_not_judged_without_all_four_records(bench, tmp_path):
    assert bench.gentrain_verdict(str(tmp_path)) is None


def test_conformations_are_attached_to_the_molecules_of_the_pool(bench, series):
    fs, mols, pms = series
    pool = {"openff/a": {"protein": "jnk1", "mols": list(pms)}}
    conf = {bench.conformer_key("openff/a", pms[0]): [pms[0].xall + 1.0, pms[0].xall + 2.0]}
    assert bench.attach_conformers(pool, conf) == 1
    assert len(pms[0].conformers) == 2 and pms[1].conformers == []
    assert np.allclose(pms[0].conformers[0], pms[0].xall + 1.0)


def test_the_generated_training_uses_the_settings_it_states(bench):
    assert bench.GEN_SHARE == 0.5 and bench.GEN_CONFORMERS == 4 and bench.GAIN == 0.05
    assert bench.GEN_TRAIN == dict(bench.TRAIN, generated_share=0.5)
    assert bench.GEN_TAGS == {"gen_generated": "generated", "gen_crystal": "control"}
    assert bench.GEN_SEED + bench.GEN_CONFORMERS <= bench.GEN_VAL_SEED


def test_the_leave_one_protein_out_test_reads_its_own_four_tags(bench, tmp_path):
    assert bench.LOSO_VERDICT_TAGS == ("gen_loso_generated", "loso_generated", "gen_loso_crystal", "loso")
    res = _gen_records(tmp_path, bench, 0.95, 0.80, 0.85, tags=bench.LOSO_VERDICT_TAGS)
    v = bench.gentrain_verdict(res, bench.LOSO_VERDICT_TAGS)
    assert v["met"] and v["share_new"] == pytest.approx(0.95)
    assert bench.gentrain_verdict(res) is None            # the tags of the pooled model are not there


def test_every_judging_tag_has_a_network_file_and_a_record_to_reuse(bench):
    for tag in bench.LOSO_TAGS:
        name = os.path.basename(bench.model_path(tag, "jnk1"))
        assert name == ("loso_jnk1.pt" if tag == "loso_generated" else "genloso_jnk1.pt")
    assert bench.model_path("gen_loso_crystal", "p38").endswith("genloso_p38.pt")
    assert bench.model_path("gen_generated", "p38").endswith("gentrained.pt")
    assert bench.model_path("pooled", "p38").endswith("pooled.pt")
    assert set(bench.GENERATED_TAGS) >= {"generated", "gen_generated", "loso_generated", "gen_loso_generated"}
    assert bench.GEN_LOSO_TRAIN == dict(bench.LOSO_TRAIN, generated_share=0.5)


@needs_torch
def test_the_signals_are_returned_only_when_asked_for(series):
    fs, _, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=3)
    assert len(net.predict([pms[3]], pms[0])) == 2
    poses, conf, sig = net.predict([pms[3], pms[4]], pms[0], signals=True)
    assert set(sig) == {"drift", "overlap", "cycle"}
    assert all(v.shape == (2,) and np.all(np.isfinite(v)) and np.all(v >= 0) for v in sig.values())
    assert np.all(sig["overlap"] <= 1.0 + 1e-6)                # a normalised overlap is at most 1


@needs_torch
def test_the_signals_do_not_depend_on_the_pose_the_molecule_arrives_in(series):
    import torch
    fs, _, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=3, seed=3)
    net.net.double()
    net.dtype = torch.float64
    q, t = pms[3], pms[0]
    moved = q.xall @ _rot(4).T + np.array([5.0, -3.0, 8.0])
    s1 = net.predict([q], t, signals=True)[2]
    s2 = net.predict([q], t, coords=[moved], signals=True)[2]
    for key in s1:
        assert abs(s1[key][0] - s2[key][0]) < 1e-6, key


@needs_torch
def test_a_molecule_gets_the_same_signals_alone_and_in_a_batch(series):
    import torch
    fs, _, pms = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=1)
    net.net.double()
    net.dtype = torch.float64
    alone = net.predict([pms[1]], pms[0], signals=True)[2]
    many = net.predict([pms[5], pms[1], pms[6]], pms[0], signals=True)[2]
    for key in alone:
        assert abs(alone[key][0] - many[key][1]) < 1e-6, key


def test_the_auroc_ranks_failing_poses_above_the_others(bench):
    bad = np.array([True, True, False, False, False])
    assert bench.auroc([5, 4, 3, 2, 1], bad) == 1.0
    assert bench.auroc([1, 2, 3, 4, 5], bad) == 0.0
    assert bench.auroc([1, 1, 1, 1, 1], bad) == 0.5                  # ties count one half
    assert np.isnan(bench.auroc([1, 2, 3], [False, False, False]))   # no failing pose: no ranking


def test_the_routing_sends_the_largest_signals_to_the_other_method(bench):
    signal = np.array([0.1, 0.9, 0.5, 0.7, 0.2, 0.3, 0.4, 0.6, 0.8, 0.0])
    net = np.zeros(10, bool)
    other = np.ones(10, bool)
    r = bench.routed(signal, net, other, share=0.3)
    assert list(np.where(r)[0]) == [1, 3, 8]                         # the three largest signals
    net_found = np.array([True, False, True, False, True, True, True, True, False, True])
    r = bench._oracle_route(net_found, other, share=0.3)
    assert r.all()                                                  # the three failures are sent
    r = bench._oracle_route(net_found, other, share=0.2)
    assert r.sum() == 9 and not r[8]                                # only the budget (2 of 3) is sent


@needs_torch
def test_the_threshold_function_is_the_one_the_network_uses(bench, series):
    from cmfqsar import posenet as PN
    fs, _, _ = series
    net = PN.PoseNetwork(fs, dim=16, layers=2, cross=1, heads=2, iters=2, seed=3)
    conf = np.linspace(0.0, 1.0, 40)
    ok = conf < 0.6
    assert PN.calibrate_threshold(conf, ok, 0.95, 0.1) == net.calibrate(conf, ok, 0.95, 0.1)
    assert PN.calibrate_threshold(conf, ~ok, 0.95, 0.1) == PN.CONFIDENCE_FLOOR


def test_a_failure_of_a_generated_conformation_is_measured_from_the_rigid_limit(bench):
    rec = {"rows": {"net": {"rmsd": [1.4, 1.4, 1.4]}}, "limit": [1.0, 0.5, float("nan")]}
    assert list(bench.found_pose("generated", rec, "net")) == [True, False, False]
    assert list(bench.found_pose("loso", rec, "net")) == [False, False, False]      # 1 A for crystal


def _trust_data(bench, informative, seed=0, n=140):
    rng = np.random.RandomState(seed)
    out = {}
    for tag in bench.TRUST_TAGS:
        net_found = rng.rand(n) > 0.25
        d = {"net_found": net_found, "mcs_found": rng.rand(n) < 0.86, "refine_found": np.ones(n, bool),
             "set": np.array(["a"] * n), "threshold": {}}
        for sig in bench.TRUST_SIGNALS:
            d[sig] = rng.rand(n)
            d["threshold"][sig] = np.full(n, 0.5)
        if informative:
            d[informative] = (~net_found) * 1.0 + 0.1 * rng.rand(n)
        out[tag] = d
    return out


def test_a_signal_that_ranks_the_failures_replaces_the_head(bench):
    v = bench.trust_verdict(_trust_data(bench, "cycle"), resamples=300)
    assert v["chosen"] == "cycle"
    c = v["candidates"]["cycle"]
    assert c["t1"] and c["t2"] and c["t3"]
    assert v["auroc"]["cycle"]["mean"] > 0.95 and abs(v["auroc"]["head"]["mean"] - 0.5) < 0.1
    assert v["oracle_share"] > v["mcs_share"]


def test_no_signal_replaces_the_head_when_none_ranks_the_failures(bench):
    v = bench.trust_verdict(_trust_data(bench, None), resamples=300)
    assert v["chosen"] is None
    assert not any(c["passes"] for c in v["candidates"].values())


def test_the_trust_test_needs_all_eight_conditions(bench):
    data = _trust_data(bench, "cycle")
    del data["loso"]
    assert bench.trust_verdict(data, resamples=50) is None
    assert bench.trust_verdict({}) is None


def test_the_trust_settings_are_those_the_benchmark_states(bench):
    assert bench.TRUST_SEND == 0.30 and bench.TRUST_GAIN_AUC == 0.08 and bench.TRUST_GAIN_ROUTED == 0.05
    assert bench.TRUST_SLACK == 0.02 and bench.TRUST_UNTRUSTED == (0.10, 0.60)
    assert bench.TRUST_SIGNALS == ("head", "drift", "overlap", "cycle", "pair")
    assert set(bench.TRUST_RANK_TAGS) <= set(bench.TRUST_TAGS) and len(bench.TRUST_TAGS) == 8
    assert bench.TRUST_ROUTE_TAGS == ("loso_generated", "gen_loso_generated")
    for tags in bench.TRUST_GROUPS.values():             # both networks of a group have a network file
        assert len({bench.model_path(t, "p38") for t in tags}) == 2

"""A pretrained 3D representation as a kernel view (plan item ND8)."""
import numpy as np
import pytest

from cmfqsar import deviceview as DV
from cmfqsar import pretrained as P


def _state(n=5, c=7, seed=0):
    return np.random.default_rng(seed).normal(size=(n, 9, c))


def _orthogonal(k, rng):
    q, _r = np.linalg.qr(rng.normal(size=(k, k)))
    return q


def test_invariant_features_have_three_numbers_per_channel():
    f = P.invariant_features(_state())
    assert f.shape == (5, 21)
    assert np.all(f[:, 7:] >= 0.0)


def test_invariant_features_do_not_change_when_the_degrees_rotate():
    rng = np.random.default_rng(1)
    s = _state()
    t = s.copy()
    t[:, 1:4, :] = np.einsum("ij,ajc->aic", _orthogonal(3, rng), s[:, 1:4, :])
    t[:, 4:9, :] = np.einsum("ij,ajc->aic", _orthogonal(5, rng), s[:, 4:9, :])
    assert not np.allclose(s, t)
    assert np.allclose(P.invariant_features(s), P.invariant_features(t))


def test_invariant_features_refuse_a_wrong_shape():
    with pytest.raises(ValueError):
        P.invariant_features(np.zeros((4, 8, 3)))
    with pytest.raises(ValueError):
        P.invariant_features(np.zeros((9, 3)))


def test_pool_mean_and_sum_do_not_depend_on_the_order_of_atoms():
    f = P.invariant_features(_state())
    perm = np.random.default_rng(2).permutation(len(f))
    assert np.allclose(P.pool(f, "mean"), P.pool(f[perm], "mean"))
    assert np.allclose(P.pool(f, "sum"), len(f) * P.pool(f, "mean"))
    with pytest.raises(ValueError):
        P.pool(f, "max")


def test_embedding_kernel_equals_the_device_view_with_every_molecule_as_training():
    V = np.random.default_rng(3).normal(size=(30, 6))
    K = P.embedding_kernel(V, width=1.0)
    assert np.allclose(K, DV.gaussian_view(V, np.arange(30), 1.0))
    assert np.allclose(np.diag(K), 1.0)
    assert np.linalg.eigvalsh(K).min() > -1e-9


def test_embedding_kernel_does_not_depend_on_the_scale_of_the_vectors():
    V = np.random.default_rng(4).normal(size=(20, 5))
    assert np.allclose(P.embedding_kernel(V), P.embedding_kernel(5.0 * V + 3.0), atol=1e-10)


def test_spin_multiplicity_follows_the_parity_of_the_electrons():
    assert P.electrons_and_spin([8, 1, 1], 0) == 1          # water, 10 electrons
    assert P.electrons_and_spin([6, 1, 1, 1], 0) == 2       # methyl radical, 9 electrons
    assert P.electrons_and_spin([6, 1, 1, 1], -1) == 1      # methyl anion, 10 electrons
    assert P.electrons_and_spin([7, 1, 1, 1, 1], 1) == 1    # ammonium, 10 electrons


def test_write_and_read_embeddings_round_trip(tmp_path):
    p = tmp_path / "e.npz"
    mean = np.arange(12, dtype=float).reshape(3, 4)
    P.write_embeddings(str(p), ["a", "b", "c"], mean, 2 * mean, energy=np.arange(3.0))
    d = P.read_embeddings(str(p))
    assert list(d["names"]) == ["a", "b", "c"]
    assert np.allclose(d["mean"], mean) and np.allclose(d["sum"], 2 * mean)
    assert np.allclose(d["energy"], [0, 1, 2])


def test_read_embeddings_refuses_a_file_without_one_row_per_molecule(tmp_path):
    p = tmp_path / "bad.npz"
    np.savez(p, names=np.array(["a", "b"]), mean=np.zeros((3, 4)), sum=np.zeros((3, 4)))
    with pytest.raises(ValueError):
        P.read_embeddings(str(p))


def test_embed_molecules_needs_the_model_package():
    pytest.importorskip("fairchem.core")

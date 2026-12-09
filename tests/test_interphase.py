"""Tests for benchmarks/run_interphase.py: part (a) of plan item BT13.

The pairs of species and the potentials are formed from the graphs of the species. The tests
check what a mistake would spoil without any sign: the key must not depend on the numbering of
the atoms, the sign of a reduction and of an oxidation must be right, only closed-shell reactants
may be paired, and the models must be fitted without the held-out group.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))

import run_interphase as RI                                                  # noqa: E402

#: ethylene carbonate with its hydrogen atoms
EC = (["C", "O", "O", "O", "C", "C"] + ["H"] * 4,
      [[0, 1], [0, 2], [0, 3], [2, 4], [3, 5], [4, 5], [4, 6], [4, 7], [5, 8], [5, 9]])


def renumber(species, bonds, perm):
    """The same graph with atom i called perm[i]."""
    new = [None] * len(species)
    for i, p in enumerate(perm):
        new[p] = species[i]
    return new, [[perm[a], perm[b]] for a, b in bonds]


def test_the_graph_key_does_not_depend_on_the_numbering_of_the_atoms():
    sp, bonds = EC
    rng = np.random.default_rng(1)
    key = RI.graph_key(sp, bonds)
    for _ in range(5):
        perm = [int(v) for v in rng.permutation(len(sp))]
        assert RI.graph_key(*renumber(sp, bonds, perm)) == key


def test_the_graph_key_tells_two_isomers_apart():
    sp, bonds = EC
    # the open chain with the same formula: C-C-O-C(=O)-O with a ring bond removed
    chain = [b for b in bonds if b != [3, 5]]
    assert RI.graph_key(sp, chain) != RI.graph_key(sp, bonds)


def test_atoms_that_the_connectivity_cannot_tell_apart_share_a_label():
    sp, bonds = EC
    lab = RI.atom_labels(sp, bonds)
    assert lab[6] == lab[7] == lab[8] == lab[9]          # the four hydrogen atoms of the ring
    assert lab[2] == lab[3]                              # the two ring oxygen atoms
    assert lab[1] != lab[2]                              # the carbonyl oxygen is another atom


def test_the_potential_has_the_right_sign_and_reference():
    # a reduction is easier (higher potential) when the product has the lower free energy
    easy = RI.potential(-10.0, -11.0, "reduction")
    hard = RI.potential(-10.0, -9.0, "reduction")
    assert easy > hard
    assert easy == pytest.approx(1.0 - RI.LI_REFERENCE_V)
    # an oxidation is easier (lower potential) when the product has the lower free energy
    assert RI.potential(-10.0, -11.0, "oxidation") < RI.potential(-10.0, -9.0, "oxidation")
    assert RI.potential(-10.0, -9.0, "oxidation") == pytest.approx(1.0 - RI.LI_REFERENCE_V)
    assert RI.LI_REFERENCE_V == pytest.approx(1.40)


def _record(sid, charge, mult, g, species=None, bonds=None):
    sp, bd = species or EC[0], bonds or EC[1]
    return {"id": sid, "charge": charge, "mult": mult, "species": sp, "xyz": [[0, 0, 0]] * len(sp),
            "bonds": bd, "g": {RI.FREE_ENERGY: g, "shifted_rrho_eV": g, "eV": g},
            "resp": None, "mulliken": None, "spin": None}


def test_only_a_closed_shell_reactant_is_paired_with_the_radical_ion_of_its_graph():
    recs = [_record("a", 0, 1, -10.0), _record("b", -1, 2, -11.0), _record("c", 1, 2, -9.0),
            _record("d", -1, 1, -5.0)]       # a closed-shell anion of the same graph: no pair
    prs = RI.pairs(recs)
    kinds = {(p["kind"], p["id"], p["partner"]) for p in prs}
    assert ("reduction", "a", "b") in kinds
    assert ("oxidation", "a", "c") in kinds
    assert all(p["id"] == "a" for p in prs)           # 'd' has no radical partner at charge -2
    red = [p for p in prs if p["kind"] == "reduction"][0]
    assert red["E"] == pytest.approx(RI.potential(-10.0, -11.0, "reduction"))


def test_the_lowest_free_energy_of_a_graph_charge_and_spin_is_kept():
    recs = [_record("a", 0, 1, -10.0), _record("b1", -1, 2, -10.5), _record("b2", -1, 2, -11.0)]
    prs = RI.pairs(recs)
    assert [p["partner"] for p in prs if p["kind"] == "reduction"] == ["b2"]


def test_a_reduction_that_breaks_a_bond_is_not_a_pair():
    sp, bonds = EC
    opened = [b for b in bonds if b != [3, 5]]
    recs = [_record("a", 0, 1, -10.0), _record("b", -1, 2, -11.0, sp, opened)]
    assert RI.pairs(recs) == []


def test_families_are_given_in_the_order_phosphorus_sulfur_fluorine_carbonate_other():
    sp, bonds = EC
    assert RI.family_of(sp, bonds) == "carbonate"
    assert RI.family_of(["P"] + ["F"] * 6, [[0, i] for i in range(1, 7)]) == "phosphorus"
    assert RI.family_of(["S", "O", "O", "F", "C", "F", "F"], []) == "sulfur"
    assert RI.family_of(["C", "F", "H", "H", "H"], [[0, 1], [0, 2], [0, 3], [0, 4]]) == "fluorinated"
    assert RI.family_of(["C", "H", "H", "H", "H"], [[0, 1], [0, 2], [0, 3], [0, 4]]) == "other"


def test_the_spin_of_the_radical_ion_is_averaged_over_equivalent_atoms_whatever_its_numbering():
    sp, bonds = EC
    perm = [5, 4, 3, 2, 1, 0, 9, 8, 7, 6]
    sp2, bonds2 = renumber(sp, bonds, perm)
    spin = np.zeros(len(sp2))
    spin[perm[1]] = 0.6                              # the carbonyl oxygen
    spin[perm[8]] = 0.4                              # one ring hydrogen
    species = {
        "r": {"species": sp, "xyz": np.random.default_rng(0).normal(size=(10, 3)).tolist(),
              "bonds": bonds, "resp": [0.1] * 10, "charge": 0, "mult": 1},
        "q": {"species": sp2, "xyz": [[0, 0, 0]] * 10, "bonds": bonds2, "spin": spin.tolist(),
              "resp": [0.0] * 10, "charge": -1, "mult": 2},
    }
    xtb = {"r": {"fukui_plus": [0.1] * 10, "fukui_minus": [0.2] * 10}}
    row = {"id": "r", "partner": "q"}
    _, cols, _ = RI.species_table(row, species, xtb, "reduction")
    s = cols[:, RI.COLUMNS.index("spin")]
    assert s[1] == pytest.approx(0.6)                # the carbonyl oxygen keeps its population
    assert s[6:].tolist() == pytest.approx([0.1] * 4)   # the 0.4 is shared by the four hydrogens
    assert cols[:, RI.COLUMNS.index("fukui")].tolist() == pytest.approx([0.1] * 10)
    _, cols, _ = RI.species_table(row, species, xtb, "oxidation")
    assert cols[:, RI.COLUMNS.index("fukui")].tolist() == pytest.approx([0.2] * 10)


def test_the_nested_fit_uses_no_row_of_the_held_out_group_and_finds_a_line():
    rng = np.random.default_rng(0)
    n = 120
    x = rng.normal(size=(n, 1))
    y = 2.0 * x[:, 0] + 0.5
    K = x @ x.T + 1.0                       # the constant gives the line an intercept
    groups = [str(i // 4) for i in range(n)]
    fit = RI.nested_ridge({"line": K}, y, groups, folds=5, inner=3, seed=0)
    assert np.all(np.isfinite(fit["predicted"]))
    assert np.max(np.abs(fit["predicted"] - y)) < 0.05
    # a label that no descriptor knows is not predicted from the other groups
    y2 = rng.normal(size=n)
    fit2 = RI.nested_ridge({"line": K}, y2, groups, folds=5, inner=3, seed=0)
    assert np.mean(np.abs(fit2["predicted"] - y2)) > 0.5 * np.mean(np.abs(y2 - y2.mean()))


def test_the_rank_correlation_of_a_monotone_map_is_one():
    a = np.array([1.0, 3.0, 2.0, 5.0])
    assert RI.spearman(a, np.exp(a)) == pytest.approx(1.0)
    assert RI.spearman(a, -a) == pytest.approx(-1.0)


def test_hydrogen_atoms_are_added_to_their_heavy_neighbour():
    sp, bonds = EC
    values = np.arange(1.0, 11.0)
    heavy, folded = RI.fold_to_heavy(values, sp, bonds)
    assert heavy.tolist() == [0, 1, 2, 3, 4, 5]
    # atoms 6 and 7 are bonded to atom 4, atoms 8 and 9 to atom 5
    assert folded.tolist() == pytest.approx([1, 2, 3, 4, 5 + 7 + 8, 6 + 9 + 10])
    assert folded.sum() == pytest.approx(values.sum())


def test_a_tie_for_the_most_spin_is_a_hit_for_every_atom_of_the_tie():
    spin = np.array([0.3, 0.3, 0.1, 0.3])
    assert RI.naming_scores(0, spin) == (pytest.approx(0.3), 1.0)
    assert RI.naming_scores(3, spin) == (pytest.approx(0.3), 1.0)
    assert RI.naming_scores(2, spin) == (pytest.approx(0.1), 0.0)


@pytest.mark.parametrize("normalize", [True, False])
def test_the_split_over_the_atoms_adds_up_to_the_prediction_of_the_fold(normalize):
    from cmfqsar.fields import MoleculeFields
    from cmfqsar import invariant as INV
    import run_cellmodel as RC
    rng = np.random.default_rng(3)
    mols = []
    for k in range(24):
        n = int(rng.integers(5, 9))
        mols.append(MoleculeFields(
            name=str(k), coords=rng.normal(scale=1.6, size=(n, 3)), weights=rng.normal(size=(n, 3)),
            radii=np.ones(n), symbols=["C"] * n, atom_types=["C"] * n,
            bonds=np.zeros((0, 2), int), charges=np.zeros(n), charge_source="file"))
    spec = INV.AutocorrelationSpec(d_max=6.0, step=1.0, sigma=1.0)
    X = INV.feature_matrix(mols, spec)
    scale = INV.channel_scale(X, 1)
    raw = INV.autocorrelation_kernel(X, n_bins=1, normalize=False)
    unit = float(np.mean(np.diag(raw)))
    K = INV.autocorrelation_kernel(X, n_bins=1) if normalize else RC.unit_kernel(raw)
    meta = {"k": {"X": X, "scale": scale, "spec": spec, "normalize": normalize,
                  "unit": 1.0 if normalize else unit}}
    y = rng.normal(size=len(mols))
    groups = [str(i // 2) for i in range(len(mols))]
    fit = RI.nested_ridge({"k": K}, y, groups, folds=4, inner=3, seed=0)
    for f in fit["fits"]:
        for i, contrib in RI.split_fit(f, meta, mols).items():
            assert contrib.shape == (len(mols[i].coords),)
            assert f["mean"] + contrib.sum() == pytest.approx(fit["predicted"][i], abs=1e-8)


# ------------------------------------------------------------- the lithium-coordinated sub-series
def _li_species():
    """Ethylene carbonate with one lithium atom bonded to its carbonyl oxygen atom (index 1)."""
    return {"species": EC[0] + ["Li"], "bonds": EC[1] + [[1, 10]]}


def _row(sid, charge, species, bonds, has_li):
    return {"id": sid, "charge": charge, "has_li": has_li, "key": RI.graph_key(species, bonds),
            "formula": RI.graph_key(species, bonds).split(":")[0], "E": 1.0, "family": "carbonate"}


def test_the_lithium_atoms_are_removed_and_the_bonds_renumbered():
    li = _li_species()
    # put the lithium atom first, so that every other index moves
    sp, bonds = renumber(li["species"], li["bonds"], [1 + i for i in range(10)] + [0])
    el, bd, n_li = RI.strip_lithium({"species": sp, "bonds": bonds})
    assert n_li == 1 and len(el) == 10 and "Li" not in el
    assert all(0 <= a < 10 and 0 <= b < 10 for a, b in bd)
    assert RI.graph_key(el, bd) == RI.graph_key(*EC)


def test_a_lithium_species_is_matched_to_its_free_molecule_at_the_charge_lowered_by_the_lithium(
        monkeypatch):
    li = _li_species()
    rows = [_row("li", 1, li["species"], li["bonds"], True),
            _row("free", 0, EC[0], EC[1], False),
            _row("wrong_charge", 1, EC[0], EC[1], False)]       # the same graph at charge +1
    species = {"li": li, "free": {"species": EC[0], "bonds": EC[1]}}
    monkeypatch.setattr(RI, "kind_rows", lambda kind: rows)
    monkeypatch.setattr(RI, "_load_series", lambda: ([], species, {}))
    got = RI.lithium_pairs("reduction")
    assert [(a["id"], b["id"]) for a, b in got] == [("li", "free")]


def test_a_lithium_species_without_a_free_molecule_in_the_series_is_left_out(monkeypatch):
    li = _li_species()
    monkeypatch.setattr(RI, "kind_rows", lambda kind: [_row("li", 1, li["species"], li["bonds"], True)])
    monkeypatch.setattr(RI, "_load_series", lambda: ([], {"li": li}, {}))
    assert RI.lithium_pairs("oxidation") == []


def test_the_comparisons_of_the_sub_series_name_models_that_are_fitted():
    for _, ref, model in RI.LITHIUM_COMPARISONS:
        assert ref in RI.LITHIUM_MODELS and model in RI.LITHIUM_MODELS
    gate = RI.LITHIUM_COMPARISONS[0]
    assert gate[1].endswith("free molecule") and gate[2].endswith("lithium species")
    assert gate[1].split(",")[0] == gate[2].split(",")[0]       # the same model on both sides


# ------------------------------------------------------------ the other free-energy columns
def _columns(delta=0.005, excludes=True, rank=0.9999):
    one = {"mean": -0.03, "low": -0.06, "high": -0.001, "excludes_zero": True}
    design = {"mean": -0.03 + delta, "low": -0.06, "high": -0.001, "excludes_zero": excludes,
              "main": one}
    return {c: {"rank_with_main": rank, "designs": {"families": design, "formulae": design}}
            for c in RI.OTHER_FREE_ENERGIES}


def test_the_finding_is_stable_when_every_reading_stays_close_to_the_main_column():
    rep = {k: {"columns": _columns()} for k in ("reduction", "oxidation")}
    assert RI.columns_stable(rep) is True


@pytest.mark.parametrize("change", [{"delta": 0.03}, {"excludes": False}, {"rank": 0.98}])
def test_the_finding_is_not_stable_when_one_condition_fails(change):
    rep = {"reduction": {"columns": _columns()}, "oxidation": {"columns": _columns(**change)}}
    assert RI.columns_stable(rep) is False


def test_a_missing_reading_gives_no_verdict():
    rep = {"reduction": {"columns": _columns()}, "oxidation": {}}
    assert RI.columns_stable(rep) is None
    cols = _columns()
    del cols[RI.OTHER_FREE_ENERGIES[1]]
    assert RI.columns_stable({"reduction": {"columns": cols}, "oxidation": {"columns": cols}}) is None

# ---------------------------------------------------------------------------- measured onsets
def _onset_row(kind, species, mid, note="", charge=0):
    return {"kind": kind, "species": species, "charge": charge, "low_V": mid, "high_V": mid,
            "mid_V": mid, "mixture": note.startswith("mixture"), "note": note}


def test_the_smiles_key_equals_the_key_of_the_series_for_the_same_molecule():
    assert RI.smiles_key("O=C1OCCO1") == RI.graph_key(*EC)
    assert RI.smiles_key("O=C1OCCO1") != RI.smiles_key("COC(=O)OC")


def test_a_mixture_value_is_not_a_value_for_a_single_species():
    rows = [_onset_row("oxidation", "DMC", 6.2, "mixture; range"), _onset_row("oxidation", "EC", 6.7)]
    sp = RI.onset_species(rows)
    assert sp[("oxidation", "DMC")]["measured"] is None
    assert sp[("oxidation", "DMC")]["mixture"] == [6.2]
    assert sp[("oxidation", "EC")]["measured"] == 6.7


def test_the_repeatability_is_the_largest_difference_between_two_values_of_one_species():
    rows = [_onset_row("oxidation", "A", 6.1), _onset_row("oxidation", "A", 5.3), _onset_row("oxidation", "B", 5.9),
            _onset_row("oxidation", "B", 5.0), _onset_row("oxidation", "C", 6.0), _onset_row("oxidation", "D", 6.0, "mixture"),
            _onset_row("oxidation", "D", 1.0)]
    assert RI.onset_repeatability(rows) == pytest.approx(0.9)
    assert RI.onset_repeatability([_onset_row("oxidation", "A", 6.1)]) is None


def test_only_separated_pairs_count_in_the_agreement():
    measured = np.array([5.0, 5.5, 7.0])
    computed = np.array([1.0, 2.0, 0.0])
    n, share = RI.onset_agreement(measured, computed, 0.9)
    # the pair of the first two is closer than the repeatability; the other two pairs disagree
    assert n == 2 and share == 0.0
    n, share = RI.onset_agreement(measured, np.array([1.0, 2.0, 3.0]), 0.9)
    assert n == 2 and share == 1.0


def _matched(n):
    return [{"species": f"s{i}", "measured": 5.0 + i, "computed": 1.0 * i, "mixture": []}
            for i in range(n)]


def test_the_check_is_not_decided_with_fewer_than_six_species():
    out = RI.onset_read(_matched(RI.ONSET_MIN_SPECIES - 1), 0.5)
    assert out["decided"] is False and out["holds"] is None


def test_the_check_holds_when_the_orders_agree_and_fails_when_they_do_not():
    good = RI.onset_read(_matched(RI.ONSET_MIN_SPECIES), 0.5)
    assert good["decided"] and good["holds"] is True
    bad_species = _matched(RI.ONSET_MIN_SPECIES)
    for m in bad_species:
        m["computed"] = -m["computed"]
    assert RI.onset_read(bad_species, 0.5)["holds"] is False


def test_the_values_in_the_data_folder_can_be_read():
    rows = RI.read_onsets()
    assert rows and all(r["low_V"] <= r["high_V"] for r in rows)
    assert all(r["smiles"] for r in rows)


def test_the_data_folder_names_a_source_for_every_value():
    import csv
    folder = os.path.dirname(RI.ONSETS_FILE)
    with open(os.path.join(folder, "sources.csv"), encoding="utf-8", newline="") as fh:
        sources = {r["source"] for r in csv.DictReader(fh)}
    rows = RI.read_onsets()
    assert {r["source"] for r in rows} <= sources
    assert all(r["type"] in ("primary", "secondary") for r in rows)
    assert all(r["kind"] in ("reduction", "oxidation") for r in rows)
    # a value from a mixture is marked at the start of the note, which is what the reading uses
    assert all(r["mixture"] for r in rows if r["source"] == "Delp2016")
    single = RI.onset_species(rows)
    assert single[("reduction", "DEC")]["measured"] == pytest.approx(1.32)
    assert single[("oxidation", "FEC")]["measured"] is None

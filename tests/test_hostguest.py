"""Tests of the host-guest tables of plan item SC4 and of the benchmark that reads them."""
import csv
import os
import sys

import numpy as np
import pytest
from rdkit import Chem

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "examples"))
sys.path.insert(0, os.path.join(ROOT, "benchmarks"))

import make_hostguest_examples as MK  # noqa: E402
import run_hostguest as RH  # noqa: E402

TABLES = os.path.join(ROOT, "examples", "hostguest")


def table(name):
    with open(os.path.join(TABLES, name), encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def test_salt_forms_become_cations():
    # a counter-ion bonded to the nitrogen, as the WP6 answer sheet writes it
    for given, want in [("Cl[NH3]C1CCCCCCCC1", "[NH3+]C1CCCCCCCC1"),
                        ("C[Si](C[NH3]Cl)(C)C", "C[Si](C[NH3+])(C)C"),
                        ("CC(C)(C[NH3]Cl)C", "CC(C)(C[NH3+])C")]:
        fixed, changed = MK.fix_smiles(given)
        assert changed and fixed == want
        assert Chem.MolFromSmiles(fixed) is not None


def test_trimethylammonium_has_four_bonds_wherever_it_stands():
    # at the start of the string the nitrogen is the first atom, so the chain is its fourth bond
    start, _ = MK.fix_smiles("[NMe3I]CC1=CC=C(C[NMe3I])C=C1")
    mol = Chem.MolFromSmiles(start)
    assert mol is not None
    ns = [a for a in mol.GetAtoms() if a.GetSymbol() == "N"]
    assert len(ns) == 2 and all(a.GetDegree() == 4 and a.GetFormalCharge() == 1 for a in ns)
    # as the end of a branch the three methyl groups are written out, the parent is the fourth
    branch, _ = MK.fix_smiles("C[C@@]3(N=Br(C)(C)C)CC3")
    nitrogen = [a for a in Chem.MolFromSmiles(branch).GetAtoms() if a.GetSymbol() == "N"][0]
    assert nitrogen.GetDegree() == 4 and nitrogen.GetFormalCharge() == 1


def test_the_mis_drawn_phenethyl_cation_is_a_quaternary_ammonium():
    fixed, changed = MK.fix_smiles("C[N](C)([CH2+])CCC1=CC=CC=C1")
    assert changed
    assert Chem.MolToSmiles(Chem.MolFromSmiles(fixed)) == \
        Chem.MolToSmiles(Chem.MolFromSmiles("C[N+](C)(C)CCc1ccccc1"))


def test_number_parser_reads_the_answer_sheet_format():
    assert MK.number("(5.29 ± 0.07)e4") == pytest.approx(5.29e4)
    assert MK.number("(4.59 ± 0.35)e7") == pytest.approx(4.59e7)


@pytest.mark.skipif(not os.path.exists(os.path.join(TABLES, "wp6.csv")),
                    reason="the tables of SC4 are not built")
class TestTables:
    FILES = [f for f, _ in RH.SETS]

    def test_every_table_parses_and_has_a_finite_activity(self):
        for f in self.FILES:
            rows = table(f)
            assert len(rows) >= 4, f
            for r in rows:
                assert Chem.MolFromSmiles(r["smiles"]) is not None, (f, r["name"])
                assert np.isfinite(float(r["activity"]))
                assert r["medium"] != "" or r["host"].startswith("the clip")

    def test_activity_is_log10_of_the_constant(self):
        for f in self.FILES:
            for r in table(f):
                assert float(r["logK"]) == float(r["activity"])

    def test_the_structures_are_in_the_charge_state_of_the_medium(self):
        # octa acids were measured at pH 11.7: every acid is an anion
        for r in table("octa_acid.csv"):
            mol = Chem.MolFromSmiles(r["smiles"])
            assert not mol.HasSubstructMatch(Chem.MolFromSmarts("C(=O)[OX2H1]")), r["name"]
        # cucurbituril guests at pH 7.4: no free primary or secondary aliphatic amine
        amine = Chem.MolFromSmarts("[NX3;H2,H1;!$(NC=O);!$(N-a)]")
        for f in ("cb8.csv", "wp6.csv"):
            for r in table(f):
                assert not Chem.MolFromSmiles(r["smiles"]).HasSubstructMatch(amine), (f, r["name"])

    def test_a_repaired_guest_keeps_the_original_text(self):
        wp6 = {r["name"]: r for r in table("wp6.csv")}
        assert wp6["G7"]["repaired"] == "yes"
        assert "Cl" in wp6["G7"]["smiles_given"] and "Cl" not in wp6["G7"]["smiles"]

    def test_non_binders_and_the_two_guest_hosts_are_left_out(self):
        names = {r["name"] for r in table("exo_octa_acid.csv")}
        assert "hexanoate" not in names                      # no constant was measured
        for f in self.FILES:
            assert all("rimantadine" not in r["name"].lower() for r in table(f))


def test_the_host_mean_prediction_removes_the_host_level():
    y = np.array([5.0, 6.0, 7.0, 1.0, 2.0, 3.0])
    host = np.array([0, 0, 0, 1, 1, 1])
    heavy = np.arange(6, dtype=float)
    p = RH.loo("mean", y, host, heavy, {}, 0.1, within=False)
    # held out: the mean of the other two guests of the same host
    assert p[0] == pytest.approx(6.5) and p[3] == pytest.approx(2.5)


def test_the_size_model_finds_a_line_inside_each_host():
    # log K rises by 0.5 per heavy atom in both hosts, with different levels
    heavy = np.array([5, 6, 7, 8, 5, 6, 7, 8], float)
    host = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y = 0.5 * heavy + np.where(host == 0, 1.0, 4.0)
    p = RH.loo("size", y, host, heavy, {}, 0.1, within=False)
    assert np.allclose(p, y, atol=1e-9)


def test_a_kernel_model_reproduces_a_target_that_is_in_the_kernel():
    rng = np.random.default_rng(0)
    host = np.repeat([0, 1, 2], 10)
    X = rng.normal(size=(30, 4))
    for h in range(3):                       # centred inside each host, as the targets are
        X[host == h] -= X[host == h].mean(axis=0)
    K = X @ X.T
    y = X @ np.array([1.0, -2.0, 0.5, 0.0]) + host * 3.0
    p = RH.loo("fields", y, host, np.zeros(30), {"fields": K}, 1e-8, within=False)
    q = RH.loo("mean", y, host, np.zeros(30), {}, 1e-8, within=False)
    assert np.mean((p - y) ** 2) < 0.2 * np.mean((q - y) ** 2)


def test_the_water_verdict_has_three_answers():
    base = 1.0
    assert RH.verdict_water({"mean": -0.3, "low": -0.5, "high": -0.1}, base) == "helps"
    assert RH.verdict_water({"mean": 0.0, "low": -0.05, "high": 0.06}, base) == "does not help"
    assert RH.verdict_water({"mean": -0.05, "low": -0.4, "high": 0.3}, base) == "not resolved"


def test_the_bootstrap_interval_contains_the_mean_and_shrinks_with_n():
    rng = np.random.default_rng(1)
    d = rng.normal(0.2, 1.0, 400)
    a = RH.bootstrap_mean(d)
    b = RH.bootstrap_mean(d[:40])
    assert a["low"] < a["mean"] < a["high"]
    assert (a["high"] - a["low"]) < (b["high"] - b["low"])

"""The field totals of benchmarks/run_cmc_totals.py (tutorial 33) and its stored table."""
import os
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Crippen

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "benchmarks"))
sys.path.insert(0, os.path.join(HERE, ".."))

import run_cmc_totals as T  # noqa: E402
from cmfqsar.fields import FieldSet, build_fields  # noqa: E402


def test_two_field_totals_are_the_charge_and_clogp():
    fs = FieldSet.create(physchem=list(T.FIELDS), alpha=1.0, charge_model="gasteiger",
                         param_scheme="rdkit")
    for smi in ("CCCCCCCCCCCCOS(=O)(=O)[O-]", "CCCCCCCCCCCC[N+](C)(C)C",
                "CCCCCCCCCCCCOCCOCCOCCOCCOCCOCCO"):
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        AllChem.EmbedMolecule(m, randomSeed=7)
        totals = build_fields(m, fs, smi).weights.sum(axis=0)
        heavy = Chem.RemoveHs(m)
        assert abs(totals[T.FIELDS.index("electrostatic")] - Chem.GetFormalCharge(heavy)) < 1e-9
        assert abs(totals[T.FIELDS.index("hydrophobic")] - Crippen.MolLogP(heavy)) < 1e-9


def test_the_stored_table_is_the_report_of_the_stored_results():
    path = os.path.join(T.RESULTS, "table.md")
    with open(path, encoding="utf-8") as fh:
        stored = fh.read().replace("\r\n", "\n")
    assert T.report() == stored
    for name in T.MODELS:
        assert name in stored
    assert np.isfinite([c["mean"] for c in __import__("json").load(
        open(os.path.join(T.RESULTS, "totals.json"), encoding="utf-8"))["comparisons"]]).all()

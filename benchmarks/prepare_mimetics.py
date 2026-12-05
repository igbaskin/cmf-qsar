#!/usr/bin/env python
"""
Peptide mimetics of the Smac peptide that binds XIAP: the data and the template for plan item MC10.

The Smac protein of the cell starts with the four residues Ala-Val-Pro-Ile (AVPI). They bind to a
groove of the BIR3 domain of the protein XIAP. Many groups have replaced the peptide backbone
with other scaffolds (mimetics) and measured how strongly the compounds bind. That makes this one
published peptide with many mimetics, as plan item MC10 asks for.

What this script writes into ``examples/xiap_mimetics``:

* ``template.pdb`` -- residues 1 to 4 of chain A of PDB entry 1G73 (Smac bound to XIAP BIR3,
  resolution 2.0 A): the bound conformation of AVPI, which is the template.
* ``records.csv`` -- one row per compound and assay of the ChEMBL web service, for assays that
  measure binding to the BIR3 domain of XIAP. Columns: molecule, assay, document, measurement
  type, SMILES, the value in nM, and whether the value is a limit ("greater than").

The selection rules are fixed here, before any score is computed:

1. Binding assays of the target XIAP (CHEMBL4198) with a measurement type Ki, Kd or IC50 in nM.
2. The assay description names BIR3 and does not name BIR2. Several documents have one description
   for the BIR2 and the BIR3 assays, and the two cannot be told apart, so those are left out.
3. Between 8 and 60 heavy atoms, so that dimers are left out.
4. Several records of one compound in one assay are combined by their geometric mean, if all are
   exact values. A compound with only "greater than" records keeps the smallest limit.
5. Assays with the same document and the same description are one assay.

ChEMBL data is licensed CC BY-SA 3.0. The compound, assay and document identifiers stay in every
row.

Usage
-----
    python benchmarks/prepare_mimetics.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
import time
import urllib.request
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

EXAMPLES = os.path.join(ROOT, "examples", "xiap_mimetics")
CACHE = os.path.join(HERE, "cache", "mc10")
CHEMBL = "https://www.ebi.ac.uk/chembl/api/data/"
TARGET = "CHEMBL4198"
FIELDS = ("molecule_chembl_id,canonical_smiles,assay_chembl_id,document_chembl_id,standard_type,"
          "standard_relation,standard_value,standard_units,pchembl_value,assay_description")
PDB_URL = "https://files.rcsb.org/download/1G73.pdb"

CELL_WORDS = re.compile(r"cell|PPC|viab|prolif|growth|caspase|MDA|cytotox", re.I)


def _get(url: str) -> dict:
    for _ in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:                       # noqa: BLE001 - retry the web service
            print("retry:", e, flush=True)
            time.sleep(5)
    raise SystemExit("the ChEMBL service did not answer")


def download_records() -> list:
    """All binding records of XIAP, cached. A page that lacks the assay is refused."""
    path = os.path.join(CACHE, "xiap.json")
    if os.path.exists(path):
        return json.load(open(path, encoding="utf-8"))
    os.makedirs(CACHE, exist_ok=True)
    url = (CHEMBL + f"activity.json?target_chembl_id={TARGET}&assay_type=B&standard_type__in="
           f"Ki,Kd,IC50,EC50&limit=1000&only={FIELDS}")
    rows = []
    while url:
        d = _get(url)
        rows += d["activities"]
        nxt = d["page_meta"]["next"]
        url = ("https://www.ebi.ac.uk" + nxt) if nxt else None
        print(len(rows), flush=True)
    if not all(r.get("assay_chembl_id") for r in rows):
        raise SystemExit("a download without assay identifiers is not kept")
    json.dump(rows, open(path, "w", encoding="utf-8"))
    return rows


def select(rows: list) -> list:
    """The rows of ``records.csv``, by the rules in the docstring."""
    from rdkit import Chem
    groups = defaultdict(lambda: defaultdict(list))
    first_assay = {}
    for r in rows:
        smi = r.get("canonical_smiles")
        d = r.get("assay_description") or ""
        if (not smi or r["standard_units"] != "nM" or r["standard_value"] in (None, "")
                or r["standard_type"] not in ("IC50", "Ki", "Kd")):
            continue
        if "BIR3" not in d.upper() or "BIR2" in d.upper() or "LINKER" in d.upper() or CELL_WORDS.search(d):
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None or not 8 <= m.GetNumHeavyAtoms() <= 60:
            continue
        key = (r["document_chembl_id"], r["standard_type"], d)
        first_assay.setdefault(key, r["assay_chembl_id"])
        groups[key][r["molecule_chembl_id"]].append((r["standard_relation"], float(r["standard_value"]), smi))
    out = []
    for key, mols in sorted(groups.items()):
        for mid, recs in sorted(mols.items()):
            exact = [v for rel, v, _ in recs if rel == "="]
            limit = [v for rel, v, _ in recs if rel in (">", ">=")]
            if exact:
                value, censored = float(np.exp(np.mean(np.log(exact)))), 0
            elif limit:
                value, censored = float(min(limit)), 1
            else:
                continue
            out.append({"molecule": mid, "assay": first_assay[key], "document": key[0],
                        "type": key[1], "smiles": recs[0][2], "value_nM": f"{value:.6g}",
                        "limit": censored})
    return out


def write_template() -> None:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "1G73.pdb")
    if not os.path.exists(path):
        with urllib.request.urlopen(PDB_URL, timeout=120) as r:
            open(path, "wb").write(r.read())
    lines = [l for l in open(path) if l.startswith("ATOM") and l[21] == "A" and int(l[22:26]) <= 4]
    os.makedirs(EXAMPLES, exist_ok=True)
    with open(os.path.join(EXAMPLES, "template.pdb"), "w", newline="\n") as fh:
        fh.write("REMARK  Residues 1 to 4 of chain A of PDB entry 1G73 (Smac bound to XIAP BIR3).\n")
        fh.writelines(lines)
        fh.write("END\n")


def main() -> int:
    rows = download_records()
    chosen = select(rows)
    os.makedirs(EXAMPLES, exist_ok=True)
    with open(os.path.join(EXAMPLES, "records.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(chosen[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(chosen)
    write_template()
    n_assay = len({r["assay"] for r in chosen})
    print(f"{len(chosen)} records, {len({r['molecule'] for r in chosen})} compounds, {n_assay} assays")
    return 0


if __name__ == "__main__":
    sys.exit(main())

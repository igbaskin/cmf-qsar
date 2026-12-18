#!/usr/bin/env python
"""
The Bath polymer infrared set (plan item SP1, half b): extraction and reader.

Source: Al, Jafari, Martinez-Hernandez, Leese and Castro-Dominguez, Zenodo record 16024594
(https://zenodo.org/records/16024594, CC BY 4.0).  The zip of 3.5 MB is downloaded by hand into
`benchmarks/cache/bath_polymer_ir/download/`; `python benchmarks/prepare_polymer_ir.py` takes
the data files (`data/*.csv`, `Polymer_Dataset.xlsx`, the README) out of it into
`benchmarks/cache/bath_polymer_ir/x/`.  The two scripts of the zip are not extracted or run.

`Polymer_Dataset.xlsx`: the sheet `metadata` has one row for every spectrum (its number N, the
CAS number, an identifier, the name, the method and the polymer label); the sheet `Sheet1` has
one row for every polymer (name, SMILES of the monomer, label, Tg in K and more).  The spectrum
N is in `data/N.csv` as two columns, the wavenumber (falling) and the intensity.
"""
from __future__ import annotations

import os
import sys
import zipfile
from typing import Dict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "bath_polymer_ir")
GRID = (650.0, 4000.0, 4.0)


def extract() -> str:
    """The data files of the zip, into a new folder; returns the folder of the data."""
    zips = [f for f in os.listdir(os.path.join(CACHE, "download")) if f.endswith(".zip")]
    if len(zips) != 1:
        raise FileNotFoundError("put the zip of Zenodo record 16024594 into "
                                + os.path.join(CACHE, "download"))
    dst = os.path.join(CACHE, "x")
    if not os.path.isdir(dst):
        os.makedirs(dst)
        with zipfile.ZipFile(os.path.join(CACHE, "download", zips[0])) as z:
            for name in z.namelist():
                if name.endswith((".csv", ".xlsx", ".md")):
                    z.extract(name, dst)
    return os.path.join(dst, os.listdir(dst)[0])


def _number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load() -> Dict[str, np.ndarray]:
    """The polymers that have a Tg, a monomer SMILES that RDKit reads and a spectrum."""
    import openpyxl
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    root = extract()
    wb = openpyxl.load_workbook(os.path.join(root, "Polymer_Dataset.xlsx"), read_only=True,
                                data_only=True)
    meta = [r for r in wb["metadata"].iter_rows(values_only=True)]
    table = {}
    for r in list(wb["Sheet1"].iter_rows(values_only=True))[1:]:
        label, smiles, tg = r[2], r[1], _number(r[3])
        if label is None or smiles in (None, "") or tg is None:
            continue
        if Chem.MolFromSmiles(str(smiles)) is None:
            continue
        table[str(label)] = (str(smiles), tg)
    x = np.arange(GRID[0], GRID[1] + 1e-9, GRID[2])
    by_label: Dict[str, list] = {}
    for r in meta:
        n, label = str(r[0]), str(r[5])
        path = os.path.join(root, "data", n + ".csv")
        if label not in table or not os.path.isfile(path):
            continue
        a = np.loadtxt(path, delimiter=",")
        v = np.interp(x, a[::-1, 0], a[::-1, 1])        # the file falls with the wavenumber
        top = float(np.max(np.abs(v)))
        if top <= 0:
            continue
        by_label.setdefault(label, []).append(v / top)
    labels = sorted(by_label, key=lambda s: (len(s), s))
    all_rows, owner = [], []
    for i, lab in enumerate(labels):
        for v in by_label[lab]:
            all_rows.append(v)
            owner.append(i)
    return {"labels": np.array(labels), "smiles": [table[l][0] for l in labels],
            "tg": np.array([table[l][1] for l in labels]),
            "mean_spectra": np.array([np.mean(by_label[l], axis=0) for l in labels]),
            "all_spectra": np.array(all_rows), "polymer_of_spectrum": np.array(owner),
            "spectra_per_polymer": np.array([len(by_label[l]) for l in labels]), "x": x}


PROPERTY_COLUMNS = {                       # sheet `Sheet1`: column number of every property
    "Tm": 6, "Td": 8, "tensile strength": 10, "Young's modulus": 12,
    "CO2 permeability": 16, "O2 permeability": 18}
UNCERTAINTY = {"Tm": 7, "Td": 9, "tensile strength": 11, "Young's modulus": 13}


def properties(labels) -> Dict[str, np.ndarray]:
    """The other properties of the polymers `labels` (NaN where the table has none), and for
    Tm the flag `Tm has an uncertainty`.  Several values of the table carry a stated uncertainty
    and some are negative (a tensile strength of -60 MPa), so they look like the output of a
    model and not like measurements; the flag lets a test keep apart the rows without one."""
    import openpyxl
    root = extract()
    wb = openpyxl.load_workbook(os.path.join(root, "Polymer_Dataset.xlsx"), read_only=True,
                                data_only=True)
    by = {str(r[2]): r for r in list(wb["Sheet1"].iter_rows(values_only=True))[1:]
          if r[2] is not None}
    out = {}
    for name, col in PROPERTY_COLUMNS.items():
        v = [_number(by[str(l)][col]) for l in labels]
        out[name] = np.array([np.nan if x is None else x for x in v])
    out["Tm has an uncertainty"] = np.array([_number(by[str(l)][7]) is not None for l in labels])
    return out


def main() -> int:
    d = load()
    print(len(d["labels"]), "polymers,", int(d["spectra_per_polymer"].sum()), "spectra,",
          "Tg", float(d["tg"].min()), "to", float(d["tg"].max()), "K")
    return 0


if __name__ == "__main__":
    sys.exit(main())

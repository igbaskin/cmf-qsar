"""
Guest sets for synthetic hosts with a closed cavity, from the SAMPL host-guest challenges.

Plan item SC4 asks for a second host family, prepared in the way of
``make_cyclodextrin_examples.py``, with the medium and the stoichiometry as columns.  The
cucurbit[n]urils and the SAMPL challenge hosts are that family.  This script builds one table per
host from the experimental answer sheets that the SAMPL organisers published::

    SAMPL6   Octa acid (OA), tetra-endo-methyl octa acid (TEMOA) and cucurbit[8]uril (CB8)
             (Gibb and Isaacs groups; 8, 8 and 15 guests)
    SAMPL7   OA, exo-OA, and the cucurbituril-like clip "TrimerTrip" (Gibb and Isaacs groups)
    SAMPL8   TEMOA, TEETOA (Gibb) and CB8 with drugs of abuse (Isaacs)
    SAMPL9   the water-soluble pillar[6]arene WP6 (Isaacs)

The repositories are https://github.com/samplchallenges/SAMPL6 to SAMPL9 (MIT licence).  The
script downloads four answer sheets (about 20 kB) from fixed commits and checks the SHA-256 of
every file.  Nothing else is fetched.

What is kept
------------
* One row per guest.  If a guest was measured in two sets at nearly the same medium (for example
  perillic acid with OA in SAMPL6 and SAMPL7), the activity is the **median** of the log10 of the
  association constants and the ``spread`` column gives the difference between the extremes.
* The activity is log10 of the association constant K in 1/M.  Nothing is rescaled.  The free
  energy of binding (kcal/mol) is kept beside it, with its stated error.
* Guests with no measured constant (a non-binder) are listed in the log and left out.
* The columns ``medium``, ``ph``, ``temperature_K``, ``n_fitted`` (the stoichiometry from the
  ITC fit, where the sheet gives one) and ``source`` carry the conditions of each row.  A value
  that the sheet does not state is left empty and is not guessed.

What is left out, and why
-------------------------
The SAMPL7 cyclodextrin derivatives are two guests (rimantadine and 4-methylcyclohexanol) on
nine hosts.  That is a host series with two guests, and a model of the guest has nothing to learn
from it.  They are listed in the log and not written.

Structures that were corrected
------------------------------
Two kinds of SMILES in the answer sheets do not describe the guest as a chemist would draw it.
Both are repaired by rule and the original is kept in the column ``smiles_given``.

* **Salts.**  The WP6 sheet writes the counter-ion bonded to the nitrogen: ``Cl[NH3]R``,
  ``N=Br(C)(C)C``, ``[NMe3I]``.  The counter-ion is removed and the nitrogen becomes the cation
  (``[NH3+]R``, ``[N+](C)(C)C``).
* **One mis-drawn cation.**  In the SAMPL7 sheet the phenethyltrimethylammonium cation of OA and
  exo-OA is written ``C[N](C)([CH2+])CCC1=CC=CC=C1``, a nitrogen with a carbocation on one of
  its four methyl-type arms.  It is written as ``C[N+](C)(C)CCC1=CC=CC=C1``.

The protonation state
---------------------
The octa acids were measured at pH 11.5 to 11.7, the cucurbiturils and WP6 at pH 7.4.  A
carboxylic acid is an anion in the first medium and an amine is a cation in the second, so the
structures are written in the state of the medium with Dimorphite-DL (the ``Protonator`` of
``scaffold_tree_export.py``, no cap on added protons) for every set that states a pH.  The clip
sheet states no pH and its guests are permanent or strongly basic cations, so they are kept as
given.  The structure before this step is in ``smiles_neutral``.

Usage
-----
    python examples/make_hostguest_examples.py --fetch      # download, check, build
    python examples/make_hostguest_examples.py              # build from the cached files

The files are written to ``examples/hostguest/``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import statistics
import sys
import urllib.request

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "benchmarks", "cache", "sc4")
OUT = os.path.join(HERE, "hostguest")

RAW = "https://raw.githubusercontent.com/samplchallenges/{repo}/{commit}/{path}"
#: (local name, repository, commit, path in the repository, SHA-256 of the file)
SOURCES = [
    ("SAMPL6_experimental_measurements.csv", "SAMPL6",
     "c661d3985af7fa0ba8c64a1774cfb2363cd31bda",
     "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv", ""),
    ("SAMPL7_experimental_measurements.csv", "SAMPL7",
     "56c855eb7b95c1aef968285c4f2e9fdc54352182",
     "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv", ""),
    ("SAMPL8_experimental_measurements.csv", "SAMPL8",
     "ae85dbd542fea45819112200b4247cddb2e1f331",
     "host_guest/Analysis/ExperimentalMeasurements/experimental_measurements.csv", ""),
    ("SAMPL9_SAMPL9_answersheet.csv", "SAMPL9",
     "22aa2df3a086f5f0ca49dab8f8d75e5e0305445b",
     "experimental_data/WP6/SAMPL9_answersheet.csv", ""),
    ("SAMPL9_host_and_guest_smiles.csv", "SAMPL9",
     "22aa2df3a086f5f0ca49dab8f8d75e5e0305445b",
     "experimental_data/WP6/host_and_guest_smiles.csv", ""),
]
#: filled in by ``checksums.txt`` after the first fetch, so that a later fetch is checked
CHECKSUMS = os.path.join(HERE, "hostguest", "checksums.txt")

#: host key -> (file name, host name, medium, pH, temperature in K or None, note)
HOSTS = {
    "OA": ("octa_acid.csv", "octa acid (OA)",
           "10 mM sodium phosphate", 11.7, 298.0, ""),
    "TEMOA": ("temoa.csv", "tetra-endo-methyl octa acid (TEMOA)",
              "10 mM sodium phosphate", 11.7, 298.0, ""),
    "exoOA": ("exo_octa_acid.csv", "exo-octa acid (exo-OA)",
              "10 mM sodium phosphate", 11.7, 298.0, ""),
    "TEETOA": ("teetoa.csv", "tetra-endo-ethyl octa acid (TEETOA)",
               "10 mM sodium phosphate", 11.5, 298.0, ""),
    "CB8": ("cb8.csv", "cucurbit[8]uril (CB8), SAMPL6",
            "25 mM sodium phosphate", 7.4, 298.0, ""),
    "CB8D": ("cb8_drugs.csv", "cucurbit[8]uril (CB8), SAMPL8 drugs of abuse",
             "20 mM sodium phosphate", 7.4, None, ""),
    "clip": ("trimertrip.csv", "the clip TrimerTrip (cucurbituril-like)",
             "", None, None, "the sheet states no medium"),
    "WP6": ("wp6.csv", "water-soluble pillar[6]arene (WP6)",
            "1x PBS (137 mM NaCl, 2.7 mM KCl, 10 mM phosphate)", 7.4, 298.15, ""),
}

#: rewrites of the SMILES of the answer sheets; see "Structures that were corrected"
TEXT_FIXES = [
    ("N=Br(C)(C)C", "[N+](C)(C)C"),
    ("N=I(C)(C)C", "[N+](C)(C)C"),
    ("[NMe3Br]", "[N+](C)(C)C"),
    ("[NMe3I]", "[N+](C)(C)C"),
    ("Cl[NH3]", "[NH3+]"),
    ("[NH3]Cl", "[NH3+]"),
    ("C[N](C)([CH2+])CCC1=CC=CC=C1", "C[N+](C)(C)CCC1=CC=CC=C1"),
]


#: names of the sheets that are a computer-generated fragment of a name
NAME_FIXES = {"2-[dimethyl(methyl)-$l^{4}-azanyl]ethylbenzene": "trimethyl(2-phenylethyl)ammonium"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


def fetch(cache):
    """Download the answer sheets from fixed commits and write or check their checksums."""
    os.makedirs(cache, exist_ok=True)
    known = {}
    if os.path.exists(CHECKSUMS):
        with open(CHECKSUMS, encoding="utf-8") as fh:
            known = {l.split()[1]: l.split()[0] for l in fh if l.strip()}
    for local, repo, commit, path, _ in SOURCES:
        url = RAW.format(repo=repo, commit=commit, path=path)
        print("downloading " + url)
        with urllib.request.urlopen(url, timeout=60) as fh:
            blob = fh.read()
        dest = os.path.join(cache, local)
        with open(dest, "wb") as fh:
            fh.write(blob)
        got = sha256(dest)
        if local in known and known[local] != got:
            raise SystemExit("SHA-256 mismatch for %s: expected %s, got %s"
                             % (local, known[local], got))
        print("  %d bytes, SHA-256 %s" % (len(blob), got))


def write_checksums(cache):
    os.makedirs(OUT, exist_ok=True)
    with open(CHECKSUMS, "w", encoding="utf-8", newline="\n") as fh:
        for local, *_ in SOURCES:
            fh.write("%s  %s\n" % (sha256(os.path.join(cache, local)), local))


def fix_smiles(smi):
    """Apply the text repairs, return (smiles, changed).

    ``[NMe3I]`` at the start of the string is the first atom of the chain, so its fourth bond is
    the chain; elsewhere the nitrogen already has a bond to the atom before it.
    """
    new = smi
    for tag in ("[NMe3Br]", "[NMe3I]"):
        if new.startswith(tag):
            new = "[N+](C)(C)(C)" + new[len(tag):]
    for old, rep in TEXT_FIXES:
        new = new.replace(old, rep)
    return new, new != smi


def number(text):
    """First float of a text such as ``(5.29 +- 0.07)e4``; the value is mantissa times 10^exp."""
    m = re.search(r"\(?\s*([0-9.]+)\s*[^0-9e().]*\s*[0-9.]*\)?\s*[eE]?([+-]?[0-9]+)?", text)
    if not m:
        raise ValueError(text)
    mant = float(m.group(1))
    exp = int(m.group(2)) if m.group(2) is not None and "e" in text.lower() else 0
    return mant * 10.0 ** exp


def read_semicolon(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def sample_rows(cache):
    """Every measurement as a dict: host, id, name, smiles, ka, dg, d_dg, n, source."""
    rows = []
    for tag, local in (("SAMPL6", "SAMPL6_experimental_measurements.csv"),
                       ("SAMPL7", "SAMPL7_experimental_measurements.csv"),
                       ("SAMPL8", "SAMPL8_experimental_measurements.csv")):
        for r in read_semicolon(os.path.join(cache, local)):
            host = r["ID"].split("-")[0]
            if tag == "SAMPL8" and host == "CB8":
                host = "CB8D"
            rows.append({"host": host, "id": r["ID"], "name": r["name"].strip(),
                         "smiles": r["SMILES"].strip(), "ka": r["Ka"], "dg": r["DG"],
                         "d_dg": r["dDG"], "n": r.get("n", ""), "source": tag})
    # WP6: the answer sheet is a table in a Latin-1 file; the guest structures are in another
    smiles = {}
    with open(os.path.join(cache, "SAMPL9_host_and_guest_smiles.csv"), encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            smiles[r["ID"]] = r["SMILES"]
    with open(os.path.join(cache, "SAMPL9_SAMPL9_answersheet.csv"), encoding="latin-1") as fh:
        for r in csv.reader(fh):
            if not r or not r[0].startswith("G") or r[0] not in smiles:
                continue
            kas = [number(r[1])] + ([number(r[4])] if len(r) > 4 and r[4].strip() else [])
            ka = statistics.mean(kas)
            rows.append({"host": "WP6", "id": r[0], "name": r[0], "smiles": smiles[r[0]],
                         "ka": repr(ka), "dg": repr(-0.0019872 * 298.15 * math.log(ka)),
                         "d_dg": "", "n": "", "source": "SAMPL9"})
    return rows


def main():
    ap = argparse.ArgumentParser(description="Build the SAMPL host-guest guest tables.")
    ap.add_argument("--fetch", action="store_true",
                    help="download the answer sheets from GitHub first")
    ap.add_argument("--cache", default=CACHE, help="folder of the downloaded answer sheets")
    ap.add_argument("--out-dir", default=OUT)
    args = ap.parse_args()

    if args.fetch:
        fetch(args.cache)
        if not os.path.exists(CHECKSUMS):
            write_checksums(args.cache)
    for local, *_ in SOURCES:
        if not os.path.exists(os.path.join(args.cache, local)):
            raise SystemExit("%s not found in %s; run with --fetch" % (local, args.cache))
    if os.path.exists(CHECKSUMS):
        with open(CHECKSUMS, encoding="utf-8") as fh:
            want = {l.split()[1]: l.split()[0] for l in fh if l.strip()}
        for local, *_ in SOURCES:
            if sha256(os.path.join(args.cache, local)) != want.get(local):
                raise SystemExit("SHA-256 of %s differs from checksums.txt" % local)

    sys.path.insert(0, HERE)
    from scaffold_tree_export import Protonator

    os.makedirs(args.out_dir, exist_ok=True)
    allrows = sample_rows(args.cache)
    print("%d measurements read" % len(allrows))
    left_out = [r for r in allrows if r["host"].startswith("MGLab") or r["host"] == "bCD"]
    print("left out: %d rows of the SAMPL7 cyclodextrin derivatives (two guests, nine hosts)"
          % len(left_out))

    total = 0
    for key, (fname, hname, medium, ph, temp, note) in HOSTS.items():
        rows = [r for r in allrows if r["host"] == key]
        proto = Protonator(ph=ph, max_protons=None) if ph is not None else None
        by_guest = {}
        for r in rows:
            try:
                ka = float(r["ka"])
            except ValueError:
                ka = float("nan")
            if not (ka > 0):
                print("  %-7s %-10s %s: no constant measured, left out" % (key, r["id"], r["name"]))
                continue
            smi_fixed, changed = fix_smiles(r["smiles"])
            mol = Chem.MolFromSmiles(smi_fixed)
            if mol is None:
                print("  %-7s %-10s SMILES refused by RDKit: %s" % (key, r["id"], r["smiles"]))
                continue
            neutral = Chem.MolToSmiles(mol)
            if proto is not None:
                try:
                    state = proto(neutral)
                except ValueError:
                    state = neutral
                mol_s = Chem.MolFromSmiles(state)
                state = Chem.MolToSmiles(mol_s) if mol_s is not None else neutral
            else:
                state = neutral
            by_guest.setdefault(state, []).append((math.log10(ka), r, neutral, changed))
        out = []
        for state, vals in by_guest.items():
            logks = [v[0] for v in vals]
            ref = vals[0][1]
            dgs = [float(v[1]["dg"]) for v in vals if v[1]["dg"] not in ("", "nan", "NaN")]
            mol = Chem.MolFromSmiles(state)
            out.append({
                "smiles": state,
                "name": NAME_FIXES.get(ref["name"], ref["name"]),
                "activity": "%.4f" % statistics.median(logks),
                "logK": "%.4f" % statistics.median(logks),
                "dG_kcal_mol": "%.2f" % statistics.median(dgs) if dgs else "",
                "dG_error": ref["d_dg"],
                "n_values": len(vals),
                "spread": "%.4f" % (max(logks) - min(logks)),
                "host": hname,
                "medium": medium,
                "pH": "" if ph is None else "%g" % ph,
                "T_K": "" if temp is None else "%g" % temp,
                "n_fitted": ref["n"],
                "charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
                "smiles_neutral": vals[0][2],
                "smiles_given": ref["smiles"],
                "repaired": "yes" if any(v[3] for v in vals) else "",
                "source": "+".join(sorted({v[1]["source"] for v in vals})),
                "id": "+".join(v[1]["id"] for v in vals),
            })
        out.sort(key=lambda d: float(d["activity"]))
        path = os.path.join(args.out_dir, fname)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(out[0].keys()), lineterminator="\n")
            w.writeheader()
            w.writerows(out)
        ks = [float(d["logK"]) for d in out]
        charges = sorted({d["charge"] for d in out})
        total += len(out)
        print("%-20s %3d guests  log K %.2f to %.2f  charges %s%s"
              % (fname, len(out), min(ks), max(ks), charges,
                 "  (" + note + ")" if note else ""))
    print("%d guests in %d tables" % (total, len(HOSTS)))


if __name__ == "__main__":
    main()

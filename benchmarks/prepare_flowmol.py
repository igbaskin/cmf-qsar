#!/usr/bin/env python
"""
Fetch the code and the weights of the generator that plan item ND13 steers.

The model is FlowMol3, "Mixed continuous and categorical flow matching for 3D de novo molecule
generation", of Dunn and Koes (MIT licence).  The repository is https://github.com/Dunni3/FlowMol
and the weights of the model trained on GEOM-Drugs are at
https://bits.csb.pitt.edu/files/FlowMol/trained_models_v3.1/flowmol3/ (68 MB).

This script clones the tag v3.1.0 (commit 40b42309da72) into ``benchmarks/cache/flowmol/upstream``
and downloads the weights into ``flowmol/trained_models/flowmol3`` of that folder.  Neither is
under version control.  It checks the size and the SHA-256 sum of the weights file.  The libraries
the code needs are in the WSL environment of ``benchmarks/flowmol_env.sh``.

Usage
-----
    python benchmarks/prepare_flowmol.py
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, "benchmarks", "cache", "flowmol", "upstream")
URL = "https://github.com/Dunni3/FlowMol.git"
TAG = "v3.1.0"
COMMIT = "40b42309da7247013a6254bbf567f3a8ef8d97c7"
WEIGHTS_URL = "https://bits.csb.pitt.edu/files/FlowMol/trained_models_v3.1/flowmol3/"
MODEL_DIR = os.path.join(TARGET, "flowmol", "trained_models", "flowmol3")
FILES = {"config.yaml": None,
         "checkpoints/last.ckpt": (68024443,
                                   "0e949b56b54c1d2fcbded4f0c9857bfd33dbde86bcc9db2f82572628f7f9f5b5")}


def checked(path: str, expected) -> bool:
    if not os.path.exists(path):
        return False
    if expected is None:
        return True
    size, digest = expected
    if os.path.getsize(path) != size:
        return False
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest() == digest


def main() -> int:
    if not os.path.isdir(os.path.join(TARGET, ".git")):
        os.makedirs(os.path.dirname(TARGET), exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--branch", TAG, URL, TARGET], check=True)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=TARGET, capture_output=True, text=True,
                          check=True).stdout.strip()
    if head != COMMIT:
        print(f"the code is at {head}, not at {COMMIT}", file=sys.stderr)
        return 1
    for name, expected in FILES.items():
        path = os.path.join(MODEL_DIR, *name.split("/"))
        if checked(path, expected):
            continue
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"downloading {name}")
        urllib.request.urlretrieve(WEIGHTS_URL + name, path)
        if not checked(path, expected):
            print(f"{name} has the wrong size or SHA-256 sum", file=sys.stderr)
            return 1
    print(f"the code and weights of FlowMol3 are in {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

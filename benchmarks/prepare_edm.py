#!/usr/bin/env python
"""
Fetch the code and the weights of the pretrained diffusion model that plan item ND9 steers.

The model is EDM, "Equivariant Diffusion for Molecule Generation in 3D", of Hoogeboom, Satorras,
Vignac and Welling (ICML 2022).  The repository is
https://github.com/ehoogeboom/e3_diffusion_for_molecules (MIT licence).  It holds the code and,
in ``outputs/edm_geom_drugs``, the weights of the model trained on GEOM-Drugs: a file of
arguments (``args.pickle``) and the weights of the exponential moving average
(``generative_model_ema.npy``, a PyTorch file despite its name).

The files are not part of this repository.  This script clones the repository without file
contents, then checks out only the folders the generator needs, at one fixed commit, into
``benchmarks/cache/edm/upstream``, which is not under version control.  About 19 MB are
downloaded.  ``cmfqsar.fielddiffusion`` reads the arguments with a restricted reader (only
``argparse.Namespace`` is allowed) and the weights with ``torch.load(weights_only=True)``, so
neither file can run code when it is read.

Usage
-----
    python benchmarks/prepare_edm.py            # fetch, or check that the files are there
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = os.path.join(ROOT, "benchmarks", "cache", "edm", "upstream")
URL = "https://github.com/ehoogeboom/e3_diffusion_for_molecules.git"
COMMIT = "fce07d701a2d2340f3522df588832c2c0f7e044a"
FOLDERS = ["configs", "egnn", "equivariant_diffusion", "outputs/edm_geom_drugs", "qm9"]
NEEDED = ["outputs/edm_geom_drugs/args.pickle", "outputs/edm_geom_drugs/generative_model_ema.npy",
          "egnn/models.py", "equivariant_diffusion/en_diffusion.py"]


def present() -> bool:
    return all(os.path.exists(os.path.join(TARGET, *p.split("/"))) for p in NEEDED)


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main() -> int:
    if present():
        print(f"the code and weights of EDM are in {TARGET}")
        return 0
    if not os.path.isdir(os.path.join(TARGET, ".git")):
        os.makedirs(os.path.dirname(TARGET), exist_ok=True)
        git("clone", "--filter=blob:none", "--no-checkout", URL, TARGET)
    git("sparse-checkout", "init", "--cone", cwd=TARGET)
    git("sparse-checkout", "set", *FOLDERS, cwd=TARGET)
    git("checkout", COMMIT, cwd=TARGET)
    if not present():
        print("the files are not complete after the checkout", file=sys.stderr)
        return 1
    print(f"the code and weights of EDM are in {TARGET}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

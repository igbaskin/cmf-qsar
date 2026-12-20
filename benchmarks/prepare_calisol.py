#!/usr/bin/env python
"""
Fetch CALiSol-23, the measured conductivities of lithium electrolytes (for run_measured_route.py).

The set is one CSV file of 2.9 MB at the data repository of the Technical University of Denmark
(DOI 10.11583/DTU.24559960.v1, licence CC BY 4.0; de Blasio and others, Scientific Data 11, 750,
2024).  It is not in this repository.  The file goes to benchmarks/cache/calisol23/download/, and
its MD5 digest is compared with the one that the data repository gives.

    python benchmarks/prepare_calisol.py --fetch
    python benchmarks/prepare_calisol.py            # says whether the file is there and intact
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, "cache", "calisol23", "download")
PATH = os.path.join(FOLDER, "calisol23.csv")
URL = "https://ndownloader.figshare.com/files/43151344"
MD5 = "70d29b362b9728fbc010ef5320d65f9d"
SIZE = 2868746


def digest(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--fetch", action="store_true", help="download the file if it is not there")
    a = ap.parse_args(argv)
    if not os.path.exists(PATH):
        if not a.fetch:
            print(f"the file is not there: {PATH}\nrun again with --fetch ({SIZE} bytes)")
            return 1
        os.makedirs(FOLDER, exist_ok=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=120) as r, open(PATH, "wb") as fh:
            fh.write(r.read())
    ok = digest(PATH) == MD5
    print(f"{PATH}: {os.path.getsize(PATH)} bytes, digest {'matches' if ok else 'DOES NOT MATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

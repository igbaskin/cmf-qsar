#!/usr/bin/env python
"""
The tomato 2D NMR sets MTBLS131 and MTBLS132 (plan item SP4): reader for the processed spectra.

Both studies hold the same 36 extracts of tomato pericarp (4 development stages x 3 trusses x
3 replicates) as 2D proton-proton correlation spectra from ultrafast COSY: MTBLS131 at 500 MHz
and MTBLS132 at 700 MHz.  They are public at MetaboLights (EMBL-EBI Terms of Use) and are not
part of the repository.

Layout of the cache (all under `benchmarks/cache/`, git-ignored)::

    MTBLS131/download/*.zip      the 36 archives, one Bruker experiment folder each
    MTBLS131/x/<sample>/         the files this reader needs, one folder for each archive:
                                 `1_2rr`, `1_procs`, `1_proc2s`
    MTBLS132/...                 the same

`python benchmarks/prepare_tomato.py` extracts the three small files of every archive into `x/`
(the archives stay as downloaded).  A sample name is ``P<days>.<truss>.<replicate>_<MHz>_<n>``.
"""
from __future__ import annotations

import os
import re
import sys
import zipfile
from typing import Dict, List, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
STUDIES = {"MTBLS131": 500, "MTBLS132": 700}
KEEP = ("/pdata/1/2rr", "/pdata/1/procs", "/pdata/1/proc2s")


def extract(study: str) -> int:
    """Take the processed spectrum and its two parameter files out of every archive."""
    src, dst = os.path.join(CACHE, study, "download"), os.path.join(CACHE, study, "x")
    os.makedirs(dst, exist_ok=True)
    n = 0
    for f in sorted(os.listdir(src)):
        if not f.endswith(".zip"):
            continue
        d = os.path.join(dst, f[:-4])
        if os.path.isdir(d) and all(os.path.isfile(os.path.join(d, "1_" + k))
                                    for k in ("2rr", "procs", "proc2s")):
            n += 1
            continue
        os.makedirs(d, exist_ok=True)
        with zipfile.ZipFile(os.path.join(src, f)) as z:
            for name in z.namelist():
                b = name.replace("\\", "/")
                if b.endswith(KEEP):
                    target = os.path.join(d, "1_" + os.path.basename(b))
                    with z.open(name) as i, open(target, "wb") as o:
                        o.write(i.read())
        n += 1
    return n


def _parameters(path: str) -> Dict[str, float]:
    out = {}
    with open(path, "rb") as fh:
        for line in fh.read().decode("latin-1").splitlines():
            m = re.match(r"##\$(\w+)=\s*(-?[0-9.eE+-]+)\s*$", line)
            if m:
                out[m.group(1)] = float(m.group(2))
    return out


def read_spectrum(folder: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One processed 2D spectrum: the values (rows = the indirect axis F1, columns = the direct
    axis F2) and the two axes in ppm, each from the largest value to the smallest.

    Bruker stores the matrix in blocks of ``XDIM`` points: a block is ``proc2s XDIM`` rows by
    ``procs XDIM`` columns, and the blocks follow in row order.
    """
    p2 = _parameters(os.path.join(folder, "1_procs"))
    p1 = _parameters(os.path.join(folder, "1_proc2s"))
    n2, n1 = int(p2["SI"]), int(p1["SI"])
    b2, b1 = int(p2["XDIM"]), int(p1["XDIM"])
    dtype = "<i4" if int(p2.get("BYTORDP", 0)) == 0 else ">i4"
    raw = np.fromfile(os.path.join(folder, "1_2rr"), dtype=dtype).astype(float)
    if raw.size != n1 * n2:
        raise ValueError(f"{folder}: {raw.size} values, expected {n1} x {n2}")
    blocks = raw.reshape(n1 // b1, n2 // b2, b1, b2)
    M = blocks.transpose(0, 2, 1, 3).reshape(n1, n2)
    scale = 2.0 ** float(p2.get("NC_proc", 0))
    ax2 = p2["OFFSET"] - np.arange(n2) * (p2["SW_p"] / p2["SF"]) / n2
    ax1 = p1["OFFSET"] - np.arange(n1) * (p1["SW_p"] / p1["SF"]) / n1
    return M * scale, ax1, ax2


def sample_table(study: str) -> List[dict]:
    """One record for every sample: its folder, the days, the truss and the replicate."""
    root = os.path.join(CACHE, study, "x")
    rows = []
    for name in sorted(os.listdir(root)):
        m = re.match(r"P(\d+)\.(\d+)\.(\d+)_(\d+)_(\d+)$", name)
        if not m:
            continue
        rows.append({"folder": os.path.join(root, name), "name": name, "days": int(m.group(1)),
                     "truss": int(m.group(2)), "replicate": int(m.group(3)),
                     "mhz": int(m.group(4))})
    return rows


def main() -> int:
    for study in STUDIES:
        if not os.path.isdir(os.path.join(CACHE, study, "download")):
            print(study, "no archives: download them from MetaboLights into",
                  os.path.join(CACHE, study, "download"))
            continue
        print(study, extract(study), "archives ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())

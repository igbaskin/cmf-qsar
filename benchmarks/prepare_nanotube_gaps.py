#!/usr/bin/env python
"""
Prepare the measured optical transitions of carbon nanotubes for plan item NT12.

The set
-------
"An atlas of carbon nanotube optical transitions" (Liu, Deslippe, Xiao, Capaz, Hong, Aloni,
Zettl, Wang, Bai, Louie, Wang and Wang; Nature Nanotechnology 7, 325-329, 2012,
doi:10.1038/nnano.2012.52) measured the optical transitions of individual suspended nanotubes by
Rayleigh scattering spectroscopy. The paper is not open, but its two supplementary files are
served without a sign-in and the article is distributed with its own licence terms; the two
files are kept in ``benchmarks/cache/nanotube_gaps`` and are not copied into the repository.

The second supplementary file is one large page: a table of every nanotube species (n, m) with
n from 5 to 35. The row of the table is n and the column is n - m, which fixes (n, m). A cell
holds one line per optical transition: the integer transition index p and the transition energy
in eV. The colour of the index says whether the tube is metallic (green) or semiconducting
(blue); the colour of the energy says where it comes from (red: measured in that work; orange:
measured by fluorescence excitation spectroscopy; black: interpolated by the authors between
their measured values).

This script reads that page and writes the measured and the interpolated energies into
``examples/nanotube_gaps/transitions.csv``. The structures are not downloaded: a nanotube is
built from (n, m) by :func:`ase.build.nanotube`.

Reading the page
----------------
The page is a PDF with no table structure, so the text is read with its position and colour from
the content stream, and the cells are found from the printed grid:

* the row labels are the integers in the left column, n = 5 to 35, one every 47.5 points;
* the column boundaries are the printed vertical rules, found as the x positions where many
  small filled squares (the dots the rules are drawn with) stand above each other;
* inside a cell, the lines of one transition are the items with the same y;
* every string is printed twice, and the two copies are split into runs in different places, so
  the index is reduced to one copy and the energy is read as the first group of the form d.dd.

Three checks say that the reading is right, and all three must pass before the table is written:

* the colour of the index agrees with the rule that a tube is metallic when n - m is a multiple
  of three, for every transition;
* the index p agrees with the same rule (p is 3, 6 or 9 for a metallic tube and 1, 2, 4, 5, 7, 8
  or 10 for a semiconducting one), for every transition;
* the energy rises with p divided by the diameter, which is the known behaviour: the correlation
  is above 0.9 and no energy lies outside 0.5 to 3.5 eV.

Stages
------
    python benchmarks/prepare_nanotube_gaps.py --fetch   # download the two supplementary files
    python benchmarks/prepare_nanotube_gaps.py --table   # write examples/nanotube_gaps
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import zlib
from math import gcd
from typing import Dict, List, Optional, Sequence, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CACHE = os.path.join(ROOT, "benchmarks", "cache", "nanotube_gaps")
OUT = os.path.join(ROOT, "examples", "nanotube_gaps")

BASE = ("https://static-content.springer.com/esm/art%3A10.1038%2Fnnano.2012.52/MediaObjects/"
        "41565_2012_BFnnano201252_MOESM{}_ESM.pdf")
FILES = {
    "atlas_notes.pdf": (593, "148a8e6ae2d0b431e2b0423ce6ca7700"),
    "atlas_table.pdf": (594, "9f748d1a3d778578f787f631e2270eae"),
}

BOND = 1.42            # A, the carbon-carbon bond of the tube
ROW_PITCH = 47.5       # points between two rows of the table
HALF_ROW = 23.7        # how far from its row label a line of a cell may stand
LINE_GAP = 6.0         # two items of one line differ by less than this in y
RIGHT_EDGE = 2166.7    # the right boundary of the last column, which has too few dots to find

SOURCE = {
    (0.0, 0.0, 0.0): "interpolated",
    (1.0, 0.0, 0.0): "rayleigh",
    (0.895, 0.426, 0.039): "fluorescence",
}
CHARACTER = {(0.0, 0.398, 1.0): "semiconducting", (0.0, 1.0, 0.0): "metallic"}
METALLIC_P = {3, 6, 9}
TRANSITION = {1: "S11", 2: "S22", 3: "M11", 4: "S33", 5: "S44",
              6: "M22", 7: "S55", 8: "S66", 9: "M33", 10: "S77"}


# ----------------------------------------------------------------------------- the PDF reader

NUM = rb"[-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?"
TOKEN = re.compile(
    rb"(?P<arr>\[(?:\((?:\\.|[^\\()])*\)|[^\[\]])*\])\s*TJ"
    rb"|(?P<str>\((?:\\.|[^\\()])*\))\s*(?P<sop>Tj|'|\")"
    rb"|(?P<mat>(?:" + NUM + rb"\s+){6})(?P<mop>Tm|cm)"
    rb"|(?P<td>(?:" + NUM + rb"\s+){2})(?P<dop>Td|TD)"
    rb"|(?P<tl>" + NUM + rb")\s+TL"
    rb"|(?P<rg>(?:" + NUM + rb"\s+){3})rg"
    rb"|(?P<k>(?:" + NUM + rb"\s+){4})k(?![a-zA-Z])"
    rb"|(?P<g>" + NUM + rb")\s+g(?![a-zA-Z])"
    rb"|(?P<star>T\*)|(?P<bt>BT)|(?P<q>q)(?![a-zA-Z])|(?P<Q>Q)(?![a-zA-Z])"
)
RECT = re.compile(NUM + rb"\s+" + NUM + rb"\s+" + NUM + rb"\s+" + NUM + rb"\s+re")
IDENT = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mul(m: Sequence[float], n: Sequence[float]) -> Tuple[float, ...]:
    a, b, c, d, e, f = m
    a2, b2, c2, d2, e2, f2 = n
    return (a * a2 + b * c2, a * b2 + b * d2,
            c * a2 + d * c2, c * b2 + d * d2,
            e * a2 + f * c2 + e2, e * b2 + f * d2 + f2)


def _unescape(raw: bytes) -> str:
    out = bytearray()
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == 0x5C and i + 1 < len(raw):
            nxt = raw[i + 1]
            simple = {0x6E: 10, 0x72: 13, 0x74: 9, 0x62: 8, 0x66: 12}
            if nxt in simple:
                out.append(simple[nxt])
                i += 2
                continue
            if 0x30 <= nxt <= 0x37:
                j = i + 1
                digits = b""
                while j < len(raw) and 0x30 <= raw[j] <= 0x37 and len(digits) < 3:
                    digits += raw[j:j + 1]
                    j += 1
                out.append(int(digits, 8) & 0xFF)
                i = j
                continue
            out.append(nxt)
            i += 2
            continue
        out.append(c)
        i += 1
    return bytes(out).decode("latin-1")


def page_stream(data: bytes) -> bytes:
    """The content stream of the page that holds the table (the largest one with text)."""
    best = b""
    for m in re.finditer(rb"stream\r?\n", data):
        start = m.end()
        end = data.find(b"endstream", start)
        if end < 0:
            continue
        try:
            st = zlib.decompress(data[start:end])
        except Exception:
            continue
        if (b"Tj" in st or b"TJ" in st) and len(st) > len(best):
            best = st
    return best


def read_items(stream: bytes) -> List[Dict]:
    """Every string shown in the stream, with its position on the page and its fill colour."""
    items: List[Dict] = []
    ctm = IDENT
    stack: List[Tuple[float, ...]] = []
    colour = (0.0, 0.0, 0.0)
    colours: List[Tuple[float, float, float]] = []
    tm = tlm = IDENT
    leading = 0.0
    for m in TOKEN.finditer(stream):
        if m.group("q"):
            stack.append(ctm)
            colours.append(colour)
        elif m.group("Q"):
            if stack:
                ctm = stack.pop()
            if colours:
                colour = colours.pop()
        elif m.group("mat"):
            v = tuple(float(t) for t in m.group("mat").split())
            if m.group("mop") == b"cm":
                ctm = _mul(v, ctm)
            else:
                tm = tlm = v
        elif m.group("td"):
            dx, dy = (float(t) for t in m.group("td").split())
            tlm = _mul((1, 0, 0, 1, dx, dy), tlm)
            tm = tlm
            if m.group("dop") == b"TD":
                leading = -dy
        elif m.group("tl"):
            leading = float(m.group("tl"))
        elif m.group("star"):
            tlm = _mul((1, 0, 0, 1, 0, -leading), tlm)
            tm = tlm
        elif m.group("bt"):
            tm = tlm = IDENT
        elif m.group("rg"):
            colour = tuple(round(float(t), 3) for t in m.group("rg").split())
        elif m.group("g"):
            v = round(float(m.group("g")), 3)
            colour = (v, v, v)
        elif m.group("k"):
            c, mg, y, kk = (float(t) for t in m.group("k").split())
            colour = (round((1 - c) * (1 - kk), 3), round((1 - mg) * (1 - kk), 3),
                      round((1 - y) * (1 - kk), 3))
        elif m.group("str") or m.group("arr"):
            if m.group("str"):
                text = _unescape(m.group("str")[1:-1])
            else:
                text = "".join(_unescape(s.group(0)[1:-1]) for s in
                               re.finditer(rb"\((?:\\.|[^\\()])*\)", m.group("arr")))
            if text.strip():
                dev = _mul(tm, ctm)
                items.append({"x": round(dev[4], 1), "y": round(dev[5], 1),
                              "c": colour, "t": text.strip()})
    seen = set()
    out = []
    for i in items:
        key = (i["x"], i["y"], i["t"])
        if key in seen:
            continue
        seen.add(key)
        out.append(i)
    return out


def column_bounds(stream: bytes) -> List[float]:
    """The printed vertical rules: the boundaries of the columns of the table."""
    byx: Dict[float, set] = {}
    for m in RECT.finditer(stream):
        x, y, w, h = (float(t) for t in m.group(0)[:-2].split())
        byx.setdefault(round(x + w / 2, 1), set()).add(round(y, 0))
    tall = sorted(k for k, v in byx.items() if len(v) >= 8)
    groups: List[List[float]] = []
    for v in tall:
        if groups and v - groups[-1][-1] <= 3:
            groups[-1].append(v)
        else:
            groups.append([v])
    # a printed rule has two edges; a single x is a glyph that happens to stand in a column
    rules = [sum(g) / len(g) for g in groups if (max(g) - min(g)) >= 1.5]
    return [v for v in rules if v > 60] + [RIGHT_EDGE]


def collapse(text: str) -> str:
    """A string printed two or three times gives "88" or "101010"; keep one copy."""
    for k in (2, 3):
        if len(text) % k == 0 and text[: len(text) // k] * k == text:
            return text[: len(text) // k]
    return text


def read_table(stream: bytes) -> List[Dict]:
    items = read_items(stream)
    bounds = column_bounds(stream)
    labels = sorted(((i["y"], int(i["t"])) for i in items
                     if i["x"] < 70 and re.fullmatch(r"\d{1,2}", i["t"])))
    ys = [y for y, _ in labels]
    ns = [n for _, n in labels]

    def row_of(y: float) -> Optional[int]:
        k = bisect.bisect_left(ys, y)
        best = None
        for j in (k - 1, k, k + 1):
            if 0 <= j < len(ys) and (best is None or abs(ys[j] - y) < abs(ys[best] - y)):
                best = j
        if best is None or abs(ys[best] - y) > HALF_ROW:
            return None
        return ns[best]

    cells: Dict[Tuple[int, int], List[Dict]] = {}
    for i in items:
        if not re.fullmatch(r"[0-9.]+", i["t"]):
            continue
        n = row_of(i["y"])
        k = bisect.bisect_right(bounds, i["x"]) - 1
        if n is None or k < 0 or k >= len(bounds) - 1 or k > n:
            continue
        cells.setdefault((n, k), []).append(i)

    table: List[Dict] = []
    for (n, family), group in sorted(cells.items()):
        kept: List[Dict] = []
        for i in sorted(group, key=lambda i: (-i["y"], i["x"])):
            if any(j["t"] == i["t"] and abs(j["x"] - i["x"]) < 3.0 and abs(j["y"] - i["y"]) < 3.0
                   for j in kept):
                continue
            kept.append(i)
        lines: List[Tuple[float, List[Dict]]] = []
        for i in sorted(kept, key=lambda i: -i["y"]):
            if lines and lines[-1][0] - i["y"] <= LINE_GAP:
                lines[-1][1].append(i)
            else:
                lines.append((i["y"], [i]))
        for _, line in lines:
            tokens: List[Dict] = []
            for i in sorted(line, key=lambda i: i["x"]):
                if tokens and i["x"] - tokens[-1]["end"] < 8.0 and tokens[-1]["c"] == i["c"]:
                    tokens[-1]["t"] += i["t"]
                    tokens[-1]["end"] = i["x"] + 6.0 * len(i["t"])
                else:
                    tokens.append({"t": i["t"], "c": i["c"], "end": i["x"] + 6.0 * len(i["t"])})
            rec: Dict = {"n": n, "m": n - family}
            for tok in tokens:
                if "." in tok["t"]:
                    hit = re.search(r"\d\.\d\d", tok["t"])
                    if hit is None:
                        continue
                    rec["energy"] = float(hit.group(0))
                    rec["source"] = SOURCE.get(tok["c"], "?")
                else:
                    rec["p"] = int(collapse(tok["t"]))
                    rec["character"] = CHARACTER.get(tok["c"], "?")
            if len(tokens) == 2 and "p" in rec and "energy" in rec:
                table.append(rec)
    return table


# ----------------------------------------------------------------------------- the geometry

def diameter(n: int, m: int) -> float:
    """The diameter of the tube in nm."""
    return 0.1 * BOND * math.sqrt(3.0 * (n * n + n * m + m * m)) / math.pi


def chiral_angle(n: int, m: int) -> float:
    """The chiral angle in degrees: 0 for a zigzag tube, 30 for an armchair tube."""
    return math.degrees(math.atan2(math.sqrt(3.0) * m, 2.0 * n + m))


def build_tube(n: int, m: int, length: int = 1, bond: float = BOND):
    """One cell of the (n, m) carbon nanotube, periodic along z only.

    ``ase.build.nanotube`` refuses a cell of more than 6,000 atoms, and a tube close to the
    armchair direction has many more, so the sheet is rolled here instead. The graphene lattice
    is cut along the chiral vector C = n a1 + m a2 and the translation vector T, and every atom
    inside that cell is mapped onto the cylinder: the position along C becomes the angle, the
    position along T becomes z.
    """
    import numpy as np
    from ase import Atoms

    a = math.sqrt(3.0) * bond
    a1 = np.array([a * math.sqrt(3.0) / 2.0, a * 0.5])
    a2 = np.array([a * math.sqrt(3.0) / 2.0, -a * 0.5])
    basis = [np.zeros(2), (a1 + a2) / 3.0]

    dr = gcd(2 * n + m, 2 * m + n)
    t1 = (2 * m + n) // dr
    t2 = -(2 * n + m) // dr
    chiral = n * a1 + m * a2
    trans = t1 * a1 + t2 * a2
    cl = float(np.dot(chiral, chiral))
    tl = float(np.dot(trans, trans))

    corners = [(0, 0), (n, m), (t1, t2), (n + t1, m + t2)]
    lo1 = min(c[0] for c in corners) - 2
    hi1 = max(c[0] for c in corners) + 2
    lo2 = min(c[1] for c in corners) - 2
    hi2 = max(c[1] for c in corners) + 2

    us, vs = [], []
    for i in range(lo1, hi1 + 1):
        for j in range(lo2, hi2 + 1):
            for b in basis:
                r = i * a1 + j * a2 + b
                u = float(np.dot(r, chiral)) / cl
                v = float(np.dot(r, trans)) / tl
                if -1e-9 <= u < 1.0 - 1e-9 and -1e-9 <= v < 1.0 - 1e-9:
                    us.append(u % 1.0)
                    vs.append(v % 1.0)
    want = atoms_per_cell(n, m)
    if len(us) != want:
        raise SystemExit("(%d,%d): rolled %d atoms, expected %d" % (n, m, len(us), want))

    radius = math.sqrt(cl) / (2.0 * math.pi)
    height = math.sqrt(tl)
    xyz = []
    for rep in range(length):
        for u, v in zip(us, vs):
            ang = 2.0 * math.pi * u
            xyz.append([radius * math.cos(ang), radius * math.sin(ang), (v + rep) * height])
    cell = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, height * length]]
    tube = Atoms("C%d" % len(xyz), positions=xyz, cell=cell, pbc=[False, False, True])
    tube.info["name"] = "(%d,%d)" % (n, m)
    return tube


def atoms_per_cell(n: int, m: int) -> int:
    """The number of atoms in the shortest cell that repeats along the axis."""
    return 4 * (n * n + n * m + m * m) // gcd(2 * n + m, 2 * m + n)


# ----------------------------------------------------------------------------- the checks

def check(table: Sequence[Dict]) -> None:
    """Refuse a reading of the page that fails any of the three checks."""
    if not table:
        raise SystemExit("no transition was read from the page")
    for rec in table:
        metallic = (rec["n"] - rec["m"]) % 3 == 0
        if rec["character"] != ("metallic" if metallic else "semiconducting"):
            raise SystemExit("the colour of the index disagrees with n - m: %r" % (rec,))
        if (rec["p"] in METALLIC_P) != metallic:
            raise SystemExit("the index p disagrees with n - m: %r" % (rec,))
        if not 0.5 <= rec["energy"] <= 3.5:
            raise SystemExit("the energy is outside 0.5 to 3.5 eV: %r" % (rec,))
    xs = [rec["p"] / diameter(rec["n"], rec["m"]) for rec in table]
    ys = [rec["energy"] for rec in table]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    r = cov / math.sqrt(vx * vy)
    if r < 0.9:
        raise SystemExit("the energy does not rise with p / diameter (correlation %.3f)" % r)
    print("checks passed: %d transitions, correlation of the energy with p / diameter %.3f"
          % (len(table), r))


def label_branches(table: List[Dict]) -> None:
    """A metallic tube splits one transition into two sub-bands; name them lower and upper."""
    groups: Dict[Tuple[int, int, int], List[Dict]] = {}
    for rec in table:
        groups.setdefault((rec["n"], rec["m"], rec["p"]), []).append(rec)
    for recs in groups.values():
        recs.sort(key=lambda r: r["energy"])
        if len(recs) == 1:
            recs[0]["branch"] = "single"
        elif len(recs) == 2:
            recs[0]["branch"] = "lower"
            recs[1]["branch"] = "upper"
        else:
            raise SystemExit("more than two sub-bands for one transition: %r" % (recs,))


# ----------------------------------------------------------------------------- the stages

def digest(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch() -> None:
    import urllib.request

    os.makedirs(CACHE, exist_ok=True)
    for name, (number, want) in sorted(FILES.items()):
        path = os.path.join(CACHE, name)
        if not os.path.exists(path):
            url = BASE.format(number)
            print("downloading %s" % url)
            with urllib.request.urlopen(url, timeout=180) as src:
                body = src.read()
            with open(path, "wb") as fh:
                fh.write(body)
        got = digest(path)
        if got != want:
            raise SystemExit("%s has digest %s, expected %s" % (path, got, want))
        print("%-18s %8d bytes  md5 %s" % (name, os.path.getsize(path), got))


def table() -> None:
    path = os.path.join(CACHE, "atlas_table.pdf")
    if not os.path.exists(path):
        raise SystemExit("%s is missing; run --fetch first" % path)
    with open(path, "rb") as fh:
        data = fh.read()
    rows = read_table(page_stream(data))
    check(rows)
    label_branches(rows)

    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "transitions.csv")
    with io.open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["n", "m", "p", "transition", "branch", "energy_ev", "source", "character",
                    "diameter_nm", "chiral_angle_deg", "atoms_per_cell"])
        for rec in sorted(rows, key=lambda r: (r["n"], -r["m"], r["p"], r["energy"])):
            n, m = rec["n"], rec["m"]
            w.writerow([n, m, rec["p"], TRANSITION[rec["p"]], rec["branch"],
                        "%.2f" % rec["energy"], rec["source"], rec["character"],
                        "%.4f" % diameter(n, m), "%.3f" % chiral_angle(n, m),
                        atoms_per_cell(n, m)])
    with io.open(os.path.join(OUT, "checksums.txt"), "w", encoding="utf-8", newline="") as fh:
        fh.write("# source: https://doi.org/10.1038/nnano.2012.52\n")
        for name, (number, want) in sorted(FILES.items()):
            path = os.path.join(CACHE, name)
            fh.write("# file: %s\n" % BASE.format(number))
            fh.write("%d bytes, md5 %s  %s\n" % (os.path.getsize(path), want, name))

    species = {(r["n"], r["m"]) for r in rows}
    measured = {(r["n"], r["m"]) for r in rows if r["source"] != "interpolated"}
    counts = {}
    for r in rows:
        counts[r["source"]] = counts.get(r["source"], 0) + 1
    print("wrote %s" % out)
    print("%d transitions of %d species; %d species have a measured energy" %
          (len(rows), len(species), len(measured)))
    print("energies by source: %s" % ", ".join("%s %d" % kv for kv in sorted(counts.items())))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fetch", action="store_true", help="download the supplementary files")
    ap.add_argument("--table", action="store_true", help="write examples/nanotube_gaps")
    args = ap.parse_args(argv)
    if args.fetch:
        fetch()
    if args.table:
        table()
    if not (args.fetch or args.table):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Rebuild data/nuclides.csv from the tables copied out of the two papers.

    python scripts/build_dataset.py

The papers share many nuclides, and Cui 2019 has 14 rows twice because of a page
break. Each nuclide is kept once. Where both papers list it, the 2019 values are
used: they are newer and give Q to three decimal places.
"""

import csv
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

ELEMENTS = {
    "Hg": 80, "Tl": 81, "Pb": 82, "Bi": 83, "Po": 84, "At": 85, "Rn": 86, "Fr": 87,
    "Ra": 88, "Ac": 89, "Th": 90, "Pa": 91, "U": 92, "Np": 93, "Pu": 94, "Am": 95,
    "Cm": 96, "Bk": 97, "Cf": 98, "Es": 99, "Fm": 100, "Md": 101, "No": 102,
    "Lr": 103, "Rf": 104, "Db": 105, "Sg": 106, "Bh": 107, "Hs": 108, "Mt": 109,
    "Ds": 110, "Rg": 111, "Cn": 112, "Nh": 113, "Fl": 114, "Mc": 115, "Lv": 116,
    "Ts": 117, "Og": 118,
}
SYMBOLS = {Z: symbol for symbol, Z in ELEMENTS.items()}

# mass number, then element symbol (2019) or proton number (2018), then Q
ROW = re.compile(r"\s*(\d{3})([A-Z][a-z]?|\d{3})\s+(\d+\.\d+)\s")
# numbers written like 2.31 × 10−4; the first two are experiment and ELDM
SCIENTIFIC = re.compile(r"(\d+\.\d+)\s*×\s*10\s*([−-]?\d+)")


def read_table(path, source):
    for line in path.read_text(encoding="utf-8").splitlines():
        row = ROW.match(line)
        if not row:
            if line.strip():
                raise ValueError(f"Can't read this line of {path.name}: {line}")
            continue
        A, element, Q = int(row[1]), row[2], row[3]
        Z = int(element) if element.isdigit() else ELEMENTS[element]
        half_life, eldm = [
            f"{mantissa}e{exponent.replace('−', '-')}"
            for mantissa, exponent in SCIENTIFIC.findall(line)[:2]
        ]
        yield [SYMBOLS[Z], Z, A - Z, A, Q, half_life, eldm, source]


def main():
    tables = DATA / "source_tables"
    nuclides = {}
    for name, source in (("cui_2019_table1.txt", "Cui 2019"), ("cui_2018_table1.txt", "Cui 2018")):
        for row in read_table(tables / name, source):
            nuclides.setdefault((row[1], row[2]), row)  # the first one read is kept

    with open(DATA / "nuclides.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["element", "Z", "N", "A", "Q_MeV", "half_life_s", "eldm_half_life_s", "source"])
        writer.writerows(nuclides[key] for key in sorted(nuclides))
    print(f"Wrote {len(nuclides)} nuclides")


if __name__ == "__main__":
    main()

"""The nuclide dataset and the eight input features built from it."""

import csv
from pathlib import Path

import numpy as np

DATABASE = Path(__file__).resolve().parent.parent / "data" / "nuclides.csv"

MAGIC_PROTONS = (2, 8, 20, 28, 50, 82, 126)
MAGIC_NEUTRONS = (2, 8, 20, 28, 50, 82, 126, 184)


def distance_to_magic(number, magic_numbers):
    """Distance from a nucleon number to the nearest magic number."""
    return min(abs(number - magic) for magic in magic_numbers)


def make_features(Z, N, Q):
    """Network inputs for one nuclide.

    Z, N, A, Q (MeV), distance from Z and from N to a magic number, and whether
    Z and N are odd (1) or even (0).
    """
    return np.array([
        Z,
        N,
        Z + N,
        Q,
        distance_to_magic(Z, MAGIC_PROTONS),
        distance_to_magic(N, MAGIC_NEUTRONS),
        Z % 2,
        N % 2,
    ], dtype=float)


class Data:
    """Measured half-lives, with the ELDM prediction for each nuclide.

    Half-lives are held as base-10 logarithms of the value in seconds.
    """

    def __init__(self, path=DATABASE):
        with open(path, newline="") as database:
            rows = list(csv.DictReader(database))

        self.names = [f"{row['element']}-{row['A']}" for row in rows]
        self.Z = np.array([int(row["Z"]) for row in rows])
        self.N = np.array([int(row["N"]) for row in rows])
        self.A = np.array([int(row["A"]) for row in rows])
        self.Q = np.array([float(row["Q_MeV"]) for row in rows])
        self.log_half_life = np.log10([float(row["half_life_s"]) for row in rows])
        self.log_eldm = np.log10([float(row["eldm_half_life_s"]) for row in rows])
        self.features = np.array([
            make_features(Z, N, Q) for Z, N, Q in zip(self.Z, self.N, self.Q)
        ])

    def __len__(self):
        return len(self.names)

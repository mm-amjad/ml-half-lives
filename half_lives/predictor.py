"""Predict one half-life with the trained network.

    python -m half_lives.predictor 118 176 11.81
"""

import argparse
from functools import lru_cache
from pathlib import Path

from .data import make_features
from .network import Network

MODEL = Path(__file__).resolve().parent / "model.npz"


@lru_cache(maxsize=1)
def load_model():
    return Network.load(MODEL)


def predict(Z, N, Q):
    """Predicted log10 of the half-life in seconds. Q is in MeV."""
    return load_model().feedforward(make_features(Z, N, Q)).item()


def outside_training_range(Z, N, Q):
    """Describe each input that lies outside the data the network learned from."""
    model = load_model()
    inputs = (("Z", Z, 0), ("N", N, 1), ("Q", Q, 3))
    return [
        f"{name} = {value:g} is outside {model.input_min[i]:g} to {model.input_max[i]:g}"
        for name, value, i in inputs
        if not model.input_min[i] <= value <= model.input_max[i]
    ]


def format_half_life(log_half_life):
    """Three significant figures, so that short half-lives don't round to zero."""
    return f"{10 ** log_half_life:.3g} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("Z", type=int, help="protons")
    parser.add_argument("N", type=int, help="neutrons")
    parser.add_argument("Q", type=float, help="decay energy in MeV")
    args = parser.parse_args()

    log_half_life = predict(args.Z, args.N, args.Q)
    print(f"Half-life: {format_half_life(log_half_life)}")
    print(f"log10(half-life in seconds): {log_half_life:.2f}")
    for warning in outside_training_range(args.Z, args.N, args.Q):
        print(f"Warning: {warning}, so this is an extrapolation")


if __name__ == "__main__":
    main()

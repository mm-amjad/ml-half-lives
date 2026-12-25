"""Compare the network with the ELDM on nuclides it has never seen.

    python -m half_lives.evaluate

Uses repeated 5-fold cross-validation. Each nuclide is predicted by a network
trained without it, so every score below is on unseen data. The predictions are
written to results/cross_validation.csv.

Add --without-odd-even to leave out the two odd/even inputs. Those predictions
are written to results/cross_validation_without_odd_even.csv.
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .data import Data
from .network import Network

HIDDEN_LAYERS = [16, 20, 20, 16]
INPUTS = 8  # the last two are the odd/even inputs
EPOCHS = 1000
FOLDS = 5
RESULTS_FOLDER = Path(__file__).resolve().parent.parent / "results"
RESULTS = RESULTS_FOLDER / "cross_validation.csv"
RESULTS_WITHOUT_ODD_EVEN = RESULTS_FOLDER / "cross_validation_without_odd_even.csv"


def deviation(predicted, measured):
    """Standard deviation from experiment: sqrt(mean((predicted - measured)^2))."""
    return float(np.sqrt(np.mean((np.asarray(predicted) - np.asarray(measured)) ** 2)))


def split_folds(size, folds, rng):
    """Shuffle the indices and deal them into folds that do not overlap."""
    return np.array_split(rng.permutation(size), folds)


def predict_held_out(job):
    """Train on everything outside one fold, then predict that fold."""
    repeat, fold, epochs, inputs = job
    data = Data()
    features = data.features[:, :inputs]
    folds = split_folds(len(data), FOLDS, np.random.default_rng(repeat))
    held_out = folds[fold]
    training = np.concatenate([f for i, f in enumerate(folds) if i != fold])

    network = Network([inputs, *HIDDEN_LAYERS, 1], rng=[repeat, fold])
    network.train(features[training], data.log_half_life[training], epochs)
    return repeat, held_out, network.predict(features[held_out])


def cross_validate(repeats, epochs=EPOCHS, inputs=INPUTS):
    """Held-out predictions, one row per repeat and one column per nuclide."""
    predictions = np.full((repeats, len(Data())), np.nan)
    jobs = [(r, f, epochs, inputs) for r in range(repeats) for f in range(FOLDS)]
    with ProcessPoolExecutor() as pool:
        for repeat, held_out, predicted in pool.map(predict_held_out, jobs):
            predictions[repeat, held_out] = predicted
    return predictions


def save_predictions(data, predictions, path):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(["nuclide", "log10_measured", "log10_eldm"]
                        + [f"log10_network_{r + 1}" for r in range(len(predictions))])
        for i, name in enumerate(data.names):
            values = [data.log_half_life[i], data.log_eldm[i], *predictions[:, i]]
            writer.writerow([name] + [f"{value:.4f}" for value in values])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--without-odd-even", action="store_true")
    args = parser.parse_args()

    data = Data()
    inputs = INPUTS - 2 if args.without_odd_even else INPUTS
    predictions = cross_validate(args.repeats, args.epochs, inputs)
    path = RESULTS_WITHOUT_ODD_EVEN if args.without_odd_even else RESULTS
    save_predictions(data, predictions, path)

    scores = [deviation(row, data.log_half_life) for row in predictions]
    eldm = deviation(data.log_eldm, data.log_half_life)
    print(f"{len(data)} nuclides, {FOLDS}-fold cross-validation, {args.repeats} repeats")
    print("Standard deviation from experiment, in log10(seconds):")
    print(f"  Network  {np.mean(scores):.3f}  (repeats range {min(scores):.3f} to {max(scores):.3f})")
    print(f"  ELDM     {eldm:.3f}")
    print(f"  Network better than ELDM in {sum(s < eldm for s in scores)} of {args.repeats} repeats")


if __name__ == "__main__":
    main()

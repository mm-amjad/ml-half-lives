"""Break down the cross-validation results behind the README's explanation.

    python -m half_lives.analyse

Reads results/cross_validation.csv, which evaluate.py writes.
"""

import csv

import numpy as np

from .data import Data
from .evaluate import FOLDS, RESULTS, deviation, split_folds


def load_predictions(path=RESULTS):
    """Held-out network predictions, one row per repeat."""
    with open(path, newline="") as file:
        rows = list(csv.DictReader(file))
    repeats = [name for name in rows[0] if name.startswith("log10_network_")]
    return np.array([[float(row[name]) for row in rows] for name in repeats])


def cross_validate_linear(inputs, targets, repeats):
    """Score a least-squares fit on the same splits as the network."""
    inputs = np.column_stack([np.ones(len(targets)), inputs])
    scores = []
    for repeat in range(repeats):
        predicted = np.empty(len(targets))
        for held_out in split_folds(len(targets), FOLDS, np.random.default_rng(repeat)):
            training = np.setdiff1d(np.arange(len(targets)), held_out)
            fit = np.linalg.lstsq(inputs[training], targets[training], rcond=None)[0]
            predicted[held_out] = inputs[held_out] @ fit
        scores.append(deviation(predicted, targets))
    return np.mean(scores)


def main():
    data = Data()
    measured = data.log_half_life
    predictions = load_predictions()
    network_errors = predictions - measured
    eldm_errors = data.log_eldm - measured
    repeats = len(predictions)

    print("Deviation on unseen nuclides")
    print(f"  Network                {np.mean([deviation(p, measured) for p in predictions]):.3f}")
    print(f"  ELDM                   {deviation(data.log_eldm, measured):.3f}")
    linear = cross_validate_linear(np.column_stack([data.Z, data.N, data.Q]), measured, repeats)
    print(f"  Linear fit to Z, N, Q  {linear:.3f}")
    average = cross_validate_linear(np.empty((len(data), 0)), measured, repeats)
    print(f"  Always the average     {average:.3f}")

    print("\nShare of predictions within a factor of the measured half-life")
    for factor in (2, 5, 10):
        network = np.mean(np.abs(network_errors) < np.log10(factor))
        eldm = np.mean(np.abs(eldm_errors) < np.log10(factor))
        print(f"  {factor:2}  network {network:.0%}, ELDM {eldm:.0%}")

    correlation = np.mean([np.corrcoef(e, eldm_errors)[0, 1] for e in network_errors])
    print(f"\nCorrelation between the network's errors and the ELDM's: {correlation:.2f}")

    print("\nAverage error in log10(seconds); positive means predicted too long")
    odd_Z, odd_N = data.Z % 2 == 1, data.N % 2 == 1
    for name, group in (("even Z, even N", ~odd_Z & ~odd_N),
                        ("one odd", odd_Z != odd_N),
                        ("odd Z, odd N", odd_Z & odd_N)):
        print(f"  {name:15} {group.sum():3} nuclides  "
              f"network {network_errors[:, group].mean():+.2f}, ELDM {eldm_errors[group].mean():+.2f}")


if __name__ == "__main__":
    main()

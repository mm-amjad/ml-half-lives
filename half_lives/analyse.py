"""Break down the cross-validation results behind the README's explanation.

    python -m half_lives.analyse

Reads the two files of predictions in results/, which evaluate.py writes.
"""

import csv

import numpy as np

from .data import Data
from .evaluate import FOLDS, RESULTS, RESULTS_WITHOUT_ODD_EVEN, deviation, split_folds


def load_predictions(path):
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


def average_deviation(predictions, measured):
    return np.mean([deviation(predicted, measured) for predicted in predictions])


def difference_interval(predictions, others, measured, samples=5000):
    """95% bootstrap interval, over nuclides, for the difference in deviation."""
    rng = np.random.default_rng(0)
    differences = []
    for _ in range(samples):
        chosen = rng.integers(0, len(measured), len(measured))
        differences.append(average_deviation(predictions[:, chosen], measured[chosen])
                           - average_deviation(others[:, chosen], measured[chosen]))
    return np.percentile(differences, [2.5, 97.5])


def main():
    data = Data()
    measured = data.log_half_life
    network = load_predictions(RESULTS)
    without = load_predictions(RESULTS_WITHOUT_ODD_EVEN)
    eldm = data.log_eldm[np.newaxis]
    models = (("network", network), ("without odd/even", without), ("ELDM", eldm))

    basic = np.column_stack([data.Z, data.N, data.Q])
    odd_even = np.column_stack([data.Z % 2, data.N % 2])
    fits = (("Linear fit to Z, N, Q, odd/even", np.column_stack([basic, odd_even])),
            ("Linear fit to Z, N, Q", basic),
            ("ELDM with a linear odd/even fix", np.column_stack([data.log_eldm, odd_even])),
            ("Always the average", np.empty((len(data), 0))))

    print("Deviation on unseen nuclides")
    print(f"  {'Network':32} {average_deviation(network, measured):.3f}")
    print(f"  {'Network without odd/even inputs':32} {average_deviation(without, measured):.3f}")
    print(f"  {'ELDM':32} {average_deviation(eldm, measured):.3f}")
    for name, inputs in fits:
        print(f"  {name:32} {cross_validate_linear(inputs, measured, len(network)):.3f}")

    print("\nDifference in deviation, 95% interval (negative favours the network)")
    for name, others in models[1:]:
        low, high = difference_interval(network, others, measured)
        print(f"  Network against {name:17} {low:+.3f} to {high:+.3f}")

    print("\nShare of predictions within a factor of the measured half-life")
    for factor in (2, 5, 10):
        shares = [f"{name} {np.mean(np.abs(p - measured) < np.log10(factor)):.0%}" for name, p in models]
        print(f"  {factor:2}  {', '.join(shares)}")

    correlation = np.mean([np.corrcoef(p - measured, eldm[0] - measured)[0, 1] for p in network])
    print(f"\nCorrelation between the network's errors and the ELDM's: {correlation:.2f}")

    print("\nAverage error in log10(seconds); positive means predicted too long")
    odd_Z, odd_N = data.Z % 2 == 1, data.N % 2 == 1
    for group_name, group in (("even Z, even N", ~odd_Z & ~odd_N),
                              ("one odd", odd_Z != odd_N),
                              ("odd Z, odd N", odd_Z & odd_N)):
        errors = [f"{name} {np.mean((p - measured)[:, group]):+.2f}" for name, p in models]
        print(f"  {group_name:15} {group.sum():3} nuclides  {', '.join(errors)}")


if __name__ == "__main__":
    main()

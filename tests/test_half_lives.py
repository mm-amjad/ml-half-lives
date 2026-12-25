import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from half_lives.data import DATABASE, Data, make_features
from half_lives.evaluate import HIDDEN_LAYERS, INPUTS, deviation, split_folds
from half_lives.network import Network
from half_lives.predictor import format_half_life, outside_training_range, predict

ROOT = Path(__file__).resolve().parent.parent


def test_dataset_has_no_repeated_nuclides():
    data = Data()
    assert len(data) == 150
    assert len(set(zip(data.Z, data.N))) == 150
    assert np.array_equal(data.Z + data.N, data.A)


def test_dataset_matches_source_tables():
    before = DATABASE.read_text()
    subprocess.run([sys.executable, ROOT / "scripts" / "build_dataset.py"], check=True)
    assert DATABASE.read_text() == before


def test_features():
    # Pb-208 is doubly magic
    assert make_features(82, 126, 5.0).tolist() == [82, 126, 208, 5.0, 0, 0, 0, 0]
    # N = 176 is 8 away from the magic number 184
    assert make_features(118, 176, 11.81).tolist() == [118, 176, 294, 11.81, 8, 8, 0, 0]

    # Bi-187 has odd Z and even N
    assert make_features(83, 104, 7.778).tolist()[-2:] == [1, 0]


def test_backpropagation_matches_numerical_gradient():
    network = Network([6, 5, 4, 1], rng=0)
    features, target, step = np.linspace(0.1, 0.9, 6), 0.7, 1e-6
    delta_weights, delta_biases = network.gradients(features, target)

    def cost():
        return (network.feedforward(features).item() - target) ** 2 / 2

    for values, deltas in ((network.weights, delta_weights), (network.biases, delta_biases)):
        for layer, delta in zip(values, deltas):
            for index in np.ndindex(layer.shape):
                original = layer[index]
                layer[index] = original + step
                above = cost()
                layer[index] = original - step
                below = cost()
                layer[index] = original
                assert delta[index] == pytest.approx((above - below) / (2 * step), abs=1e-7)


def test_training_reduces_the_error():
    data = Data()
    network = Network([INPUTS, *HIDDEN_LAYERS, 1], rng=0)
    network.fit_normalisation(data.features)
    before = deviation(network.predict(data.features), data.log_half_life)
    network.train(data.features, data.log_half_life, epochs=5)
    assert deviation(network.predict(data.features), data.log_half_life) < before


def test_saved_network_predicts_the_same(tmp_path):
    data = Data()
    network = Network([INPUTS, 8, 1], rng=0)
    network.fit_normalisation(data.features)
    network.save(tmp_path / "model.npz")
    loaded = Network.load(tmp_path / "model.npz")
    assert np.array_equal(network.predict(data.features), loaded.predict(data.features))


def test_deviation():
    # does not shrink as the test set grows
    assert deviation([1, 1], [0, 0]) == 1
    assert deviation([1] * 50, [0] * 50) == 1


def test_folds_do_not_overlap():
    folds = split_folds(150, 5, np.random.default_rng(0))
    assert sorted(np.concatenate(folds)) == list(range(150))


def test_predictor():
    assert np.isfinite(predict(118, 176, 11.81))
    assert outside_training_range(118, 176, 11.81) == []
    assert len(outside_training_range(20, 20, 5.0)) == 3
    assert format_half_life(np.log10(2.15e-6)) == "2.15e-06 s"

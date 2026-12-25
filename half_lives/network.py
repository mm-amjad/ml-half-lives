"""A multilayer perceptron with hand-written backpropagation, using only NumPy."""

import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def sigmoid_prime(x):
    return sigmoid(x) * (1 - sigmoid(x))


class Network:
    """Sigmoid hidden layers and a linear output, trained one example at a time.

    structure is the number of neurons in each layer, e.g. [6, 16, 20, 20, 16, 1].
    """

    def __init__(self, structure, learning_rate=0.01, rng=None):
        rng = np.random.default_rng(rng)
        self.structure = list(structure)
        self.size = len(self.structure)
        self.learning_rate = learning_rate

        # one weight matrix and one bias vector between each pair of layers
        self.weights = []
        self.biases = []
        for x in range(self.size - 1):
            shape = (self.structure[x + 1], self.structure[x])
            self.weights.append(rng.uniform(-1, 1, shape))
            self.biases.append(rng.uniform(-1, 1, (self.structure[x + 1], 1)))

        # range of each input in the training set, used for min-max normalisation
        self.input_min = np.zeros(self.structure[0])
        self.input_max = np.ones(self.structure[0])

    def fit_normalisation(self, dataset):
        """Take the input ranges from the training set, and only from there."""
        self.input_min = np.min(dataset, axis=0)
        self.input_max = np.max(dataset, axis=0)

    def normalise(self, features):
        span = self.input_max - self.input_min
        return ((np.asarray(features) - self.input_min) / span).reshape(-1, 1)

    def feedforward(self, features):
        """Return the output, keeping each layer's values for backpropagation."""
        self.activations = [self.normalise(features)]
        self.preactive = []  # weighted sums before the activation function

        for x in range(self.size - 1):
            z = self.weights[x] @ self.activations[x] + self.biases[x]
            self.preactive.append(z)
            is_output = x == self.size - 2
            self.activations.append(z if is_output else sigmoid(z))

        return self.activations[-1]

    def gradients(self, features, target):
        """Gradient of the cost (output - target)^2 / 2 for one example."""
        delta_weights = [None] * (self.size - 1)
        delta_biases = [None] * (self.size - 1)

        # the output layer is linear, so its error is just the difference
        error = self.feedforward(features) - target
        delta_biases[-1] = error
        delta_weights[-1] = error @ self.activations[-2].T

        # propagate the error backwards through the hidden layers
        for x in range(self.size - 3, -1, -1):
            error = (self.weights[x + 1].T @ error) * sigmoid_prime(self.preactive[x])
            delta_biases[x] = error
            delta_weights[x] = error @ self.activations[x].T

        return delta_weights, delta_biases

    def backpropagation(self, features, target):
        """One step of gradient descent on a single example."""
        delta_weights, delta_biases = self.gradients(features, target)
        for x in range(self.size - 1):
            self.weights[x] -= self.learning_rate * delta_weights[x]
            self.biases[x] -= self.learning_rate * delta_biases[x]

    def train(self, dataset, targets, epochs):
        self.fit_normalisation(dataset)
        for _ in range(epochs):
            for features, target in zip(dataset, targets):
                self.backpropagation(features, target)

    def predict(self, dataset):
        """Predicted log10 half-life for each row of features."""
        return np.array([self.feedforward(row).item() for row in dataset])

    def save(self, path):
        arrays = {"input_min": self.input_min, "input_max": self.input_max}
        for x in range(self.size - 1):
            arrays[f"weights_{x}"] = self.weights[x]
            arrays[f"biases_{x}"] = self.biases[x]
        np.savez(path, structure=self.structure, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path) as arrays:
            network = cls(arrays["structure"].tolist())
            network.input_min = arrays["input_min"]
            network.input_max = arrays["input_max"]
            for x in range(network.size - 1):
                network.weights[x] = arrays[f"weights_{x}"]
                network.biases[x] = arrays[f"biases_{x}"]
        return network

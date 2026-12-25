"""Train the network that the app uses, on the whole dataset.

    python -m half_lives.train

This network has seen every nuclide in the dataset, so it can't be scored on
them. See evaluate.py for its accuracy on unseen nuclides.
"""

from .data import Data
from .evaluate import EPOCHS, HIDDEN_LAYERS, INPUTS
from .network import Network
from .predictor import MODEL


def main():
    data = Data()
    network = Network([INPUTS, *HIDDEN_LAYERS, 1], rng=0)
    print(f"Training on {len(data)} nuclides for {EPOCHS} epochs...")
    network.train(data.features, data.log_half_life, EPOCHS)
    network.save(MODEL)
    print(f"Saved to {MODEL}")


if __name__ == "__main__":
    main()

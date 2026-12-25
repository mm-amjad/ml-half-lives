# Prototypes

Early experiments from 2022, kept as a record of how the project developed. The working code is in [`half_lives/`](../half_lives/).

These files are unchanged, and most no longer run. They also use the original dataset, which contains repeated nuclides.

| File | What it was | State |
|---|---|---|
| `FeedForward Prototypes/FeedPrototype1.py`, `FeedPrototype2.py` | First forward passes, with random weights | Run |
| `FeedForward Prototypes/FeedPrototype3.py` | Forward pass using a `Data` class | Needs the old `data.py` |
| `Backprop Prototypes/BackpropPrototype.py` | First backpropagation | Indentation error near the end |
| `Backprop Prototypes/BackpropPrototype2.py` | Backpropagation in a loop over layers | Needs the old `data.py` |
| `Network2.py` | First version of the `Network` class | Needs the old `data.py` |
| `Databasing Prototypes/` | Reading and plotting the data | Needs a `Database.txt` with a header row |
| `RegressionTF.py` | TensorFlow linear regression for comparison | Uses an undefined variable; the half-life is left in the inputs, so its score means nothing |
| `JoblibTest.py` | Saving and loading arrays | Runs, if joblib is installed |
| `Normalisation Notes.txt` | Notes on scaling the inputs | |

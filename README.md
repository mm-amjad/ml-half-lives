# Alpha-decay half-lives with a neural network

A neural network that predicts how long a heavy nucleus takes to alpha-decay. The network, including its backpropagation, is written from scratch in NumPy. It comes with a small desktop app.

I built it in 2022 as my A-Level Computer Science project.

![The app predicting the half-life of oganesson-294](docs/app.png)

## Results

**On nuclides it has not seen, the network is about as accurate as the ELDM**, the effective liquid drop model, which is an established physics model of alpha decay. The network scores slightly better, but the gap is too small to say that it beats the ELDM.

| Model | σ (lower is better) |
|---|---|
| Network | 0.558 (0.534 to 0.601 over 10 repeats) |
| Network without the odd/even inputs | 0.580 (0.549 to 0.629 over 10 repeats) |
| ELDM | 0.572 |
| Linear fit to Z, N, Q and odd/even | 0.559 |
| Always guessing the average half-life | 1.957 |

![Predicted against measured half-lives for the network and the ELDM](results/predicted_vs_measured.png)

Each point is one nuclide, and a perfect prediction sits on the line. The plot shows the network's most typical repeat.

### What σ means

The measured half-lives run from about 2 microseconds to over an hour, so the models predict log₁₀ of the half-life instead of the half-life itself. σ is the typical size of the error in that logarithm. An error of 1 means the prediction is wrong by a factor of 10, and 0.56 means a factor of about 3.6.

| Predictions within | Network | ELDM |
|---|---|---|
| a factor of 2 | 44% | 35% |
| a factor of 5 | 82% | 75% |
| a factor of 10 | 93% | 95% |

The network is close more often, but it also makes slightly more large misses. σ squares the errors, so those misses cancel out much of the advantage.

### How it was tested

The data is split into five parts. A network is trained on four of them and predicts the fifth, and this is done for each part in turn, so every nuclide is predicted by a network that never saw it. This is repeated 10 times with different random splits and starting weights. The network scored better than the ELDM in 8 of the 10. But the repeats all share the same 150 nuclides, and the result depends on which nuclides those are: the 95% interval for the gap runs from 0.075 in the network's favour to 0.047 in the ELDM's.

### What the odd/even inputs do

Unpaired protons or neutrons slow alpha decay down. The first version of the network had no input for this, and its errors showed it. Two inputs were added, for whether Z and N are odd or even, and nothing else was changed.

| Average prediction, compared with the measured half-life | Without the inputs | With them | ELDM |
|---|---|---|---|
| Z and N both even | 2.6 times too long | within 5% | 2.2 times too long |
| Z and N both odd | about half | within 5% | about 0.4 times |

The bias has gone. The overall score improved less, from 0.580 to 0.558, because most of the error is scatter between individual nuclides. The 95% interval for that improvement just includes zero.

### Why it stops there

- **Most of the pattern is simple.** Half-life depends mainly on the decay energy Q and the proton number Z: more energy means faster decay, and more protons mean a higher barrier for the alpha particle to escape through. On a log scale this is close to a straight line, so a linear fit with the same information scores 0.559, level with the network.
- **The ELDM can be corrected too.** Giving it a simple odd/even correction, fitted to the training data, brings it to 0.517. That is better than the network.
- **Some nuclides are hard for both models.** Their errors have a correlation of 0.67. For example, both predict a half-life for Bi-187 that is far too short. The inputs do not say why.
- **There is not much data.** Each network learns from only 120 nuclides.

The clearest next step is to train the network on the ELDM's errors, so that it adds to the physics instead of relearning it. Freitas and Clark got their best results this way. Run `python -m half_lives.analyse` to reproduce the numbers in this section.

### Correction to the 2022 write-up

The original [write-up](write-up/) concludes that the network beats the ELDM. That conclusion does not hold, for three reasons:

- **The test sets overlapped the training set.** Of the three test rounds, the second and third drew new random test sets without retraining, so about 80% of each was training data.
- **The dataset contained repeats.** 64 of its 213 rows were second copies of a nuclide, so even the first test set shared nuclides with the training set.
- **Only winning networks were kept.** Training was repeated until a network beat the ELDM in all three rounds.

The deviation was also divided by *n* instead of √*n*. That made both scores look smaller, but did not change which was better.

## Run it

You need Python 3.10 or later. The app also needs Tkinter, which comes with most Python installs (on Ubuntu, `sudo apt install python3-tk`).

```
git clone https://github.com/mm-amjad/ml-half-lives.git
cd ml-half-lives
pip install -r requirements.txt
```

Run every command from this folder:

| Command | What it does |
|---|---|
| `python -m half_lives.gui` | Opens the app |
| `python -m half_lives.predictor 118 176 11.81` | Predicts one half-life from Z, N and Q in MeV |
| `python -m half_lives.evaluate` | Repeats the comparison above (about 5 minutes on 2 cores) |
| `python -m half_lives.evaluate --without-odd-even` | The same, without the odd/even inputs |
| `python -m half_lives.analyse` | Breaks down the results, as explained above |
| `python scripts/plot_results.py` | Redraws the plot |
| `python -m half_lives.train` | Retrains the network the app uses |
| `python scripts/build_dataset.py` | Rebuilds the dataset from the source tables |
| `python -m pytest` | Runs the tests |

Predictions are only meaningful for nuclides like those in the dataset: Z from 80 to 118, N from 91 to 177, and Q from 6.7 to 11.9 MeV. The app warns you outside that range. It gives a half-life for any input, even a nucleus that does not alpha-decay.

## How it works

- **Inputs:** proton number Z, neutron number N, mass number A, decay energy Q, the distances from Z and N to the nearest magic number, and whether Z and N are odd or even. Each is scaled to between 0 and 1 using the training data.
- **Network:** four hidden layers of 16, 20, 20 and 16 neurons with sigmoid activation, and one linear output.
- **Output:** log₁₀ of the half-life in seconds.
- **Training:** gradient descent on the squared error, one nuclide at a time, with a learning rate of 0.01 for 1000 epochs. The tests check the backpropagation against numerical gradients.

## Data

`data/nuclides.csv` holds 150 nuclides: 120 from Cui et al. (2019) and 30 more from Cui et al. (2018). Where both papers list a nuclide, the 2019 values are used. Both papers also give the ELDM predictions.

## What's in here

| Folder | Contents |
|---|---|
| `half_lives/` | The network, evaluation, predictor and app |
| `data/` | The dataset and the tables it is built from |
| `scripts/` | Building the dataset and drawing the plot |
| `tests/` | Automated tests |
| `results/` | Cross-validation predictions and the plot |
| [`prototypes/`](prototypes/) | Early experiments from 2022, kept as they were |
| [`write-up/`](write-up/) | The A-Level coursework report, screenshots and demo video |

## References

- J. P. Cui et al., "α-decay half-lives of superheavy nuclei", *Physical Review C* 97, 014316 (2018).
- J. P. Cui et al., "α-decay half-lives of neutron-deficient nuclei", *Nuclear Physics A* 987, 99–111 (2019).
- P. S. A. Freitas and J. W. Clark, "Experiments in machine learning of α-decay half-lives", [arXiv:1910.12345](https://arxiv.org/abs/1910.12345) (2019). The input features are based on this paper.
- T. Bayram, S. Akkoyun and S. Kara, "α-decay half-life calculations of superheavy nuclei using artificial neural networks", *Journal of Physics: Conference Series* 490, 012105 (2014).

The app's layout was generated with [Tkinter Designer](https://github.com/ParthJadhav/Tkinter-Designer).

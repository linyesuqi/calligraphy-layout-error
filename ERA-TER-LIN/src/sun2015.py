"""Re-implementation in Python of the model of Sun et al., IJCAI 2015 (global features, network Net_g).

WHAT THE PAPER SAYS (Sections 3 and 4.1):
  - training set = images 001, 003, 005, 007, 009 of every character; test set = the even ones
  - a 4-layer back-propagation (BP) neural network with (22, 20, 10, 3) neurons:
    22 global features in, two hidden layers of 20 and 10 neurons, 3 outputs
  - the outputs are the probabilities (p_good, p_medium, p_bad) of the 3 aesthetic levels
  - score  S = 100 * p_good + 50 * p_medium + 0 * p_bad   (Eq. 1)
  - error  E_g = |S_g - S_h|
  - training: gradient descent with momentum (TRAINGDM)
  - the settings were chosen "to achieve the best evaluation results in the training dataset"

WHAT THE PAPER DOES NOT SAY (our choices):
  - activation of the hidden neurons: tanh (the usual choice for a BP network)
  - output neurons: linear, not forced to sum to 1 (Table 1 of the paper has a score of 100.66,
    which is impossible with real probabilities)
  - loss: mean squared error between the predicted and the true probabilities
  - features rescaled to [-1, 1] using the training images (otherwise large features dominate)
  - learning rate, momentum, number of epochs: chosen with the paper's criterion (run_2015.py)

The network itself is scikit-learn's MLPRegressor: we only set its parameters.
"""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from src import config

EVALUATION_FILE = config.CHAED / "EvaluationData.txt"


#data

def load_vote_proportions():
    """Read the single votes (0 = bad, 50 = medium, 100 = good) and return, for every image
    (charID), the fraction of good / medium / bad votes and the human grading error."""
    votes = pd.read_csv(EVALUATION_FILE, sep="\t")
    g = votes.groupby("charID")["score"]
    table = pd.DataFrame({
        "n_votes": g.size(),
        "p_good": g.apply(lambda v: (v == 100).mean()),
        "p_medium": g.apply(lambda v: (v == 50).mean()),
        "p_bad": g.apply(lambda v: (v == 0).mean()),
        # human grading error E_h: how far each person is from the average score of the image
        "human_error": g.apply(lambda v: (v - v.mean()).abs().mean()),
        # V_h in Table 1: root mean square of those differences
        "human_Vh": g.apply(lambda v: np.sqrt(((v - v.mean()) ** 2).mean())),
    })
    return table.reset_index()


def split_odd_even(df):
    """Training = images 001, 003, 005, 007, 009; test = images 002, 004, 006, 008, 010."""
    number = df["imageID"].str[:3].astype(int)
    return df[number % 2 == 1], df[number % 2 == 0]


def probabilities_to_score(p):
    """Eq. 1 of the paper: S = 100 * p_good + 50 * p_medium (columns: good, medium, bad)."""
    p = np.asarray(p)
    return 100 * p[:, 0] + 50 * p[:, 1]


#model

def make_net_g(lr=0.01, momentum=0.9, epochs=1000, seed=0):
    """Net_g of the paper: a back-propagation network (MLP) with (22, 20, 10, 3) neurons,
    trained with gradient descent with momentum. We use scikit-learn's MLP and only set
    the parameters: the 22 inputs and 3 outputs are taken from the data automatically."""
    return make_pipeline(
        MinMaxScaler(feature_range=(-1, 1)),          # features rescaled to [-1, 1]
        MLPRegressor(
            hidden_layer_sizes=(20, 10),              # paper: 22 -> 20 -> 10 -> 3
            activation="tanh",                        # hidden neurons (output is linear)
            solver="sgd",                             # gradient descent ...
            momentum=momentum,                        # ... with momentum (TRAINGDM)
            nesterovs_momentum=False,                 # classic momentum, not the Nesterov variant
            learning_rate="constant",                 # the learning rate does not change
            learning_rate_init=lr,
            batch_size=10000,                         # more than our images = all images at every step
            max_iter=epochs,                          # number of epochs
            alpha=0,                                  # no regularisation (not in the paper)
            early_stopping=False,                     # train for all the epochs ...
            tol=0, n_iter_no_change=epochs,           # ... without stopping before
            random_state=seed,                        # random starting weights, reproducible
        ),
    )
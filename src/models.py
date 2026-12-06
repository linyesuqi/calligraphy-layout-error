"""All the models in one place: get_model("name") returns a new, untrained model."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.sun2015 import make_net_g


def score_to_unit(score):
    """Score 0..100 -> value 0..1 (the scale of the probabilities of the 2015 paper)."""
    return score / 100


def unit_to_score(value):
    """Value 0..1 -> score 0..100."""
    return value * 100


class TabNetModel(BaseEstimator, RegressorMixin):
    """TabNet as in Yoshida et al. (IEICE 2025), Sect. 3.2 and 4.1.

    From the paper:
      N_d = 8, N_a = 16, N_steps = 3, batch size B = 16, gamma = 1.5, lambda_sparse = 1e-3,
      sparsemax masks, feature transformer with 2 shared + 2 step-specific blocks,
      batch normalisation of the input, MSE loss on the aesthetic score,
      self-supervised pre-training before the training,
      Adam with initial learning rate 0.02, multiplied by 0.1 after 10 epochs without
      a reduction of the loss.
    Not in the paper (library defaults of pytorch-tabnet): 100 epochs for the pre-training
    and for the training, 50% of the features hidden in the pre-training.
    The "loss" that controls the learning rate is the training loss: the paper mentions
    no validation set, so by default there is no early stopping.
    """

    def __init__(self, n_d=8, n_a=16, n_steps=3, gamma=1.5, lambda_sparse=1e-3,
                 lr=0.02, batch_size=16, max_epochs=100, pretrain=True, seed=config.SEED,
                 pretrain_epochs=100, pretraining_ratio=0.5, patience=10):
        """Stores the settings (the defaults are those of the paper); training happens in fit()."""
        self.n_d = n_d                      # size of the decision output d[i]
        self.n_a = n_a                      # size of the attention output a[i]
        self.n_steps = n_steps              # number of decision steps
        self.gamma = gamma                  # relaxation: how much a feature can be reused
        self.lambda_sparse = lambda_sparse  # weight of the sparsity term L_sparse
        self.lr = lr                        # initial learning rate of Adam
        self.batch_size = batch_size        # B
        self.max_epochs = max_epochs        # number of epochs of the training
        self.pretrain = pretrain            # self-supervised pre-training before the training
        self.seed = seed                    # random starting weights, reproducible
        # not in the paper (pytorch-tabnet defaults), used only to study their effect:
        self.pretrain_epochs = pretrain_epochs      # epochs of the pre-training
        self.pretraining_ratio = pretraining_ratio  # fraction of features hidden in the pre-training
        self.patience = patience                    # early stopping, only if fit() gets an eval_set

    def fit(self, X, y, eval_set=None):
        """eval_set = (X_eval, y_eval): optional. If given, training stops when the MAE on these
        images has not improved for 'patience' epochs, and the best epoch is kept (early stopping).
        Not in the paper: by default (eval_set=None) there is no early stopping."""
        # imported here, so the other models also work without torch installed
        import torch
        from pytorch_tabnet.pretraining import TabNetPretrainer
        from pytorch_tabnet.tab_model import TabNetRegressor

        X = np.asarray(X, dtype=np.float32)                  # TabNet wants numpy float32
        y = np.asarray(y, dtype=np.float32).reshape(-1, 1)   # and y as a column

        network = dict(n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps, gamma=self.gamma,
                       lambda_sparse=self.lambda_sparse, mask_type="sparsemax",
                       n_shared=2, n_independent=2,          # 2 shared + 2 step-specific FT blocks
                       optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=self.lr),
                       seed=self.seed, verbose=0)
        batches = dict(batch_size=self.batch_size, virtual_batch_size=self.batch_size)

        # 1) self-supervised pre-training: hide some features and learn to rebuild them
        pretrainer = None
        if self.pretrain:
            pretrainer = TabNetPretrainer(**network)
            pretrainer.fit(X, max_epochs=self.pretrain_epochs,
                           pretraining_ratio=self.pretraining_ratio, **batches)

        # 2) training to predict the score (MSE loss); learning rate x 0.1 after
        #    10 epochs without a reduction of the training loss.
        self.model_ = TabNetRegressor(**network)
        early_stopping = {}
        if eval_set is not None:
            X_eval = np.asarray(eval_set[0], dtype=np.float32)
            y_eval = np.asarray(eval_set[1], dtype=np.float32).reshape(-1, 1)
            early_stopping = dict(eval_set=[(X_eval, y_eval)], eval_name=["eval"],
                                  eval_metric=["mae"], patience=self.patience)
        self.model_.fit(X, y, from_unsupervised=pretrainer,
                        callbacks=[_reduce_lr_on_training_loss(factor=0.1, patience=10)],
                        max_epochs=self.max_epochs, **batches, **early_stopping)
        self.feature_importances_ = self.model_.feature_importances_   # global importance (AM layer)
        return self

    def predict(self, X):
        """Predicted scores (0..100) of the images in X."""
        return self.model_.predict(np.asarray(X, dtype=np.float32)).ravel()


def _reduce_lr_on_training_loss(factor, patience):
    """Callback for pytorch-tabnet: multiplies the learning rate by `factor` when the
    training loss has not decreased for 'patience' epochs (PyTorch's ReduceLROnPlateau)."""
    import torch
    from pytorch_tabnet.callbacks import Callback

    class ReduceLROnTrainingLoss(Callback):
        """Lowers the learning rate when the training loss stops decreasing."""
        def on_train_begin(self, logs=None):
            """Creates the PyTorch scheduler on TabNet's optimizer."""
            # self.trainer is the TabNet model; _optimizer is its Adam optimizer
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.trainer._optimizer, mode="min", factor=factor, patience=patience)

        def on_epoch_end(self, epoch, logs=None):
            """Gives the training loss of the epoch to the scheduler."""
            self.scheduler.step(logs["loss"])     # "loss" = training loss of this epoch

    return ReduceLROnTrainingLoss()


def get_model(name):
    """Returns a new, untrained model: "mean" (baseline), "ridge", "mlp_sun2015" or "tabnet"."""
    if name == "mean":
        # baseline: always predicts the average training score
        return DummyRegressor(strategy="mean")

    if name == "ridge":
        # linear regression with L2 regularisation (strength chosen by internal CV on the
        # training images): a simple, stable model for small datasets
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 30)))

    if name == "mlp_sun2015":
        # "MLP (Sun)" of Yoshida et al. (2025): a four-layer MLP, f1-f22 as input, MSE loss,
        # predicts the score directly. The network is the one of our reproduction of
        # Sun et al. (2015) (src/sun2015.py), with the settings chosen there with the paper's
        # criterion (best training error): lr = 0.2, momentum = 0.9, 20000 epochs.
        # The 2015 network outputs values in [0, 1] (probabilities): the score is divided by 100
        # before training and multiplied by 100 after the prediction (without this the network
        # does not learn: it predicts the same score for every image).
        return TransformedTargetRegressor(
            regressor=make_net_g(lr=0.2, momentum=0.9, epochs=20000, seed=config.SEED),
            func=score_to_unit,
            inverse_func=unit_to_score,
            check_inverse=False,
        )

    if name == "tabnet":
        # the model proposed by Yoshida et al. (2025), with the settings of the paper
        return TabNetModel()

    raise ValueError(f"Unknown model: {name}")


# Hyperparameter values to try with grid search (an empty grid = nothing to tune).
# The 2025 paper uses grid search for the comparative methods;
PARAM_GRIDS = {
    "mean": {},
    "ridge": {},                              # RidgeCV already chooses its regularisation
    "mlp_sun2015": {
        # the network size stays (20, 10) as in the paper: we tune only what the paper does not give
        "regressor__mlpregressor__learning_rate_init": [0.01, 0.05, 0.2],   # learning rate
        "regressor__mlpregressor__momentum": [0.5, 0.9],                    # momentum
        "regressor__mlpregressor__max_iter": [1000, 5000],                  # epochs
    },
    # TabNet: the 2025 paper fixes all its settings, so nothing is tuned for now
    "tabnet": {},
}
"""Data splitting, cross-validation and evaluation metrics."""
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, KFold, ParameterGrid, train_test_split

from src import config
from src.models import PARAM_GRIDS, get_model


def split_paper(X, y):
    """Split as in the 2025 paper: 90% training, 10% test (random)."""
    return train_test_split(X, y, test_size=0.1, random_state=config.SEED)


def mae(y_true, y_pred):
    """Mean Absolute Error: on average, how many points the model is off."""
    return np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)))


class PerCharacterKFold:
    """K-fold where every fold contains about 1/K of the images OF EACH CHARACTER.

    With 10 images per character and K = 10: in each fold, 1 image of every character
    is in the test set and the other 9 are in the training set.
    The images of each character are shuffled before being assigned to the folds,
    so a fold is not "all the 005.jpg images" (005 is often the calligrapher's image).
    """

    def __init__(self, n_splits=10, random_state=0):
        """n_splits = number of folds; random_state fixes how the images are shuffled."""
        self.n_splits = n_splits
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None):
        """Number of folds (needed by scikit-learn)."""
        return self.n_splits

    def split(self, X, y=None, groups=None):
        """Yields (training indices, test indices) for each fold; groups = the character of each image."""
        groups = np.asarray(groups)
        rng = np.random.default_rng(self.random_state)
        fold_of = np.empty(len(groups), dtype=int)
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)          # the images of this character
            idx = rng.permutation(idx)                 # shuffle them
            fold_of[idx] = np.arange(len(idx)) % self.n_splits   # image 1 -> fold 0, image 2 -> fold 1, ...
        for k in range(self.n_splits):
            yield np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)


def make_folds(split, n_folds):
    """split = "random"        : images mixed at random
               "per_character" : 1 image of each character in every fold"""
    if split == "random":
        return KFold(n_splits=n_folds, shuffle=True, random_state=config.SEED)
    if split == "per_character":
        return PerCharacterKFold(n_splits=n_folds, random_state=config.SEED)
    raise ValueError(f"Unknown split: {split}")


def fold_assignment(split, n_folds, X, y, groups):
    """For every image, the number of the fold (0 .. n_folds-1) in which it is a test image."""
    splitter = make_folds(split, n_folds)
    fold_of = np.empty(len(X), dtype=int)
    for k, (_, test_idx) in enumerate(splitter.split(X, y, groups if split != "random" else None)):
        fold_of[test_idx] = k
    return fold_of


def tune_on_validation(model_name, X_train, y_train, X_val, y_val, grid=None):
    """Hyperparameter tuning with a validation set: try every combination of PARAM_GRIDS[model_name],
    train on X_train, measure the MAE on X_val, and return the best combination."""
    if grid is None:
        grid = PARAM_GRIDS.get(model_name, {})
    best_params, best_mae = {}, np.inf
    for params in ParameterGrid(grid):                 # all the combinations (only {} if the grid is empty)
        model = clone(get_model(model_name)).set_params(**params)
        model.fit(X_train, y_train)
        val_mae = mae(y_val, model.predict(X_val))
        if val_mae < best_mae:
            best_params, best_mae = params, val_mae
    return best_params


def cross_validate(model_name, X, y, groups, split="random", n_folds=10, tuning="no_tuning",
                   n_inner=5, param_grid=None, model_params=None):
    """K-fold cross-validation: each fold is used once as the test set.

    groups: the character of each image (charName); used by the per-character splits.
    tuning: "no_tuning"       -> default hyperparameters; training / test = 90% / 10%
            "validation_set"  -> training / validation / test = 80% / 10% / 10%:
                                 in round k, fold k is the test set, fold k+1 the validation set,
                                 the other 8 folds the training set. The best combination on the
                                 validation set is then retrained on training + validation.
            "inner_cv"        -> the hyperparameters are chosen with a 5-fold CV inside the
                                 training part (nested CV: more stable, slower).
            In every case the test fold is never used to choose the hyperparameters.

    n_inner:    number of inner folds for "inner_cv" (default 5).
    param_grid: the grid to try; by default PARAM_GRIDS[model_name] from models.py.
    model_params: settings given to the model without tuning, e.g. {"seed": 1} (default: none).

    Returns the MAE of each fold and the hyperparameters chosen in each fold.
    """
    if tuning not in ("no_tuning", "validation_set", "inner_cv"):
        raise ValueError(f"Unknown tuning: {tuning}")
    groups = np.asarray(groups)
    use_groups = split != "random"                    # KFold does not use the characters
    fold_of = fold_assignment(split, n_folds, X, y, groups)
    fold_maes, chosen_params = [], []

    for k in range(n_folds):
        test_idx = np.flatnonzero(fold_of == k)
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        grid = param_grid if param_grid is not None else PARAM_GRIDS.get(model_name, {})

        if tuning == "validation_set" and grid:
            val_idx = np.flatnonzero(fold_of == (k + 1) % n_folds)    # the next fold = validation
            train_idx = np.flatnonzero((fold_of != k) & (fold_of != (k + 1) % n_folds))
            params = tune_on_validation(model_name, X.iloc[train_idx], y.iloc[train_idx],
                                        X.iloc[val_idx], y.iloc[val_idx], grid)
            # retrain the chosen model on training + validation (90%), then test
            trval_idx = np.flatnonzero(fold_of != k)
            model = clone(get_model(model_name)).set_params(**params)
            model.fit(X.iloc[trval_idx], y.iloc[trval_idx])
            chosen_params.append(params)

        elif tuning == "inner_cv" and grid:
            train_idx = np.flatnonzero(fold_of != k)
            inner = make_folds(split, n_inner)
            search = GridSearchCV(get_model(model_name), grid, cv=inner,
                                  scoring="neg_mean_absolute_error", n_jobs=-1)
            search.fit(X.iloc[train_idx], y.iloc[train_idx],
                       groups=groups[train_idx] if use_groups else None)
            model = search.best_estimator_            # already refitted on the whole training part
            chosen_params.append(search.best_params_)

        else:
            train_idx = np.flatnonzero(fold_of != k)
            model = get_model(model_name)
            if model_params:
                model.set_params(**model_params)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            chosen_params.append({})

        fold_maes.append(mae(y_test, model.predict(X_test)))

    return np.array(fold_maes), chosen_params
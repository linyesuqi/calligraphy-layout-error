"""Do the component layout features help the models of the papers?
Paired comparison, fold by fold, on THE SAME images and THE SAME 10 folds:

  A      = f1-f22                       (global features of Sun et al. 2015)
  A+err  = f1-f22 + lay_err             (+ LLC reconstruction error: our addition)
  B      = f1-f22 + lay_* (10 weights)  (+ component layout features of the 2015 paper)
  C      = B + lay_err

Models:
  mlp_sun2015 : the network of Sun et al. 2015 (src/models.py) with FIXED settings, the same
                for every feature set. We use the default settings of make_net_g
                (lr = 0.01, momentum = 0.9, 1000 epochs), fixed before this comparison:
                the settings of models.py (lr = 0.2, 20000 epochs) overfit badly
                (MAE about 27, worse than predicting the mean), and with a model that
                overfits a comparison of feature sets means nothing.
                3 seeds (the starting weights change the result), averaged.
  tabnet      : the model of Yoshida et al. 2025, with the settings of the paper (no tuning),
                averaged over several seeds because it changes a lot with the starting weights

Only the 79 multi-component characters (the images with layout features) are used, with the
per-character 10-fold CV of src/evaluate.py (1 image of every character in each fold).
For every set, the difference with A is computed fold by fold, with the same decision rule
as in the report: "helps" only if the mean difference is more than 2 standard errors below 0.

Run it from the main folder with:
  python run_layout.py original                     -> mlp_sun2015 (default)
  python run_layout.py original --models tabnet     -> TabNet (slow: use caffeinate -i)
  python run_layout.py paper --models mlp_sun2015 tabnet
  python run_layout.py original --norm              -> with the normalized error lay_errn
  python run_layout.py original --zscore            -> error standardized within each character
  python run_layout.py original --norm --pairs      -> + number of component pairs in every set
  python run_layout.py original --paper-nets        -> hidden layers (40, 20) for B and C, as Net_o
  python run_layout.py original --big-net           -> hidden layers (40, 20) for every set, A included
"""
import argparse
import os
import warnings

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.simplefilter("ignore")

import numpy as np
import pandas as pd

from src import config
from src.data import load_dataset
from src.evaluate import cross_validate

N_FOLDS = 10
# fixed settings given to the models (no tuning); prefix = parameter names inside models.py
FIXED_PARAMS = {
    "mlp_sun2015": {"regressor__mlpregressor__learning_rate_init": 0.01,
                    "regressor__mlpregressor__momentum": 0.9,
                    "regressor__mlpregressor__max_iter": 1000,
                    "regressor__mlpregressor__n_iter_no_change": 1000},
}
SPLIT = "per_character"
# model: (tuning, seeds, name of the seed parameter)
MODEL_SETTINGS = {
    "mlp_sun2015": ("no_tuning", [0, 1, 2], "regressor__mlpregressor__random_state"),
    "tabnet": ("no_tuning", [0, 1, 2], "seed"),
    "ridge": ("no_tuning", [None], None),            # quick check
}


def feature_sets(err_type="raw", pairs=False):
    """err_type: "raw" = lay_err, "norm" = lay_errn (divided by sqrt(length of V)),
                 "z" = lay_errz (standardized within each character).
    pairs=True: add the number of component pairs to EVERY set (also A), as a control for the
                complexity of the character: then C vs A shows what the layout adds beyond it."""
    g, lay = list(config.FEATURES_2015), config.FEATURES_LAYOUT
    err = [{"raw": config.FEATURE_LAYOUT_ERR, "norm": config.FEATURE_LAYOUT_ERRN,
            "z": config.FEATURE_LAYOUT_ERRZ}[err_type]]
    if pairs:
        g = g + [config.FEATURE_LAYOUT_PAIRS]
    return {"A": g, "A+err": g + err, "B": g + lay, "C": g + lay + err}


def fold_maes(model, X, y, groups, paper_nets=False, big_net=False):
    """paper_nets=True (only mlp_sun2015): hidden layers as in the paper for each input size,
    (20, 10) as Net_g for up to 23 inputs, (40, 20) as Net_o for the 32-33 hybrid inputs."""
    tuning, seeds, seed_param = MODEL_SETTINGS[model]
    runs = []
    for seed in seeds:
        params = dict(FIXED_PARAMS.get(model, {}))
        if big_net and model == "mlp_sun2015":
            params["regressor__mlpregressor__hidden_layer_sizes"] = (40, 20)
        elif paper_nets and model == "mlp_sun2015":
            params["regressor__mlpregressor__hidden_layer_sizes"] = (40, 20) if X.shape[1] >= 32 else (20, 10)
        if seed_param:
            params[seed_param] = seed
        maes, _ = cross_validate(model, X, y, groups, split=SPLIT, n_folds=N_FOLDS,
                                 tuning=tuning, model_params=params or None)
        runs.append(maes)
    return np.mean(runs, axis=0)                     # one MAE per fold, averaged over the seeds


def main():
    """Runs the paired comparison of the feature sets for the chosen version and options, and saves the results."""
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", nargs="?", default=None, help="original | paper | original_nonneg")
    ap.add_argument("--models", nargs="+", default=["mlp_sun2015"], choices=list(MODEL_SETTINGS))
    ap.add_argument("--norm", action="store_true",
                    help="use the normalized reconstruction error (lay_errn) instead of lay_err")
    ap.add_argument("--zscore", action="store_true",
                    help="use lay_err standardized within each character (lay_errz)")
    ap.add_argument("--pairs", action="store_true",
                    help="add the number of component pairs to every set (complexity control)")
    ap.add_argument("--paper-nets", action="store_true",
                    help="hidden layers as in the paper: (20, 10) up to 23 inputs, (40, 20) for 32-33")
    ap.add_argument("--big-net", action="store_true",
                    help="hidden layers (40, 20) for EVERY set, A included (control for --paper-nets)")
    args = ap.parse_args()
    err_type = "z" if args.zscore else "norm" if args.norm else "raw"
    layout_path = config.DATA / f"features_layout_{args.layout}.csv" if args.layout else None
    name = ((args.layout or "config") + {"raw": "", "norm": "_norm", "z": "_zscore"}[err_type]
            + ("_pairs" if args.pairs else "") + ("_papernets" if args.paper_nets else "")
            + ("_bignet" if args.big_net else ""))

    # the same images, in the same order, for every feature set (so the folds are identical)
    data = {s: load_dataset(cols, only_layout_images=True, layout_path=layout_path)
            for s, cols in feature_sets(err_type, args.pairs).items()}
    ref = data["A"][0]
    for s, (df, _, _) in data.items():
        assert (df["imageID"].values == ref["imageID"].values).all()
        assert (df["charName"].values == ref["charName"].values).all()
    print(f"{ref['charName'].nunique()} characters, {len(ref)} images | layout: {name} | "
          f"{N_FOLDS}-fold CV ({SPLIT})\n")

    summary, folds = [], []
    for model in args.models:
        print(f"=== {model} ===", flush=True)
        maes = {}
        for s, (df, X, y) in data.items():
            maes[s] = fold_maes(model, X, y, df["charName"], args.paper_nets, args.big_net)
            print(f"  {s:6s} MAE = {maes[s].mean():.2f}", flush=True)
        for s in feature_sets(err_type, args.pairs):
            diff = maes[s] - maes["A"]
            se = diff.std(ddof=1) / np.sqrt(N_FOLDS) if s != "A" else 0.0
            better = int((diff < 0).sum())
            if s == "A":
                verdict = "baseline"
            elif diff.mean() < -2 * se:
                verdict = "helps"
            elif diff.mean() > 2 * se:
                verdict = "hurts"
            else:
                verdict = "no clear difference"
            summary.append({"model": model, "features": s, "mae": round(maes[s].mean(), 2),
                            "diff_vs_A": round(diff.mean(), 2), "diff_se": round(se, 2),
                            "folds_better": better, "verdict": verdict})
            for k in range(N_FOLDS):
                folds.append({"model": model, "features": s, "fold": k + 1,
                              "mae": round(maes[s][k], 3)})
        print(pd.DataFrame([r for r in summary if r["model"] == model]).to_string(index=False))
        print()

    config.RESULTS.mkdir(exist_ok=True)
    tag = f"{name}_{'_'.join(args.models)}"
    pd.DataFrame(summary).to_csv(config.RESULTS / f"layout_compare_{tag}.csv", index=False)
    pd.DataFrame(folds).to_csv(config.RESULTS / f"layout_compare_{tag}_folds.csv", index=False)
    print(f"Saved: results/layout_compare_{tag}.csv (and _folds.csv)")


if __name__ == "__main__":
    main()

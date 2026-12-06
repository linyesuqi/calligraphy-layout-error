"""Do the 10 new features of the 2025 paper (f23-f32) really help? 22 vs 32 features,
compared fold by fold on the SAME 10 folds (paired comparison).
TabNet changes a lot with its random starting weights, so it is trained with several seeds and,
in every fold, the MAE is averaged over the seeds.
Run it from the main folder with:  python run_compare_features.py"""
import os
import warnings

os.environ["PYTHONWARNINGS"] = "ignore"   # hide technical warnings, also in parallel processes
warnings.simplefilter("ignore")

import numpy as np
import pandas as pd

from src import config
from src.data import load_dataset
from src.evaluate import cross_validate

SPLIT = "random"            # as in the 2025 paper
N_FOLDS = 10
# model: seeds to use (TabNet changes a lot with its starting weights)
MODELS = {
    "tabnet": [0, 1, 2],
}
SEED_PARAM = {"tabnet": "seed"}   # name of the seed in each model
FEATURE_SETS = {"22 features": config.FEATURES_2015, "32 features": config.FEATURES_2025}

# all 990 released images, duplicates included, as in the 2025 paper
data = {name: load_dataset(cols, exclude_duplicates=False) for name, cols in FEATURE_SETS.items()}
# the two datasets must contain the same images in the same order, so that the folds are the same
assert (data["22 features"][0]["imageID"].values == data["32 features"][0]["imageID"].values).all()
assert (data["22 features"][0]["charName"].values == data["32 features"][0]["charName"].values).all()

rows, summary = [], []
for model, seeds in MODELS.items():
    print(f"\n=== {model} ({len(seeds)} seed{'s' if len(seeds) > 1 else ''}) ===")
    fold_mae = {}
    for set_name, (df, X, y) in data.items():
        per_seed = []
        for seed in seeds:
            maes, _ = cross_validate(model, X, y, df["charName"], split=SPLIT, n_folds=N_FOLDS,
                                     model_params={SEED_PARAM[model]: seed})
            per_seed.append(maes)
            print(f"  {set_name}, seed {seed}: MAE = {maes.mean():.2f}")
        fold_mae[set_name] = np.mean(per_seed, axis=0)     # one value per fold, averaged over the seeds
    m22, m32 = fold_mae["22 features"], fold_mae["32 features"]

    # paired comparison: same folds, one difference per fold
    diff = m32 - m22
    se = diff.std(ddof=1) / np.sqrt(len(diff))
    better = int((diff < 0).sum())
    if diff.mean() < -2 * se:
        verdict = "the new features help"
    elif diff.mean() > 2 * se:
        verdict = "the new features hurt"
    else:
        verdict = "no clear difference"
    print(f"  22 features {m22.mean():.2f}   32 features {m32.mean():.2f}   "
          f"diff {diff.mean():+.2f} ± {se:.2f}   better in {better}/{N_FOLDS} folds -> {verdict}")

    summary.append({"model": model, "seeds": len(seeds), "mae_22": round(m22.mean(), 2),
                    "mae_32": round(m32.mean(), 2), "diff": round(diff.mean(), 2),
                    "diff_se": round(se, 2), "folds_better": better, "verdict": verdict})
    for k in range(N_FOLDS):
        rows.append({"model": model, "fold": k + 1, "mae_22": round(m22[k], 2),
                     "mae_32": round(m32[k], 2), "diff": round(diff[k], 2)})

print("\n=== Summary (negative difference = 32 features are better) ===")
print(pd.DataFrame(summary).to_string(index=False))
config.RESULTS.mkdir(exist_ok=True)
pd.DataFrame(summary).to_csv(config.RESULTS / "compare_22_vs_32_summary.csv", index=False)
pd.DataFrame(rows).to_csv(config.RESULTS / "compare_22_vs_32_folds.csv", index=False)
print(f"\nSaved: compare_22_vs_32_summary.csv and compare_22_vs_32_folds.csv in {config.RESULTS}")
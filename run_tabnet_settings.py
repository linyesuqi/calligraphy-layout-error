"""TabNet: do the settings NOT given in the paper explain why we do not get its MAE (12.58)?
Same random 891/99 split as the paper (one split, src/evaluate.py: split_paper); every setting is trained
with 3 seeds, because TabNet changes a lot with its random starting weights.
Run it from the main folder with:  python run_tabnet_settings.py"""
import warnings

warnings.simplefilter("ignore")   # technical messages of pytorch-tabnet, they do not change the results

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.data import load_dataset
from src.evaluate import mae, split_paper
from src.models import TabNetModel

SEEDS = [0, 1, 2]
PAPER_MAE = 12.58          # TabNet with 22 features, Table 1 of the 2025 paper

# name: (settings that change, which images control early stopping)
# "ours" = what we use now: 100 + 100 epochs, 50% hidden, no early stopping
SETTINGS = {
    "ours (paper + library defaults)": ({}, None),
    "50 epochs":                       (dict(max_epochs=50, pretrain_epochs=50), None),
    "200 epochs":                      (dict(max_epochs=200, pretrain_epochs=200), None),
    "300 epochs":                      (dict(max_epochs=300, pretrain_epochs=300), None),
    "20% hidden in pre-training":      (dict(pretraining_ratio=0.2), None),
    "80% hidden in pre-training":      (dict(pretraining_ratio=0.8), None),
    "no pre-training":                 (dict(pretrain=False), None),
    # early stopping on 10% of the TRAINING images: a correct procedure
    "early stopping on validation":    (dict(max_epochs=200), "validation"),
    # DIAGNOSTIC ONLY, NOT A VALID RESULT: the best epoch is chosen by looking at the TEST images.
    # It tells us how low the MAE can go if the test set is (also) used during training.
    "DIAGNOSTIC: early stop on test":  (dict(max_epochs=200), "test"),
}

df, X, y = load_dataset(exclude_duplicates=False)   # all 990 released images, as in the 2025 paper
X_train, X_test, y_train, y_test = split_paper(X, y)
print(f"training: {len(X_train)} images, test: {len(X_test)} images | paper: TabNet MAE {PAPER_MAE}\n")

rows = []
for name, (settings, monitor) in SETTINGS.items():
    maes = []
    for seed in SEEDS:
        model = TabNetModel(seed=seed, **settings)
        if monitor == "validation":
            # keep 10% of the training images apart to decide when to stop
            X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.1,
                                                        random_state=seed)
            model.fit(X_tr, y_tr, eval_set=(X_val, y_val))
        elif monitor == "test":
            model.fit(X_train, y_train, eval_set=(X_test, y_test))
        else:
            model.fit(X_train, y_train)
        maes.append(mae(y_test, model.predict(X_test)))
    maes = np.array(maes)
    print(f"{name:34s} MAE = {maes.mean():5.2f} ± {maes.std():4.2f}   seeds: {np.round(maes, 2)}")
    rows.append({"setting": name, "mae_mean": round(maes.mean(), 2), "mae_std": round(maes.std(), 2),
                 **{f"seed_{s}": round(m, 2) for s, m in zip(SEEDS, maes)}})
    config.RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(config.RESULTS / "tabnet_settings.csv", index=False)  # saved after every setting

print(f"\nSaved: {config.RESULTS / 'tabnet_settings.csv'}")
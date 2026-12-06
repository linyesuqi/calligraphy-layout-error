"""Reproduction of Sun et al., IJCAI 2015 (global features, network Net_g).

  1. trains Net_g (5 networks per setting) for every combination of learning rate, momentum
     and epochs, on the paper's split (odd images = training, even images = test);
  2. keeps the setting with the best error on the TRAINING images, as the paper does,
     and reports training and test error of the best network and of the average network;
  3. rebuilds Table 1 of the paper (character 触) next to the paper's values.

Saves sun2015_grid.csv, sun2015_summary.csv and sun2015_table1_*.csv in results/.
Run it from the main folder with:  python run_2015.py"""
import itertools
import warnings

import numpy as np
import pandas as pd

from src import config
from src.data import load_dataset
from src.evaluate import mae
from src.sun2015 import load_vote_proportions, make_net_g, probabilities_to_score, split_odd_even

warnings.filterwarnings("ignore")   # sklearn warns when it reaches max_iter

# settings
N_NETWORKS = 5        # the starting weights are random: we train 5 networks for each setting
CHAR = "GB381"        # the character 触 ("chu") of Figure 5 / Table 1 of the paper

# Settings the paper does not give. As in the paper, we keep the combination with the
# best results on the TRAINING set (the test set is never used to choose).
GRID = {
    "lr": [0.01, 0.05, 0.2],
    "momentum": [0.5, 0.9],
    "epochs": [1000, 5000, 20000],
}

# values printed in Table 1 of the paper (images a..e = training, f..j = test)
PAPER = pd.DataFrame({
    "image": ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"],
    "imageID": ["001.jpg", "003.jpg", "005.jpg", "007.jpg", "009.jpg",
                "002.jpg", "004.jpg", "006.jpg", "008.jpg", "010.jpg"],
    "paper_Sh": [43.75, 21.87, 95.45, 32.81, 45.31, 18.75, 31.25, 75.00, 17.18, 76.56],
    "paper_Sg": [45.93, 34.14, 100.66, 42.92, 46.73, 48.56, 56.96, 42.88, 43.85, 94.80],
    "paper_Eg": [2.18, 12.27, 5.21, 10.11, 1.42, 29.81, 25.71, 32.11, 26.66, 18.24],
})

# data
df, X, y = load_dataset(config.FEATURES_2015,   # Net_g of 2015: always the 22 global features
                        exclude_duplicates=False)  # all 990 released images, as in the paper
df = df.merge(load_vote_proportions(), on="charID", how="left")
features = list(X.columns)                       # f1 ... f22
targets = ["p_good", "p_medium", "p_bad"]        # what the network learns
train, test = split_odd_even(df)
is_test = df.index.isin(test.index).astype(bool)
print(f"{len(df)} images | training (odd images): {len(train)} | test (even images): {len(test)}")
print(f"human evaluators: mean error E_h on the test images = {df.loc[is_test, 'human_error'].mean():.2f}")
print(f"baseline (always the average training score): "
      f"{mae(test['score'], np.full(len(test), train['score'].mean())):.2f}")


def errors(scores):
    """Mean |S_g - S_h| on the training images and on the test images."""
    if not np.all(np.isfinite(scores)):          # the training exploded
        return np.inf, np.inf
    e = np.abs(scores - df["score"].values)
    return e[~is_test].mean(), e[is_test].mean()


# 1. try every combination of settings
rows, all_scores = [], {}
for lr, momentum, epochs in itertools.product(GRID["lr"], GRID["momentum"], GRID["epochs"]):
    scores = []
    for seed in range(N_NETWORKS):
        net = make_net_g(lr=lr, momentum=momentum, epochs=epochs, seed=seed)
        try:
            net.fit(train[features], train[targets])          # learns the 3 vote proportions
            scores.append(probabilities_to_score(net.predict(df[features])))
        except ValueError:                                   # lr too large: the training exploded
            scores.append(np.full(len(df), np.nan))
    all_scores[(lr, momentum, epochs)] = np.array(scores)
    err = [errors(s) for s in scores]
    rows.append({"lr": lr, "momentum": momentum, "epochs": epochs,
                 "train E_g": np.mean([e[0] for e in err]),
                 "test E_g (not used to choose)": np.mean([e[1] for e in err])})
    print(f"lr={lr:<5} momentum={momentum:<4} epochs={epochs:<6} "
          f"train E_g={rows[-1]['train E_g']:6.2f}   test E_g={rows[-1]['test E_g (not used to choose)']:6.2f}")

grid = pd.DataFrame(rows).sort_values("train E_g")
config.RESULTS.mkdir(exist_ok=True)
grid.to_csv(config.RESULTS / "sun2015_grid.csv", index=False)

# 2. the paper's choice: best results on the training set
best = grid.iloc[0]
key = (best["lr"], best["momentum"], int(best["epochs"]))
print(f"\nchosen on the training set: lr={key[0]}, momentum={key[1]}, epochs={key[2]}")
scores = all_scores[key]
best_net = int(np.argmin([errors(s)[0] for s in scores]))   # the paper keeps ONE network

summary = []
for label, s in [("best network on training", scores[best_net]),
                 ("average of the networks", scores.mean(axis=0))]:
    df["Sg"] = s
    df["Eg"] = (df["Sg"] - df["score"]).abs()
    tr_e, te_e = errors(s)
    summary.append({"prediction": label, "train E_g": round(tr_e, 2), "test E_g": round(te_e, 2),
                    "test E_g <= V_h": f"{(df.loc[is_test, 'Eg'] <= df.loc[is_test, 'human_Vh']).mean():.0%}"})

    # 3. Table 1 for 触
    c = df[df["charName"] == CHAR].merge(PAPER, on="imageID").sort_values("image")
    table = pd.DataFrame({
        "img": c["image"], "file": c["imageID"],
        "set": np.where(c["image"] <= "e", "train", "test"),
        "Sh paper": c["paper_Sh"], "Sh ours": c["score"].round(2),
        "Sg paper": c["paper_Sg"], "Sg ours": c["Sg"].round(2),
        "Eg paper": c["paper_Eg"], "Eg ours": c["Eg"].round(2),
    })
    tst = (c["image"] > "e").values
    print(f"\n=== {label} ===")
    print(f"whole set: training E_g = {tr_e:.2f}   test E_g = {te_e:.2f}")
    print(f"Table 1, character 触 ({CHAR}):")
    print(table.to_string(index=False))
    print(f"mean E_g  training a-e: paper {c.loc[~tst, 'paper_Eg'].mean():.2f}  ours {c.loc[~tst, 'Eg'].mean():.2f}"
          f"   |   test f-j: paper {c.loc[tst, 'paper_Eg'].mean():.2f}  ours {c.loc[tst, 'Eg'].mean():.2f}")
    tag = "best" if label.startswith("best") else "average"
    table.to_csv(config.RESULTS / f"sun2015_table1_{tag}.csv", index=False)

print("\n=== Summary ===")
print(pd.DataFrame(summary).to_string(index=False))
pd.DataFrame(summary).to_csv(config.RESULTS / "sun2015_summary.csv", index=False)
print(f"\nSaved in {config.RESULTS}")
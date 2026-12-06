"""Load the data and build X (features) and y (scores)."""
import pandas as pd

from src import config


def load_scores():
    """Read the human aesthetic scores: one row per image.
    Columns: charName, imageID, charID, score, sigma."""
    scores = pd.read_csv(config.SCORES_FILE, sep="\t")
    return scores.rename(columns={"average score": "score"})


def load_features(path=None):  #config.FEATURES_MATLAB
    """Read the feature CSV produced by MATLAB."""
    return pd.read_csv(path or config.FEATURES_FILE) #path


def load_layout(path=None):
    """Read the component layout features (lay_*) produced by batch.py.
    The variant with non-negative LLC weights names its columns laynn_*: they are renamed
    lay_* so that the experiments use them in the same way."""
    df = pd.read_csv(path or config.FEATURES_LAYOUT_FILE).drop(columns=["character"], errors="ignore")
    df = df.rename(columns=lambda c: "lay_" + c[len("laynn_"):] if c.startswith("laynn_") else c)
    # drop the duplicated images (config.EXCLUDED_IMAGES) BEFORE computing lay_errz, so that the
    # mean and standard deviation of each character use only the images of the experiments
    excluded = set(config.EXCLUDED_IMAGES)
    df = df[[(c, i) not in excluded for c, i in zip(df["charName"], df["imageID"])]].copy()
    if "lay_errn" in df.columns:
        # controls for the complexity of the character (used by run_layout.py --pairs / --zscore):
        #  lay_pairs = number of component pairs (length of V = 6 * pairs = (err / errn)^2)
        #  lay_errz  = lay_err standardized WITHIN each character (mean 0, std 1 over its images):
        #              only "better or worse than the other handwritings of the same character" remains
        #              (it uses only the features of the images, never their scores)
        df["lay_pairs"] = ((df["lay_err"] / df["lay_errn"]) ** 2 / 6).round()
        g = df.groupby("charName")["lay_err"]
        df["lay_errz"] = ((df["lay_err"] - g.transform("mean")) / g.transform("std")).fillna(0)
    return df


def load_dataset(feature_cols=None, only_layout_images=False, layout_path=None, exclude_duplicates=True):
    """Merge features and scores, and return (df, X, y).
    feature_cols: the features to use; by default config.FEATURE_COLS (22 or 32 features).
    only_layout_images: keep only the images that have the layout features (the multi-component
        characters already decomposed), even if feature_cols has no lay_* column. Use it to compare
        models with and without the layout features on THE SAME images.
    layout_path: which layout CSV to use; by default config.FEATURES_LAYOUT_FILE.
    exclude_duplicates: drop the duplicated images of config.EXCLUDED_IMAGES (default). The
        reproductions of the two papers (run_2015.py, run_compare_features.py,
        run_tabnet_settings.py) set it to False, to use all 990 released images as the papers do."""
    if feature_cols is None:
        feature_cols = config.FEATURE_COLS
    scores = load_scores()
    features = load_features()

    # the 10 features of 2025 are in a separate file: add them only when they are needed
    if any(col in config.FEATURES_NEW for col in feature_cols):
        new = pd.read_csv(config.FEATURES_2025_FILE).drop(columns=["error"])
        features = features.merge(new, on=["charName", "imageID"])

    # the layout features (lay_*) are in a separate file: add them when needed.
    # inner merge: only the images of the characters already decomposed remain
    if only_layout_images or any(str(col).startswith("lay_") for col in feature_cols):
        features = features.merge(load_layout(layout_path), on=["charName", "imageID"])

    # merge: put each image's features and its score on the same row
    df = features.merge(scores, on=["charName", "imageID"])

    # drop the images listed in config.EXCLUDED_IMAGES (e.g. the duplicate of GB104)
    excluded = set(config.EXCLUDED_IMAGES) if exclude_duplicates else set()
    keep = [(c, i) not in excluded for c, i in zip(df["charName"], df["imageID"])]
    if not all(keep):
        print(f"Excluded {len(keep) - sum(keep)} images (config.EXCLUDED_IMAGES)")
    df = df[keep]

    # drop the images with missing features
    n_before = len(df)
    df = df.dropna(subset=feature_cols)
    print(f"Removed {n_before - len(df)} images with missing features")

    # X = input matrix (images x features), y = target scores
    X = df[feature_cols]
    y = df["score"]
    return df, X, y
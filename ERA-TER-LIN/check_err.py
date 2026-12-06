"""Quick checks on the LLC reconstruction error (lay_err) and its normalized version (lay_errn).

  1. Does the error depend on how complex the character is?
     correlation, over all images, between the error and the number of component pairs
     (lay_err should grow with the number of pairs; lay_errn much less)
  2. Which direction does the error go with the human score?
     Spearman correlation between the error and the score WITHIN each character
     (10 handwritings of the same character: same vector length, so here the two errors
     give exactly the same result), then averaged over the characters

Run it from the main folder with:
  python check_err.py original          (or paper, original_nonneg)
"""
import argparse

import numpy as np
from scipy.stats import spearmanr, wilcoxon

from src import config
from src.data import load_dataset


def main():
    """Prints the two checks of the docstring above for one version of the layout features."""
    ap = argparse.ArgumentParser()
    ap.add_argument("layout", nargs="?", default="original", help="original | paper | original_nonneg")
    args = ap.parse_args()
    cols = [config.FEATURE_LAYOUT_ERR, config.FEATURE_LAYOUT_ERRN]
    df, _, _ = load_dataset(cols, only_layout_images=True,
                            layout_path=config.DATA / f"features_layout_{args.layout}.csv")
    err, errn = df[cols[0]], df[cols[1]]
    pairs = (err / errn) ** 2 / 6            # length of V = 6 * pairs = (err / errn)^2
    print(f"{df['charName'].nunique()} characters, {len(df)} images | layout: {args.layout}\n")

    print("1) Error vs number of component pairs (Spearman, all images)")
    for name, e in (("lay_err ", err), ("lay_errn", errn)):
        rho, p = spearmanr(e, pairs)
        print(f"   {name}: rho = {rho:+.2f}  (p = {p:.1g})")

    print("\n2) Error vs human score, within each character (Spearman)")
    rhos = []
    for _, g in df.groupby("charName"):
        if g[cols[0]].nunique() > 1 and g["score"].nunique() > 1:
            rhos.append(spearmanr(g[cols[0]], g["score"])[0])
    rhos = np.array(rhos)
    print(f"   characters: {len(rhos)}")
    print(f"   mean rho = {rhos.mean():+.2f}, median = {np.median(rhos):+.2f}")
    print(f"   negative in {int((rhos < 0).sum())} of {len(rhos)} characters")
    print(f"   Wilcoxon test (median rho = 0): p = {wilcoxon(rhos).pvalue:.1g}")
    print("   (negative rho = smaller error goes with a higher score)")


if __name__ == "__main__":
    main()
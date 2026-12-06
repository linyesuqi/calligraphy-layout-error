"""
Component layout features f23-f32 (Sun et al., IJCAI 2015, Sec. 2.2) for one character.

  1. V  = vector of length 6*C(n,2) of each handwritten sample (CHAED radical folder)
  2. B  = the same vector for each font (template folder, from segment_tool.py)
  3. approximated LLC (Wang et al. 2010, Eq. 7): V ≈ combination of the k nearest fonts,
     weights summing to 1  ->  the weights (0 for the fonts not chosen) are f23-f32.

Usage:
  python layout_features.py --radical path/to/GB2/Radical --templates templates/GB2 --out f_GB2.csv
"""
import argparse
import csv
import os

import numpy as np

from component_features import sample_features
from segment_tool import FONTS


def llc_coefficients(V, B, k=5, reg=1e-4):
    """V: (d,) handwritten vector; B: (n_fonts, d). Returns n_fonts weights."""
    k = min(k, len(B))
    dist = np.linalg.norm(B - V, axis=1)
    nn = np.argsort(dist)[:k]                    # the k nearest fonts
    Z = B[nn] - V
    C = Z @ Z.T
    C += reg * np.trace(C) * np.eye(k)           # regularisation (as in the code of Wang et al.)
    w = np.linalg.solve(C, np.ones(k))
    w /= w.sum()                                 # constraint: sum = 1
    c = np.zeros(len(B))
    c[nn] = w
    return c, np.linalg.norm(V - c @ B)          # weights + reconstruction error


def llc_nonneg(V, B, k=5, big=1e3):
    """Variant: LLC with NON-negative weights (c >= 0, sum = 1), i.e. true proportions of style.
    Solved with NNLS, adding the sum constraint as an extra row with a large weight."""
    from scipy.optimize import nnls
    k = min(k, len(B))
    nn = np.argsort(np.linalg.norm(B - V, axis=1))[:k]
    A = np.vstack([B[nn].T, big * np.ones(k)])
    b = np.concatenate([V, [big]])
    w, _ = nnls(A, b)
    w = w / w.sum() if w.sum() > 0 else np.full(k, 1 / k)
    c = np.zeros(len(B))
    c[nn] = w
    return c, np.linalg.norm(V - c @ B)


def compute(radical_dir, templates_dir, k=5, mode="paper", llc="standard"):
    """Returns (font_names, rows) with rows = [sample_id, weights..., error, normalized error].
    normalized error = error / sqrt(length of V): the root-mean-square error per measure, so that
    characters with many components (long vectors) are comparable with simple ones."""
    fonts = [n for n in FONTS if os.path.exists(os.path.join(templates_dir, f"{n}_cut.txt"))]
    B = np.array([sample_features(templates_dir, n, mode)[0] for n in fonts])
    ids = sorted(f[:-8] for f in os.listdir(radical_dir) if f.endswith("_cut.txt"))
    rows = []
    for sid in ids:
        V = sample_features(radical_dir, sid, mode)[0]
        c, err = (llc_nonneg if llc == "nonneg" else llc_coefficients)(V, B, k)
        rows.append([sid] + list(c) + [err, err / np.sqrt(len(V))])
    return fonts, rows


def main():
    """Computes the layout features of a single character and writes them to a CSV."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--radical", required=True)
    ap.add_argument("--templates", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", choices=["paper", "original"], default="original")
    args = ap.parse_args()

    fonts = [n for n in FONTS if os.path.exists(os.path.join(args.templates, f"{n}_cut.txt"))]
    missing = [n for n in FONTS if n not in fonts]
    if missing:
        print(f"Warning: missing templates for {missing}")
    B = np.array([sample_features(args.templates, n, args.mode)[0] for n in fonts])

    ids = sorted(f[:-8] for f in os.listdir(args.radical) if f.endswith("_cut.txt"))
    with open(args.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["imageID"] + [f"lay_{n}" for n in fonts] + ["lay_err", "lay_errn"])
        for sid in ids:
            V = sample_features(args.radical, sid, args.mode)[0]
            c, err = llc_coefficients(V, B, args.k)
            wr.writerow([f"{sid}.jpg"] + [f"{v:.6f}" for v in c]
                        + [f"{err:.6f}", f"{err / np.sqrt(len(V)):.6f}"])
    print(f"Saved {args.out}: {len(ids)} samples x {len(fonts)} fonts")


if __name__ == "__main__":
    main()
"""
Runs the click tool on several CHAED characters, one after the other, and
computes the layout features f23-f32 of all of them in a single CSV.

CHAED folders are named GB<n>: n is the position of the character in the
GB2312 table (GB2 = 阿, GB138 = 碧, ...), so the character is read from the name.
Characters with a single component are skipped (they have no layout features).

Usage:
  python batch.py --chaed path/to/CHAED                    # all characters
  python batch.py --chaed path/to/CHAED --only GB2 GB8     # only some
  python batch.py --chaed path/to/CHAED --limit 15         # the first 15 (pilot)
  python batch.py --chaed path/to/CHAED --features-only    # only the CSV, no clicks
  ... --mode original   (default) component measures as in the original MATLAB code
  ... --mode paper      component measures as in the formulas of the paper
  ... --llc nonneg      variant: LLC with weights >= 0 (columns laynn_*)

In the window: q = quit (the work done is saved; running again resumes from there).
"""
import argparse
import csv
import os
import re

import matplotlib
import matplotlib.pyplot as plt

import layout_features as lf
import segment_tool as st


def gb_char(n):
    """GB<n> folder number -> character (GB2312 table, level 1)."""
    r, c = divmod(n - 1, 94)
    return bytes([0xB0 + r, 0xA1 + c]).decode("gb2312")


def find_radical(folder):
    """Returns the Radical subfolder of a CHAED character folder (any capitalisation), or None."""
    for name in os.listdir(folder):
        if name.lower() == "radical" and os.path.isdir(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return None


def n_components(radical_dir):
    """Number of components of the character, read from the first _cut.txt file (0 if none)."""
    txts = [f for f in os.listdir(radical_dir) if f.endswith("_cut.txt")]
    if not txts:
        return 0
    return len(st.read_boxes(os.path.join(radical_dir, txts[0])))


def main():
    """Decomposes the fonts of every multi-component character (step 1), then writes the layout CSV (step 2)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--chaed", required=True, help="main CHAED folder (containing GB2, GB8, ...)")
    ap.add_argument("--templates", default="templates", help="where to save the decomposed fonts")
    ap.add_argument("--only", nargs="*", help="only these folders, e.g. GB2 GB138")
    ap.add_argument("--limit", type=int, help="only the first N multi-component characters")
    ap.add_argument("--features-only", action="store_true", help="do not open the tool, only compute features")
    ap.add_argument("--out", default=None, help="output CSV name (default depends on --mode)")
    ap.add_argument("--llc", choices=["standard", "nonneg"], default="standard",
                    help="standard = paper LLC (weights may be negative); nonneg = weights >= 0")
    ap.add_argument("--mode", choices=["paper", "original"], default="original",
                    help="original = as in fig_component.m by Sun et al. (default); paper = formulas of the paper")
    args = ap.parse_args()

    for key in ("keymap.save", "keymap.quit", "keymap.home", "keymap.back",
                "keymap.forward", "keymap.pan", "keymap.zoom", "keymap.yscale",
                "keymap.xscale", "keymap.grid", "keymap.fullscreen"):
        matplotlib.rcParams[key] = []

    folders = sorted((d for d in os.listdir(args.chaed) if re.fullmatch(r"GB\d+", d)),
                     key=lambda d: int(d[2:]))
    if args.only:
        folders = [d for d in folders if d in args.only]

    todo = []
    for d in folders:
        rad = find_radical(os.path.join(args.chaed, d))
        if rad is None:
            continue
        n = n_components(rad)
        if n < 2:
            continue
        todo.append((d, gb_char(int(d[2:])), rad, n))
    if args.limit:
        todo = todo[:args.limit]
    print(f"Multi-component characters: {len(todo)} -> " + " ".join(c for _, c, _, _ in todo))

    # 1) decomposition of the fonts, character by character
    if not args.features_only:
        for i, (d, ch, rad, n) in enumerate(todo, 1):
            out = os.path.join(args.templates, d)
            fonts_todo = [(name, f) for name, f in st.FONTS.items()
                          if not os.path.exists(os.path.join(out, f"{name}_cut.txt"))]
            if not fonts_todo:
                continue
            print(f"\n[{i}/{len(todo)}] {d} = {ch}: {n} components, fonts to do: {len(fonts_todo)}")
            ref_img, ref_centers, _ = st.chaed_reference(rad)
            session = st.Session(ch, ref_img, ref_centers, n, out, fonts_todo,
                                 st.reference_layout(rad))
            plt.show()
            if session.quit:
                print("Quit: work done so far is saved, run again to continue.")
                break

    # 2) features f23-f32 of all completed characters
    rows, header = [], None
    for d, ch, rad, n in todo:
        tpl = os.path.join(args.templates, d)
        missing = [f for f in st.FONTS if not os.path.exists(os.path.join(tpl, f"{f}_cut.txt"))]
        if missing:
            print(f"{d} ({ch}): {len(missing)} fonts missing, skipped in the CSV")
            continue
        fonts, char_rows = lf.compute(rad, tpl, mode=args.mode, llc=args.llc)
        # names "lay_*", so as not to confuse them with f23-f32 of Yoshida et al. (2025)
        p = "lay_" if args.llc == "standard" else "laynn_"
        header = ["charName", "character", "imageID"] + [f"{p}{f}" for f in fonts] + [f"{p}err", f"{p}errn"]
        for r in char_rows:
            rows.append([d, ch, f"{r[0]}.jpg"] + [f"{v:.6f}" for v in r[1:]])
    if args.out is None:
        os.makedirs("data", exist_ok=True)
        suffix = "" if args.llc == "standard" else "_nonneg"
        args.out = os.path.join("data", f"features_layout_{args.mode}{suffix}.csv")
    if rows:
        with open(args.out, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)
        print(f"\nSaved {args.out}: {len(rows)} samples")


if __name__ == "__main__":
    main()
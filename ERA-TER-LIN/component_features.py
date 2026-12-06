"""
Component layout measures (Sun et al., IJCAI 2015, Sec. 2.2) from the
`Radical` folder of a CHAED character.

Data format (checked on samples 001-010):
  - XXX_k_cut.bmp : cropped image of component k of sample XXX
  - XXX_cut.txt   : 2 lines per component -> "x_min y_min" and "x_max y_max"
                    (coordinates in the original image, ends included,
                     width = x_max - x_min + 1)

For every pair of components (a, b) it computes 6 values:
  D_max, D_min, D_mean : max/min/mean distance between the contour points of
                         the two components, divided by the diagonal of the
                         bounding box of the character
  L_h, L_v             : horizontal/vertical overlap (formulas of the paper)
  L_a                  : intersection area / union area of the bounding boxes
Length of the vector: 6 * C(n, 2)  (n = number of components).

Usage:
  python component_features.py <radical_folder> [--save-recon output_folder]
"""
import argparse
import glob
import itertools
import os
import re

import cv2
import numpy as np
from scipy.spatial.distance import cdist


def read_boxes(txt_path):
    """Reads the file XXX_cut.txt and returns a list of boxes (x_min, y_min, x_max, y_max)."""
    nums = [int(v) for v in open(txt_path).read().split()]
    pts = np.array(nums).reshape(-1, 2)
    return [tuple(pts[i]) + tuple(pts[i + 1]) for i in range(0, len(pts), 2)]


IMG_EXTS = (".bmp", ".BMP", ".png", ".PNG", ".jpg", ".JPG", ".jpeg")


def component_path(folder, sample_id, k):
    """Finds XXX_k_cut with any extension (.bmp in CHAED, .png/.jpg elsewhere)."""
    for ext in IMG_EXTS:
        p = os.path.join(folder, f"{sample_id}_{k}_cut{ext}")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Cannot find {sample_id}_{k}_cut.* in {folder}")


def load_component(img_path, thr=128):
    """Component image -> binary mask (True = ink)."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Cannot read {img_path} (file missing or not downloaded?)")
    return img < thr


def load_sample(radical_dir, sample_id, verbose=True, refine=True):
    """Reads the components of a sample with their position in the original image.

    Returns a list of (box, mask) with box = (x_min, y_min, x_max, y_max) consistent
    with the size of the component image. Handles the faulty cases of CHAED:
      - coordinates swapped in the .txt (y, x instead of x, y);
      - box of a different size than the image (right/bottom edge cut short in
        the .txt): the top-left corner and the size of the image are kept;
      - wrong corner: checked on the original image (template matching).
    """
    boxes = read_boxes(os.path.join(radical_dir, f"{sample_id}_cut.txt"))
    # original image of the character (in the folder above Radical), if it exists
    original = None
    for ext in (".jpg", ".JPG", ".png", ".bmp"):
        p = os.path.join(os.path.dirname(os.path.abspath(radical_dir)), f"{sample_id}{ext}")
        if os.path.exists(p):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            original = img < 128 if img is not None else None
            break
    out = []
    for k, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        mask = load_component(component_path(radical_dir, sample_id, k))
        h, w = mask.shape
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if (bw, bh) != (w, h):
            if (bh, bw) == (w, h):                       # coordinates swapped
                x0, y0 = y0, x0
                if verbose:
                    print(f"  note: {sample_id}_{k}: x/y coordinates swapped in the .txt, fixed")
            # otherwise: the .txt often has the right/bottom edge cut short; the
            # top-left corner is right and the true size is that of the image
        if refine and original is not None:          # check the position on the original image
            x0, y0 = refine_position(original, mask, x0, y0, radical_dir, sample_id, k, verbose)
        out.append(((x0, y0, x0 + w - 1, y0 + h - 1), mask))
    return out


def refine_position(original, mask, x0, y0, radical_dir, sample_id, k, verbose, search=20):
    """Looks for the component in the original image near the position of the .txt
    (±search pixels) and, if it finds it elsewhere, corrects the position."""
    H, W = original.shape
    h, w = mask.shape
    ox0, oy0 = max(0, x0 - 1 - search), max(0, y0 - 1 - search)
    ox1, oy1 = min(W, x0 - 1 + w + search), min(H, y0 - 1 + h + search)
    window = original[oy0:oy1, ox0:ox1]
    if window.shape[0] < h or window.shape[1] < w:
        return x0, y0
    res = cv2.matchTemplate(window.astype(np.float32), mask.astype(np.float32), cv2.TM_CCORR_NORMED)
    _, best, _, (bx, by) = cv2.minMaxLoc(res)
    nx, ny = ox0 + bx + 1, oy0 + by + 1
    if (nx, ny) != (x0, y0) and best > 0.8:
        if verbose:
            print(f"  note: {sample_id}_{k}: position corrected from ({x0},{y0}) to ({nx},{ny})")
        return nx, ny
    return x0, y0


def contour_points(mask, offset):
    """Contour points of the component, in original-image coordinates."""
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(float)
    return pts + np.array(offset, dtype=float)


def box_stats(box):
    """Centre (x, y), width and height of a box (x_min, y_min, x_max, y_max), ends included."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0 + 1, y1 - y0 + 1
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0, w, h


def box_intersection(b1, b2):
    """Area of the intersection of two boxes (0 if they do not overlap)."""
    w = min(b1[2], b2[2]) - max(b1[0], b2[0]) + 1
    h = min(b1[3], b2[3]) - max(b1[1], b2[1]) + 1
    return max(w, 0) * max(h, 0)


def intersect_area_original(startm, endm, startn, endn):
    """Faithful port of IntersectArea.m (including its original behaviour: the
    overlap is counted only if the starting corner of one box lies strictly
    inside the other; otherwise 0)."""
    if startn[0] < startm[0] < endn[0] and startn[1] < startm[1] < endn[1]:
        s = startm
    elif startm[0] < startn[0] < endm[0] and startm[1] < startn[1] < endm[1]:
        s = startn
    else:
        return 0.0
    eh, ew = min(endm[0], endn[0]), min(endm[1], endn[1])
    return float((eh - s[0]) * (ew - s[1]))


def sample_features_original(radical_dir, sample_id):
    """Port of fig_component.m (original code of Sun et al.).

    Differences from the description in the paper:
      - points of the components = Canny edges of the component image;
      - diagonal = that of the box enclosing the TWO components of the pair;
      - Bbw, Bvh in absolute value, with the centre = start + round(dim/2) - 1;
      - overlap computed with the original IntersectArea.m.
    The position is the top-left corner of the .txt (as in the original code).
    """
    comps = load_sample(radical_dir, sample_id, verbose=False, refine=False)
    data = []
    for (x0, y0, _, _), mask in comps:
        h, w = mask.shape
        img = np.where(mask, 0, 255).astype(np.uint8)
        edges = cv2.Canny(img, 100, 200)
        ys, xs = np.nonzero(edges)
        if len(ys) == 0:                                   # tiny component: use its pixels
            ys, xs = np.nonzero(mask)
        start = np.array([y0, x0])                         # (row, column), 1-indexed
        data.append({
            "pts": np.stack([ys + y0, xs + x0], axis=1).astype(float),
            "start": start,
            "end": start + [h - 1, w - 1],
            "grav": start + [round(h / 2) - 1, round(w / 2) - 1],
            "h": h, "w": w,
        })
    feats, names = [], []
    for i, j in itertools.combinations(range(len(data)), 2):
        a, b = data[i], data[j]
        d = cdist(a["pts"], b["pts"])
        mn = np.minimum(a["start"], b["start"])
        mx = np.maximum(a["end"], b["end"])
        diag = np.hypot(*(mx - mn))
        bbw = abs(a["grav"][1] - b["grav"][1]) / (a["w"] + b["w"])
        bvh = abs(a["grav"][0] - b["grav"][0]) / (a["h"] + b["h"])
        inter = intersect_area_original(a["start"], a["end"], b["start"], b["end"])
        bp = inter / (a["w"] * a["h"] + b["w"] * b["h"] - inter)
        feats += [d.max() / diag, d.min() / diag, d.mean() / diag, bbw, bvh, bp]
        names += [f"{n}({i+1},{j+1})" for n in ["Dmax", "Dmin", "Dmean", "Lh", "Lv", "La"]]
    return np.array(feats), names


def sample_features(radical_dir, sample_id, mode="paper"):
    """mode = "paper" (paper formulas) or "original" (as in fig_component.m)."""
    if mode == "original":
        f, names = sample_features_original(radical_dir, sample_id)
        return f, names, None, None
    return sample_features_paper(radical_dir, sample_id)


def sample_features_paper(radical_dir, sample_id):
    """The 6 measures of every pair of components, with the formulas of the paper.
    Returns (vector, names, components, character box); the last two are used by reconstruct()."""
    comps = []
    for box, mask in load_sample(radical_dir, sample_id):
        # x_min, y_min are 1-indexed -> 0-indexed offset
        comps.append({"box": box, "mask": mask,
                      "contour": contour_points(mask, (box[0] - 1, box[1] - 1))})
    boxes = [c["box"] for c in comps]

    # minimum bounding box of the whole character = union of the component boxes
    X0 = min(b[0] for b in boxes); Y0 = min(b[1] for b in boxes)
    X1 = max(b[2] for b in boxes); Y1 = max(b[3] for b in boxes)
    diag = np.hypot(X1 - X0 + 1, Y1 - Y0 + 1)

    feats, names = [], []
    for i, j in itertools.combinations(range(len(comps)), 2):
        a, b = comps[i], comps[j]
        d = cdist(a["contour"], b["contour"])
        xa, ya, wa, ha = box_stats(a["box"])
        xb, yb, wb, hb = box_stats(b["box"])
        inter = box_intersection(a["box"], b["box"])
        union = wa * ha + wb * hb - inter
        vals = [d.max() / diag, d.min() / diag, d.mean() / diag,
                (xa - xb) / (wa + wb),   # L_h (formula of the paper)
                (ya - yb) / (ha + hb),   # L_v
                inter / union]           # L_a
        feats += vals
        names += [f"{n}({i+1},{j+1})" for n in
                  ["Dmax", "Dmin", "Dmean", "Lh", "Lv", "La"]]
    return np.array(feats), names, comps, (X0, Y0, X1, Y1)


def reconstruct(comps, char_box):
    """Rebuilds the character by placing each component at its position (for checking)."""
    X0, Y0, X1, Y1 = char_box
    canvas = np.full((Y1 + 2, X1 + 2, 3), 255, np.uint8)
    colors = [(200, 60, 60), (60, 140, 60), (60, 60, 200), (180, 120, 0), (120, 0, 160)]
    for k, c in enumerate(comps):
        x0, y0 = c["box"][0] - 1, c["box"][1] - 1
        h, w = c["mask"].shape
        region = canvas[y0:y0 + h, x0:x0 + w]
        region[c["mask"]] = colors[k % len(colors)]
        cv2.rectangle(canvas, (x0, y0), (x0 + w - 1, y0 + h - 1), colors[k % len(colors)], 1)
    return canvas


def main():
    """Prints the layout vector of every sample of a Radical folder (and optionally saves reconstructions)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("radical_dir")
    ap.add_argument("--save-recon", default=None)
    args = ap.parse_args()

    ids = sorted({re.match(r"(\d+)_cut\.txt", os.path.basename(p)).group(1)
                  for p in glob.glob(os.path.join(args.radical_dir, "*_cut.txt"))})
    if args.save_recon:
        os.makedirs(args.save_recon, exist_ok=True)

    rows = []
    for sid in ids:
        f, names, comps, cbox = sample_features(args.radical_dir, sid)
        rows.append(f)
        if args.save_recon:
            cv2.imwrite(os.path.join(args.save_recon, f"{sid}_recon.png"),
                        reconstruct(comps, cbox))

    np.set_printoptions(precision=3, suppress=True, linewidth=200)
    print("sample;" + ";".join(names))
    for sid, f in zip(ids, rows):
        print(sid + ";" + ";".join(f"{v:.4f}" for v in f))


if __name__ == "__main__":
    main()
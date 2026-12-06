"""
Click tool to split the characters of the 10 reference fonts into the same
components as in CHAED (semi-automatic method, as in Sun et al. 2015).

For each font:
  - on the left, a handwritten CHAED sample with its components coloured and
    numbered: this is the order to follow (1, 2, 3, ...);
  - on the right, the character in the font: click inside each component.

For each font the program first tries an AUTOMATIC PROPOSAL (it works when
the components are not touching in the font): if it is right press y,
otherwise r and click. If the components touch, no proposal is shown and
you start directly from the clicks.

Commands (with the mouse over the window):
  left click      adds a point to the current component
  space (or n)    moves to the next component
  1, 2, 3, ...    selects a component directly (to add clicks to an
                  earlier component after seeing the result)
  u               undoes the last click
  enter (or c)    computes the split and shows it in colour
  y               confirms and saves, then moves to the next font
  r               discards the proposal / restarts the clicks
  s               skips this font (it is not saved)
  q               quits (the fonts already saved are kept)

If a component is made of several separate pieces (e.g. Shoujinshu), click on
each piece before pressing space. Pieces without clicks stay grey, and the
program does not let you save until they are assigned.

Usage:
  python segment_tool.py --char 阿 --radical path/to/GB2/Radical --out templates/GB2
  (add --redo to redo the fonts already saved)
"""
import argparse
import os

import cv2
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.segmentation import watershed

from component_features import load_sample, read_boxes   # read_boxes is also used by batch.py

# Folder of the font files (not included: see README): change it here if needed
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")

# style -> (file name, face index inside the .ttc)
FONTS = {
    "Song":       ("FZSSJW.TTF", 0),
    "Kai":        ("FZKTJW.TTF", 0),
    "Hei":        ("STHeiti Medium.ttc", 1),   # Heiti SC Medium
    "Li":         ("FZLSJW.TTF", 0),
    "Fangsong":   ("STFANGSO.ttf", 0),
    "Shoujinshu": ("FZSJSJW.TTF", 0),
    "Weibei":     ("WeibeiSC-Bold.otf", 0),
    "Xingkai":    ("Xingkai.ttc", 0),          # Xingkai SC Bold
    "Yao":        ("FZYTJW.TTF", 0),
    "Zhunyuan":   ("FZY3JW.TTF", 0),
}

COLORS = np.array([(220, 60, 60), (60, 150, 60), (60, 80, 220), (220, 150, 0),
                   (150, 60, 200), (0, 170, 170)], dtype=np.uint8)
GRAY = np.array([170, 170, 170], dtype=np.uint8)


# ---------------------------------------------------------------- rendering
def render(char, font_file, index=0, size=300, pad=10):
    """Renders the character and returns the cropped binary mask (True = ink)."""
    font = ImageFont.truetype(os.path.join(FONT_DIR, font_file), size, index=index)
    canvas = Image.new("L", (size * 2, size * 2), 255)
    ImageDraw.Draw(canvas).text((size // 2, size // 2), char, font=font, fill=0)
    mask = np.array(canvas) < 128
    ys, xs = np.nonzero(mask)
    mask = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return np.pad(mask, pad)


# ------------------------------------------------------- CHAED (reference)
def chaed_reference(radical_dir):
    """Rebuilds the first CHAED sample with coloured components."""
    ids = sorted(f[:-8] for f in os.listdir(radical_dir) if f.endswith("_cut.txt"))
    comps = load_sample(radical_dir, ids[0], verbose=False)
    W = max(b[2] for b, _ in comps) + 2
    H = max(b[3] for b, _ in comps) + 2
    img = np.full((H, W, 3), 255, np.uint8)
    centers = []
    for k, (b, comp) in enumerate(comps):
        h, w = comp.shape
        region = img[b[1] - 1:b[1] - 1 + h, b[0] - 1:b[0] - 1 + w]
        region[comp] = COLORS[k % len(COLORS)]
        # label on the pixel of the component closest to the centre of its box
        ys, xs = np.nonzero(comp)
        i = np.argmin((xs - w / 2) ** 2 + (ys - h / 2) ** 2)
        centers.append((b[0] - 1 + xs[i], b[1] - 1 + ys[i]))
    return img, centers, len(comps)


def reference_layout(radical_dir):
    """Mean component boxes in the handwritten samples, normalized to the character box [0,1]."""
    all_boxes = []
    for f in sorted(os.listdir(radical_dir)):
        if f.endswith("_cut.txt"):
            b = np.array([bx for bx, _ in load_sample(radical_dir, f[:-8], verbose=False)], dtype=float)
            X0, Y0, X1, Y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
            all_boxes.append((b - [X0, Y0, X0, Y0]) / [X1 - X0, Y1 - Y0, X1 - X0, Y1 - Y0])
    return np.mean(all_boxes, axis=0)


def auto_segment(mask, ref_boxes, min_iou=0.1):
    """Automatic proposal: works when the components are not touching in the font.

    Each connected piece goes to the component whose mean CHAED box it resembles
    most (IoU between the normalised boxes). Returns the labels (as segment does), or
    None if the proposal is not reliable (a component is empty or poorly covered).
    """
    ys, xs = np.nonzero(mask)
    X0, Y0, W, H = xs.min(), ys.min(), xs.max() - xs.min(), ys.max() - ys.min()
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    K = len(ref_boxes)
    if n - 1 < K:                                   # fewer pieces than components: they touch
        return None

    def iou(a, b):
        """Intersection over union of two normalised boxes."""
        iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = iw * ih
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union > 0 else 0.0

    def inside(a, b):                               # fraction of box a inside b
        iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
        ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
        area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
        return iw * ih / area

    labels = np.zeros(mask.shape, np.int32)
    pieces = []
    for p in range(1, n):
        py, px = np.nonzero(lab == p)
        box = ((px.min() - X0) / W, (py.min() - Y0) / H, (px.max() - X0) / W, (py.max() - Y0) / H)
        pieces.append((p, box, len(px)))
    # large pieces: by IoU; small pieces (fragments): by containment in the box
    big = max(a for _, _, a in pieces)
    for p, box, area in pieces:
        if area > 0.15 * big:
            k = int(np.argmax([iou(box, rb) for rb in ref_boxes]))
        else:
            areas = [(rb[2] - rb[0]) * (rb[3] - rb[1]) for rb in ref_boxes]
            k = int(max(range(K), key=lambda j: (round(inside(box, ref_boxes[j]), 1), -areas[j])))
        labels[lab == p] = k + 1
    labels[~mask] = 0
    # check: every component present and similar to its reference box
    for k in range(K):
        m = labels == k + 1
        if not m.any():
            return None
        yy, xx = np.nonzero(m)
        box = ((xx.min() - X0) / W, (yy.min() - Y0) / H, (xx.max() - X0) / W, (yy.max() - Y0) / H)
        if iou(box, ref_boxes[k]) < min_iou:
            return None
    return labels


# ------------------------------------------------------------ segmentation
def segment(mask, seeds):
    """Splits the ink starting from the clicks (watershed on the distance transform).

    seeds: list of (x, y, k). Returns a label map: 0 = background,
    -1 = ink not reached by any click, k+1 = component k.
    """
    markers = np.zeros(mask.shape, np.int32)
    ys, xs = np.nonzero(mask)
    for x, y, k in seeds:
        i = np.argmin((xs - x) ** 2 + (ys - y) ** 2)      # snap to the nearest ink pixel
        cv2.circle(markers, (int(xs[i]), int(ys[i])), 3, int(k + 1), -1)
    markers[~mask] = 0
    dist = ndimage.distance_transform_edt(mask)
    labels = watershed(-dist, markers, mask=mask)
    # pieces without clicks: small ones (< 2% of the ink) go to the nearest
    # component; large ones stay grey and must be clicked
    rest = (labels == 0) & mask
    if rest.any():
        n, pieces = cv2.connectedComponents(rest.astype(np.uint8), connectivity=8)
        _, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
        nearest = labels[iy, ix]
        for p in range(1, n):
            sel = pieces == p
            if sel.sum() < 0.02 * mask.sum():
                labels[sel] = np.bincount(nearest[sel]).argmax()
    labels[(labels == 0) & mask] = -1
    return labels


def colorize(mask, labels=None):
    """RGB image of the character: ink in black, or each component in its colour (grey = unassigned)."""
    img = np.full(mask.shape + (3,), 255, np.uint8)
    img[mask] = (0, 0, 0)
    if labels is not None:
        img[labels == -1] = GRAY
        for k in range(1, labels.max() + 1):
            img[labels == k] = COLORS[(k - 1) % len(COLORS)]
    return img


def save_chaed_format(labels, n_comp, out_dir, name):
    """Saves in the CHAED format: <Font>_k_cut.bmp + <Font>_cut.txt (1-indexed coordinates)."""
    os.makedirs(out_dir, exist_ok=True)
    lines = []
    for k in range(1, n_comp + 1):
        m = labels == k
        ys, xs = np.nonzero(m)
        x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        crop = np.where(m[y0:y1 + 1, x0:x1 + 1], 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, f"{name}_{k}_cut.bmp"), crop)
        lines += [f"{x0 + 1} {y0 + 1}", f"{x1 + 1} {y1 + 1}"]
    with open(os.path.join(out_dir, f"{name}_cut.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    cv2.imwrite(os.path.join(out_dir, f"{name}_preview.png"),
                cv2.cvtColor(colorize(labels > 0, labels), cv2.COLOR_RGB2BGR))


# --------------------------------------------------------------- interface
class Session:
    """Interactive window that decomposes one character in each font of `todo`, one font after the other."""
    def __init__(self, char, ref_img, ref_centers, n_comp, out_dir, todo, ref_boxes=None):
        """Draws the CHAED reference on the left, connects mouse and keys, and opens the first font."""
        self.char, self.n_comp, self.out_dir = char, n_comp, out_dir
        self.ref_boxes = ref_boxes
        self.todo = todo
        self.fig, (self.ax_ref, self.ax) = plt.subplots(
            1, 2, figsize=(11, 6), gridspec_kw={"width_ratios": [1, 1.4]})
        self.ax_ref.imshow(ref_img)
        for k, (cx, cy) in enumerate(ref_centers):
            self.ax_ref.text(cx, cy, str(k + 1), fontsize=18, weight="bold",
                             ha="center", va="center", color="black",
                             bbox=dict(facecolor="white", alpha=0.8, boxstyle="circle"))
        self.ax_ref.set_title("CHAED reference (component order)")
        self.ax_ref.axis("off")
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.idx = -1
        self.quit = False
        self.next_font()

    # --- state of the current font
    def next_font(self):
        """Renders the next font to decompose, or closes the window when all are done."""
        self.idx += 1
        if self.idx >= len(self.todo):
            plt.close(self.fig)
            return
        self.name, (ffile, fidx) = self.todo[self.idx]
        self.mask = render(self.char, ffile, fidx)
        self.reset(auto=True)

    def reset(self, auto=False):
        """Clears the clicks; with auto=True, first tries the automatic proposal."""
        self.seeds, self.cur, self.labels = [], 0, None
        if auto and self.ref_boxes is not None:
            self.labels = auto_segment(self.mask, self.ref_boxes)
            if self.labels is not None:
                self.draw("AUTOMATIC PROPOSAL: y = save | r = redo by hand")
                return
            self.draw("No automatic proposal (components touch): use clicks")
            return
        self.draw()

    def draw(self, msg=""):
        """Redraws the font panel with the current split, the clicks and a status message."""
        self.ax.clear()
        self.ax.imshow(colorize(self.mask, self.labels))
        for x, y, k in self.seeds:
            self.ax.plot(x, y, "o", ms=9, mec="white", mfc=COLORS[k % len(COLORS)] / 255)
        status = (f"{self.name} ({self.idx + 1}/{len(self.todo)})  -  "
                  f"current component: {self.cur + 1}/{self.n_comp}")
        self.ax.set_title(status + ("\n" + msg if msg else
                          "\nclick = point | space/n = next comp. | enter/c = compute"))
        self.ax.axis("off")
        self.fig.canvas.draw_idle()

    # --- events
    def on_click(self, ev):
        """Left click on the font panel: adds a seed point to the current component."""
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        self.seeds.append((ev.xdata, ev.ydata, self.cur))
        self.labels = None                      # a new click discards the current split or proposal
        self.draw()

    def on_key(self, ev):
        """Keyboard commands (see the list at the top of this file)."""
        if ev.key in (" ", "space", "n"):
            self.cur = min(self.cur + 1, self.n_comp - 1)
            self.draw()
        elif ev.key is not None and ev.key.isdigit() and 1 <= int(ev.key) <= self.n_comp:
            self.cur = int(ev.key) - 1            # select the component directly
            self.draw()
        elif ev.key == "u" and self.seeds:
            self.seeds.pop()
            self.labels = None
            self.draw()
        elif ev.key == "r":
            self.reset()
        elif ev.key == "s":
            print(f"{self.name}: skipped")
            self.next_font()
        elif ev.key == "q":
            self.quit = True
            plt.close(self.fig)
        elif ev.key in ("enter", "return", "c"):
            missing = sorted(set(range(self.n_comp)) - {k for _, _, k in self.seeds})
            if missing:
                self.draw(f"Missing clicks for components: {[m + 1 for m in missing]}")
                return
            self.labels = segment(self.mask, self.seeds)
            if (self.labels == -1).any():
                self.draw("GREY pieces without clicks: press the component number, "
                          "click on the grey piece, then enter")
            else:
                self.draw("y = save | r = restart | 1/2/3 = pick comp., click, enter")
        elif ev.key == "y":
            if self.labels is None:
                self.draw("You added clicks after computing: press ENTER, check, then y")
                return
            if (self.labels == -1).any():
                self.draw("There are still GREY pieces: assign them with number + click, then enter")
                return
            save_chaed_format(self.labels, self.n_comp, self.out_dir, self.name)
            print(f"{self.name}: saved")
            self.next_font()


def main():
    """Decomposes one character in the fonts not yet saved (all of them with --redo)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--char", required=True, help="the character, e.g. 阿")
    ap.add_argument("--radical", required=True, help="radical folder of the character in CHAED")
    ap.add_argument("--out", required=True, help="folder where font templates are saved")
    ap.add_argument("--redo", action="store_true", help="redo fonts already saved")
    ap.add_argument("--no-auto", action="store_true", help="disable the automatic proposal")
    args = ap.parse_args()

    for key in ("keymap.save", "keymap.quit", "keymap.home", "keymap.back",
                "keymap.forward", "keymap.pan", "keymap.zoom", "keymap.yscale",
                "keymap.xscale", "keymap.grid", "keymap.fullscreen"):
        matplotlib.rcParams[key] = []          # free the keys used by the tool

    ref_img, ref_centers, n_comp = chaed_reference(args.radical)
    ref_boxes = None if args.no_auto else reference_layout(args.radical)
    todo = [(n, f) for n, f in FONTS.items()
            if args.redo or not os.path.exists(os.path.join(args.out, f"{n}_cut.txt"))]
    if not todo:
        print("All fonts already saved (use --redo to redo them).")
        return
    print(f"{args.char}: {n_comp} components, fonts to do: {[n for n, _ in todo]}")
    # the session must be kept in a variable: matplotlib links the clicks to
    # the object with a "weak" reference and, without this variable, the
    # object would be deleted and the clicks ignored
    session = Session(args.char, ref_img, ref_centers, n_comp, args.out, todo, ref_boxes)
    plt.show()
    return session


if __name__ == "__main__":
    main()
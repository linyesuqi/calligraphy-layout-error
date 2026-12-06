"""Project paths and settings: defined once, used everywhere."""
from pathlib import Path
 
ROOT = Path(__file__).resolve().parents[1]      # the main folder of the project
CHAED = ROOT / "CHAED"
DATA = ROOT / "data"
RESULTS = ROOT / "results"
 
SCORES_FILE = CHAED / "ScoreAnalysisPerImage.txt"
# global features f1-f22, computed with the MATLAB code released by Sun et al. (2015)
FEATURES_MATLAB = DATA / "features_matlab.csv"
FEATURES_FILE = FEATURES_MATLAB

FEATURES_2015 = [f"f{i}" for i in range(1, 23)]    # f1 ... f22
SEED = 0                                            # for reproducible results

FEATURES_2025_FILE = DATA / "features_2025.csv"     # f23-f32 (Yoshida et al., 2025)
FEATURES_NEW = [f"f{i}" for i in range(23, 33)]     # f23 ... f32
FEATURES_2025 = FEATURES_2015 + FEATURES_NEW        # f1 ... f32

# default feature set of load_dataset(): the 22 global features
# (run_compare_features.py chooses its own sets: 22 and 32 features)
FEATURE_COLS = FEATURES_2015

# --- component layout features (Sun et al. 2015, Sec. 2.2): reference fonts + LLC ---
# files created by batch.py; "original" = as in fig_component.m, "paper" = formulas of the paper
FEATURES_LAYOUT_ORIGINAL = DATA / "features_layout_original.csv"
FEATURES_LAYOUT_PAPER = DATA / "features_layout_paper.csv"
LAYOUT_FONTS = ["Song", "Kai", "Hei", "Li", "Fangsong", "Shoujinshu",
                "Weibei", "Xingkai", "Yao", "Zhunyuan"]
FEATURES_LAYOUT = [f"lay_{f}" for f in LAYOUT_FONTS]    # the 10 LLC weights (f23-f32 of the 2015 paper)
FEATURE_LAYOUT_ERR = "lay_err"                          # LLC reconstruction error (our addition)
FEATURE_LAYOUT_ERRN = "lay_errn"                        # the same error divided by sqrt(length of V)
FEATURE_LAYOUT_ERRZ = "lay_errz"                        # lay_err standardized within each character
FEATURE_LAYOUT_PAIRS = "lay_pairs"                      # number of component pairs (complexity control)
# which version of the layout features the experiments use: change this line to switch
FEATURES_LAYOUT_FILE = FEATURES_LAYOUT_ORIGINAL
#FEATURES_LAYOUT_FILE = FEATURES_LAYOUT_PAPER

# images to leave out of every experiment: in CHAED, 10 images are exact copies of another
# image of the same character, but received different scores.
#  - 8 pairs 002 / 009: one in training and one in test of the odd/even split (leakage):
#    we keep 002 (test, as in the paper) and drop 009 (training)
#  - 2 pairs 002 / 010: both in test: we keep 002 and drop 010
EXCLUDED_IMAGES = [
    ("GB104", "009.jpg"), ("GB503", "009.jpg"), ("GB545", "009.jpg"), ("GB874", "009.jpg"),
    ("GB1077", "009.jpg"), ("GB1176", "009.jpg"), ("GB1205", "009.jpg"), ("GB1948", "009.jpg"),
    ("GB74", "010.jpg"), ("GB2170", "010.jpg"),
]

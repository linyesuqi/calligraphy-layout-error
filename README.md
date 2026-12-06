# Layout Reconstruction Error for Chinese Calligraphy Scoring

Code of the ERA-TER research project *Improving Aesthetic Scoring of Chinese
Calligraphy with a Layout Reconstruction Error* (Yesuqi Lin, Université Paris-Saclay, 2026; supervisor: Yue Ma).

The project rebuilds the component layout features of the AVQE model
(Sun et al., IJCAI 2015) on the CHAED dataset, and proposes a new feature:
the LLC reconstruction error.

The font decompositions used here are released separately:
<https://github.com/linyesuqi/chaed-font-decompositions>

## Structure

```
src/                       shared modules
  config.py                paths, feature names, excluded duplicate images
  data.py                  loads scores and features, builds X and y
  evaluate.py              MAE, splits, per-character 10-fold cross-validation
  models.py                AVQE network and TabNet
  sun2015.py               AVQE network (Net_g) and the paper's odd/even split
segment_tool.py            click tool to decompose a character in the ten fonts
batch.py                   runs the tool on all characters, writes the layout CSV
component_features.py      the six measures for every pair of components
layout_features.py         LLC encoding: weights and reconstruction error
run_2015.py                reproduction of AVQE (Section 3)
run_compare_features.py    TabNet with 22 vs 32 features (Section 3)
run_tabnet_settings.py     TabNet settings not given in the paper (Section 3)
run_layout.py              comparison of the feature sets A, A+err, B, C (Sections 5-7)
check_err.py               correlations of the error and Wilcoxon test (Sections 5 and 7.4)
results/                   CSV results reported in the report
```

## Installation

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data (not included)

Place the following files in the main folder:

| Path | Content |
|------|---------|
| `CHAED/` | the CHAED dataset (Sun et al., 2015), with `ScoreAnalysisPerImage.txt` and `EvaluationData.txt` |
| `data/features_matlab.csv` | global features f1–f22, computed with the MATLAB code released by Sun et al. |
| `data/features_2025.csv` | features f23–f32 of Yoshida et al. (2025), computed with my own implementation of their description (not included); only needed by `run_compare_features.py` |
| `fonts/` | the ten reference fonts (see below) |

The font files are not included, because their licences do not allow
redistribution:

| Style      | File                        | Source                        |
|------------|-----------------------------|-------------------------------|
| Song       | FZSSJW.TTF                  | FounderType (foundertype.com) |
| Kai        | FZKTJW.TTF                  | FounderType                   |
| Li         | FZLSJW.TTF                  | FounderType                   |
| Shoujinshu | FZSJSJW.TTF                 | FounderType                   |
| Yao        | FZYTJW.TTF                  | FounderType                   |
| Zhunyuan   | FZY3JW.TTF                  | FounderType                   |
| Hei        | STHeiti Medium.ttc (face 1) | macOS                         |
| Fangsong   | STFANGSO.ttf                | macOS                         |
| Weibei     | WeibeiSC-Bold.otf           | macOS                         |
| Xingkai    | Xingkai.ttc (face 0)        | macOS                         |

## Usage

All commands are run from the main folder.

**1. Layout features.** Decompose the fonts (or copy the decompositions of the
companion dataset into `templates/`), then compute the layout features:

```
python batch.py --chaed CHAED                          # decomposition + features
python batch.py --chaed CHAED --features-only          # features only
python batch.py --chaed CHAED --features-only --mode paper
python batch.py --chaed CHAED --features-only --llc nonneg
```

This writes `data/features_layout_original.csv`, `data/features_layout_paper.csv`
and `data/features_layout_original_nonneg.csv`.

**2. Results of the report.**

| Report | Command |
|--------|---------|
| Section 3, AVQE reproduction | `python run_2015.py` |
| Section 3, TabNet 22 vs 32 features | `python run_compare_features.py` |
| Section 3, TabNet settings | `python run_tabnet_settings.py` |
| Tables 5 and 9 | `python check_err.py original` |
| Table 7, raw error | `python run_layout.py original` |
| Table 7, normalised error | `python run_layout.py original --norm` |
| Table 7, normalised error + complexity control | `python run_layout.py original --norm --pairs` |
| Table 7, standardised error | `python run_layout.py original --zscore` |
| Table 8, paper version | `python run_layout.py paper --zscore` |
| Table 8, non-negative LLC | `python run_layout.py original_nonneg --zscore` |
| Table 8 and Figure 3, larger network | `python run_layout.py original --zscore --big-net` (also with `original_nonneg`) |
| Section 7.3, hidden layers of the paper | `python run_layout.py original --paper-nets` |

Each run saves its results as CSV files in `results/`.

## References

- R. Sun, Z. Lian, Y. Tang, J. Xiao. Aesthetic visual quality evaluation of Chinese handwritings. IJCAI 2015.
- J. Wang et al. Locality-constrained linear coding for image classification. CVPR 2010.
- S. Yoshida, N. Yatoh, M. Muneyasu. Aesthetic evaluation of Chinese calligraphy using TabNet. IEICE Trans. Fundamentals, 2025.

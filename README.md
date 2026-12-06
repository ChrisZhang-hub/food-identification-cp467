# Food Identification via Photo (CP467 Group 14)

We compare two classical classifiers, **K-Nearest Neighbours (KNN)** and **Support Vector Machines (SVM)**, on recognizing food from a photo. No deep learning is used. Every image gets the same preprocessing and the same hand-crafted features, so any difference in results comes from the classifier.

- **Data:** 20 categories from Food-101 (15,000 training images, 5,000 test images)
- **Preprocessing:** resize to 128×128, HSV with V-channel equalization, 3×3 Gaussian blur
- **Features (2,030 per image):** HSV colour histogram (256), uniform LBP texture (10), HOG shape (1,764)
- **Tuning:** grid search with 5-fold stratified cross-validation on the training set, scored by macro F1
- **Result:** RBF SVM got 36.24% test accuracy (macro F1 0.360) vs 13.16% for KNN (macro F1 0.121)

Team: Gary Cai, Brian Mac, Brandon Pavao, Alyssa Stoutenburg, Chris Zhang

## Files

| File | What it does |
|---|---|
| `data_split.py` | Picks the 20 categories out of Food-101's official train/test split and checks the counts (750 train / 250 test per class) |
| `preprocessing.ipynb` | Loads the images, preprocesses them, extracts the features and saves them to `features/` |
| `train_eval.py` | Tunes KNN and SVM on the saved features, tests each once and saves everything to `results/` |
| `results/` | Final results: CV scores, per-class reports, confusion matrices, test predictions, `summary.json` |

## Setup

Python 3.10 or newer. From the repo folder:

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install numpy pandas matplotlib opencv-python scikit-image scikit-learn joblib kagglehub tqdm jupyter
```

## Getting the dataset

You have two options:

**Option 1: let the notebook download it (easiest).** The "Dataset download" cells in `preprocessing.ipynb` use `kagglehub` to download Food-101 (about 5 GB) and point `data_split.py` at it automatically. You don't need to do anything else.

**Option 2: use our 20-category subset (about 1 GB).**
1. Download [food-101-20class.zip](https://lauriercloud-my.sharepoint.com/:u:/g/personal/caix3731_mylaurier_ca/IQBJhW04lrJ_QpHTg1IT9a84AaXK2m1Gpb7wiQWcG9pYqs0?e=FMoSaq) from OneDrive
2. Unzip it so the folder sits at `~/datasets/food-101`, with `images/` and `meta/` directly inside. On Windows, `~` is `C:\Users\<you>`.
3. In the notebook, skip the two "Dataset download" cells. `data_split.py` already looks in `~/datasets/food-101` by default. If you put the folder somewhere else, change `DATA_DIR` at the top of `data_split.py`.

To check the data is set up right, run:

```bash
python data_split.py
```

It should print `15000 train, 5000 test`, 750 / 250 for every category, and `Missing image files: 0`.

## How to run

**Step 1: extract the features.** Open `preprocessing.ipynb` and run all cells from top to bottom (feature extraction takes about 4 minutes). At the end it saves these files to `features/`:

```
X_train.npy  X_test.npy  y_train.npy  y_test.npy  category_map.pkl  (plus scaled versions and scaler.pkl)
```

**Step 2: train and test the models.**

```bash
python train_eval.py
```

This tunes KNN and SVM with the same 5-fold CV, retrains each best setting on all 15,000 training images and tests it once on the 5,000 test images.

- **Full run** (`QUICK_MODE = False`, the default): tunes on all 15,000 training images. This is how the report results were made. It is slow: KNN tuning took about 5 minutes and SVM tuning about 2.6 hours.
- **Quick run:** set `QUICK_MODE = True` at the top of `train_eval.py` to tune on a 3,000-image sample instead. Use this to check everything works before doing the full run.

## Output

Everything is saved in `results/`:

| File | Contents |
|---|---|
| `summary.json` | Best settings, test accuracy, macro F1, training and prediction times for both models |
| `KNN_cv_results.csv`, `SVM_cv_results.csv` | Cross-validation score for every setting in the grid |
| `KNN_report.txt`, `SVM_report.txt` | Per-class precision, recall and F1 |
| `KNN_confusion_matrix.png`, `SVM_confusion_matrix.png` | Confusion matrices on the test set |
| `KNN_predictions.npy`, `SVM_predictions.npy`, `y_test.npy` | Test predictions and true labels |
| `test_images.csv` | Which test image each prediction belongs to (saved by the notebook) |
| `fig_knn_cv.png`, `fig_svm_cv.png` | Cross-validation score plots (Figure 1 in the report) |

## References

- Food-101: L. Bossard, M. Guillaumin and L. Van Gool, "Food-101 – Mining discriminative components with random forests," ECCV 2014.
- Kaggle mirror used: https://www.kaggle.com/datasets/dansbecker/food-101

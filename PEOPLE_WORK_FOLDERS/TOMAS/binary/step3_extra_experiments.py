"""
Extra experiments on the binary task, all with one fixed Gradient Boosting model on folds 1-4 (fold 0 unused):
lot leakage (random vs lot-grouped folds), feature-group ablation, learning curve (natural vs balanced samples).
Each experiment saves its table and figure as soon as it finishes.

author: Tomasz Pawlaczyk
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, fbeta_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "code" / "data_preprocessing"))
from wafer_load_and_scale import feature_columns, load_split, make_pipeline  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
LOG_FILE = OUTPUT_DIR / "step3_extra_experiments_log.txt"
RANDOM_STATE = 42

# one fast, strong model with fixed settings, so only the data side changes between runs
MODEL = HistGradientBoostingClassifier(max_iter=300, random_state=RANDOM_STATE)

# remove names from this list to skip experiments
EXPERIMENTS_TO_RUN = ["lot_leakage", "feature_groups", "learning_curve"]

FEATURE_SETS = {
    "all 61": ("density", "radon", "geometry", "extra"),
    "59 (Wu et al.)": ("density", "radon", "geometry"),
    "without density": ("radon", "geometry", "extra"),
    "without radon": ("density", "geometry", "extra"),
    "without geometry": ("density", "radon", "extra"),
    "only density (13)": ("density",),
    "only radon (40)": ("radon",),
    "only geometry (6)": ("geometry",),
    "only extra (2)": ("extra",),
}

# training wafers per fold; None = the whole training part of the fold
TRAIN_SIZES = [200, 500, 1000, 2000, 5000, 10000, 30000, None]


class Tee:
    """Writes everything printed to the terminal and to the log file."""
    def __init__(self, path):
        self.terminal, self.file = sys.stdout, open(path, "a", encoding="utf-8")

    def write(self, text):
        self.terminal.write(text)
        self.file.write(text)
        self.file.flush()

    def flush(self):
        self.terminal.flush()
        self.file.flush()


def fold_metrics(y_true, score):
    """Threshold-free PR AUC plus F2, recall and precision at the default threshold 0.5."""
    pred = (score >= 0.5).astype(int)
    return {"PR_AUC": average_precision_score(y_true, score),
            "F2@0.5": fbeta_score(y_true, pred, beta=2, zero_division=0),
            "recall@0.5": recall_score(y_true, pred, zero_division=0),
            "precision@0.5": precision_score(y_true, pred, zero_division=0)}


def run_cv(X, y, folds, train_filter=None):
    """Fits the model on each training part and scores its validation part; returns per-fold metrics."""
    rows = []
    for k, (tr, va) in enumerate(folds):
        if train_filter is not None:
            tr = train_filter(tr, k)
        pipe = make_pipeline(clone(MODEL)).fit(X.iloc[tr], y.iloc[tr])
        rows.append({"fold": k, "n_train": len(tr), "defects_train": int(y.iloc[tr].sum()),
                     **fold_metrics(y.iloc[va], pipe.predict_proba(X.iloc[va])[:, 1])})
    return pd.DataFrame(rows)


def summarize(per_fold, label_cols):
    """Mean and std over the 4 folds."""
    metrics = ["PR_AUC", "F2@0.5", "recall@0.5", "precision@0.5"]
    agg = per_fold.groupby(label_cols, sort=False).agg(
        n_train=("n_train", "mean"), **{m: (m, "mean") for m in metrics},
        PR_AUC_std=("PR_AUC", "std"))
    return agg.reset_index()


def lot_leakage(split):
    """Same model, two ways of splitting: lot-grouped folds (ours) vs random folds that ignore lots.
    If random folds score higher, wafers from one lot leak information between training and validation."""
    X, y = split.X_train, split.y_train
    grouped = list(split.cv.split(X, y))
    random = list(StratifiedKFold(4, shuffle=True, random_state=RANDOM_STATE).split(X, y))
    per_fold = pd.concat([run_cv(X, y, grouped).assign(split="lot-grouped folds (ours)"),
                          run_cv(X, y, random).assign(split="random folds (lots ignored)")])
    return summarize(per_fold, ["split"]), None


def feature_groups(split):
    """Ablation: which feature groups the detection of a defect actually needs."""
    folds = list(split.cv.split(split.X_train, split.y_train))
    parts = []
    for name, groups in FEATURE_SETS.items():
        X = split.X_train[feature_columns(split.X_train, groups)]
        parts.append(run_cv(X, split.y_train, folds).assign(features=name, n_features=X.shape[1]))
        print(f"    {name}: PR AUC {parts[-1]['PR_AUC'].mean():.3f}", flush=True)
    table = summarize(pd.concat(parts), ["features"]).sort_values("PR_AUC", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(table["features"], table["PR_AUC"], xerr=table["PR_AUC_std"], color="#4C72B0")
    ax.invert_yaxis()
    ax.set_xlim(max(0.0, table["PR_AUC"].min() - 0.1), 1.0)
    ax.set_xlabel("PR AUC (mean of 4 folds)")
    ax.set_title("Which feature groups are needed to detect a defect pattern")
    fig.tight_layout()
    return table, fig


def learning_curve(split):
    """How much data the detector needs. "natural" keeps the real 85/15 proportion,
    "balanced" takes equal numbers of normal and defect wafers (like small balanced subsets in the literature).
    Validation always uses the full validation fold in its real proportions."""
    X, y = split.X_train, split.y_train
    folds = list(split.cv.split(X, y))
    labels = y.to_numpy()
    parts = []
    for size in TRAIN_SIZES:
        for mode in ("natural", "balanced"):
            def subsample(tr, k, size=size, mode=mode):
                rng = np.random.default_rng(RANDOM_STATE + k)
                if mode == "balanced":
                    pos, neg = tr[labels[tr] == 1], tr[labels[tr] == 0]
                    n = len(pos) if size is None else min(size // 2, len(pos))
                    return np.concatenate([rng.choice(pos, n, replace=False), rng.choice(neg, n, replace=False)])
                if size is None or size >= len(tr):
                    return tr
                return train_test_split(tr, train_size=size, stratify=labels[tr],
                                        random_state=RANDOM_STATE + k)[0]
            parts.append(run_cv(X, y, folds, subsample).assign(size=str(size or "all"), sampling=mode))
            print(f"    {mode}, {size or 'all'} wafers: PR AUC {parts[-1]['PR_AUC'].mean():.3f}", flush=True)
    # sizes above the available defects give the same balanced sample, so repeats are dropped
    table = summarize(pd.concat(parts), ["sampling", "size"]).drop_duplicates(["sampling", "n_train"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for mode, color in (("natural", "#4C72B0"), ("balanced", "#DD8452")):
        part = table[table["sampling"] == mode]
        axes[0].errorbar(part["n_train"], part["PR_AUC"], yerr=part["PR_AUC_std"],
                         marker="o", capsize=3, color=color, label=mode)
        axes[1].plot(part["n_train"], part["recall@0.5"], marker="o", color=color, label=f"{mode}: recall")
        axes[1].plot(part["n_train"], part["precision@0.5"], marker="s", ls="--", color=color,
                     label=f"{mode}: precision")
    axes[0].set_ylabel("PR AUC (threshold-free)")
    axes[1].set_ylabel("value at threshold 0.5")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("training wafers per fold (log scale)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Learning curve: natural 85/15 proportion vs balanced training samples")
    fig.tight_layout()
    return table, fig


EXPERIMENTS = {"lot_leakage": lot_leakage, "feature_groups": feature_groups, "learning_curve": learning_curve}


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    sys.stdout = Tee(LOG_FILE)
    print(f"\n===== run started {datetime.now():%Y-%m-%d %H:%M} =====")
    split = load_split("binary")
    print(f"Training wafers (folds 1-4): {len(split.y_train):,}, defect share: {split.y_train.mean():.1%}")
    pd.set_option("display.width", 250)

    for name in EXPERIMENTS_TO_RUN:
        print(f"\n[{datetime.now():%H:%M}] experiment: {name}", flush=True)
        start = time.time()
        table, fig = EXPERIMENTS[name](split)
        table.to_csv(OUTPUT_DIR / f"step3_extra_{name}.csv", index=False)
        if fig is not None:
            fig.savefig(OUTPUT_DIR / f"step3_extra_{name}.png", dpi=150)
            plt.close(fig)
        print(table.round(3).to_string(index=False))
        print(f"    [{(time.time() - start) / 60:.1f} min, saved]", flush=True)

    print(f"\n[{datetime.now():%H:%M}] all experiments saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

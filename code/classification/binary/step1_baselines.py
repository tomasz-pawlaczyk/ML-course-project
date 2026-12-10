"""
Step 1 of the binary task: shows why accuracy is useless at an 85/15 class ratio.
Compares trivial baselines with a first real model on out-of-fold predictions from folds 1-4.

author: Tomasz Pawlaczyk
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "code" / "data_preprocessing"))
from wafer_load_and_scale import load_split, make_pipeline  # noqa: E402
from binary_metrics import evaluate_binary, metrics_table  # noqa: E402

MODELS = {
    "always 0 (majority)": DummyClassifier(strategy="most_frequent"),
    "random (class ratio)": DummyClassifier(strategy="stratified", random_state=42),
    "Gaussian Naive Bayes": GaussianNB(),
}


def main():
    split = load_split("binary")
    y = split.y_train
    print(f"Training wafers (folds 1-4): {len(y):,}, defect share: {y.mean():.1%}")
    print(f"Test wafers (fold 0, untouched): {len(split.y_test):,}\n")

    results = {}
    for name, model in MODELS.items():
        pipe = make_pipeline(model)
        # every wafer is predicted by a model that never saw it during training
        proba = cross_val_predict(pipe, split.X_train, y, cv=split.cv, method="predict_proba")[:, 1]
        results[name] = evaluate_binary(y, (proba >= 0.5).astype(int), proba)

    pd.set_option("display.width", 200)
    print(metrics_table(results).round(3).to_string())


if __name__ == "__main__":
    main()

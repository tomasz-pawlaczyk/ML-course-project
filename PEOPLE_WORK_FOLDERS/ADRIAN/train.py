import sys
from statistics import mean
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer

from evaluation.metrics import CLASSES, evaluate_predictions
from evaluation.save_results import load_result, save_result

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code" / "data-preprocessing"))
from wafer_load_and_scale import load_split

RESULTS_DIR = HERE / "output" / "training" / "tuning"
FOLDS = (1, 2, 3, 4)


def evaluate_cv(model, split, signature):
    classifier = model.named_steps["model"]
    scaler = model.named_steps.get("scaler")
    name = type(classifier).__name__
    experiment_id = joblib.hash((signature, model))
    path = RESULTS_DIR / name / f"{experiment_id}.json"
    if path.exists():
        return path

    workers = 1 if name == "RandomForestClassifier" else 2
    folds = dict(Parallel(n_jobs=workers, prefer="threads")(
        delayed(score_fold)(model, split, train_idx, val_idx)
        for train_idx, val_idx in split.cv.split()))
    
    save_result(path, {
        "model": name, 
        "classes": CLASSES, 
        "training_signature": signature,
        "experiment_id": experiment_id, 
        "parameters": classifier.get_params(deep=False),
        "scaler": type(scaler).__name__ if scaler is not None else None,
        "scaler_parameters": scaler_parameters(scaler),
        "folds": folds
    })
    return path


def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)

    return model


def training_signature(split):
    return joblib.hash((split.X_train.columns.tolist(), split.X_train.to_numpy(),
                        split.y_train.tolist(), split.meta_train["origIndex"].tolist(),
                        split.meta_train["lotName"].tolist(), split.cv.test_fold, CLASSES,
                        sklearn.__version__, np.__version__, pd.__version__, "macro-v1"))


def score_fold(model, split, train_idx, val_idx):
    fold = str(split.meta_train["fold"].iloc[val_idx[0]])
    start = perf_counter()
    fitted = train_model(clone(model), split.X_train.iloc[train_idx], split.y_train.iloc[train_idx])
    seconds = perf_counter() - start
    predicted = fitted.predict(split.X_train.iloc[val_idx])
    return fold, {"fit_seconds": seconds, **evaluate_predictions(split.y_train.iloc[val_idx], predicted)}


def scaler_parameters(scaler):
    if scaler is None:
        return {}
    params = scaler.get_params(deep=False)
    if isinstance(scaler, ColumnTransformer):
        params["transformers"] = [
            {"group": group, "transform": type(step).__name__, "parameters": step.get_params(),
             "column_pattern": columns.pattern}
            for group, step, columns in scaler.transformers
        ]
    return params


def run_family(candidates, split=None, signature=None):
    if split is None:
        split = load_split(task="patterns")
    signature = signature or training_signature(split)
    evaluations = []
    for model in candidates:
        path = evaluate_cv(model, split, signature)
        scores = load_result(path)["folds"]
        score = mean(f["metrics"]["f1_macro"] for f in scores.values())
        scaler = model.named_steps.get("scaler")
        preprocessor = type(scaler).__name__ if scaler is not None else "None"
        #print(f"{model.named_steps['model']} | {preprocessor} | F1 macro {score:.5f}", flush=True)
        evaluations.append((model, path))
    return evaluations


def main():
    from models import cart, dummy, naive_bayes, random_forest, svm
    from evaluation.report_results import export_selection

    split = load_split(task="patterns")
    signature = training_signature(split)
    candidates = []
    for family in (dummy, naive_bayes, cart, random_forest, svm):
        candidates.extend(run_family(family.configurations(), split, signature))
    export_selection(candidates, split)

if __name__ == "__main__":
    main()
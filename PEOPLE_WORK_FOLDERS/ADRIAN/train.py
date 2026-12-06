from pathlib import Path
from time import perf_counter

import joblib
from sklearn.base import clone

from metrics import CLASSES, evaluate_predictions, SCORING, summarize_results
from save_results import load_result, save_result

RESULTS_DIR = Path(__file__).resolve().parent / "output" / "training" 

def evaluate_cv(model, split):
    classifier = model.named_steps["model"]
    model_name = type(classifier).__name__
    experiment_id = joblib.hash(model)
    path = RESULTS_DIR / f"{model_name}.json"

    results = load_result(path)
    if results is None:
        results = {"model": model_name, "classes": CLASSES, "experiments": {}}

    experiments = results["experiments"]

    if experiment_id not in experiments:
        scaler = model.named_steps.get("scaler")

        experiments[experiment_id] = {
            "parameters": classifier.get_params(deep=False),
            "scaler": type(scaler).__name__ if scaler is not None else None,
            "folds": {}
        }

    folds = experiments[experiment_id]["folds"]
    scores = {f"test_{name}": [] for name in SCORING}

    for train_idx, val_idx in split.cv.split():
        fold_key = str(split.meta_train["fold"].iloc[val_idx[0]])

        if fold_key in folds:
            print("Fold", fold_key, "loaded")

        else:
            start = perf_counter()
            fitted_model = train_model(
                clone(model),
                split.X_train.iloc[train_idx],
                split.y_train.iloc[train_idx],
            )
            fit_seconds = perf_counter() - start

            predicted = fitted_model.predict(split.X_train.iloc[val_idx])
            evaluation = evaluate_predictions(split.y_train.iloc[val_idx], predicted)

            folds[fold_key] = {
                "fit_seconds": fit_seconds,
                **evaluation
            }

            save_result(path, results)
            print("Fold", fold_key, "trained")


        for name in SCORING:
            scores[f"test_{name}"].append(folds[fold_key]["metrics"][name])

    return summarize_results(scores)


def train_model(model, X_train, y_train):
    model.fit(X_train, y_train)

    return model
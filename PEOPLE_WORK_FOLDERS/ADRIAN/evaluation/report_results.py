import json
from pathlib import Path
from statistics import mean, pstdev
from tempfile import NamedTemporaryFile

import joblib
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import cross_val_predict

from .metrics import CLASSES, SCORING
from .save_results import load_result, save_result
from train import FOLDS, HERE

SUMMARY_DIR = HERE / "output" / "training" / "summary"


def ranking_row(result):
    folds = [result["folds"][str(i)]["metrics"] for i in FOLDS]
    row = {
        "experiment_id": result["experiment_id"], 
        "model": result["model"],
        "scaler": result["scaler"] or "None",
        "scaler_parameters": json.dumps(result["scaler_parameters"], sort_keys=True),
        "parameters": json.dumps(result["parameters"], sort_keys=True)
    }
    for metric in SCORING:
        values = [fold[metric] for fold in folds]
        row[f"{metric}_mean"] = mean(values)
        row[f"{metric}_std"] = pstdev(values)
    for i, fold in zip(FOLDS, folds):
        row[f"fold_{i}_f1_macro"] = fold["f1_macro"]
    return row


def class_table(matrix):
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    hits = np.diag(matrix)
    precision = np.divide(hits, predicted, out=np.zeros(len(CLASSES)), where=predicted != 0)
    return pd.DataFrame({
        "class": CLASSES, 
        "support": support, 
        "predicted": predicted,
        "precision": precision, 
        "recall": hits / support,
        "f1": 2 * hits / (support + predicted)
    })


def plot_confusion(matrix):
    support = matrix.sum(axis=1)
    rates = matrix / support[:, None]
    fig = Figure(figsize=(9.4, 7.4), layout="constrained")
    ax = fig.subplots()
    ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CLASSES)), labels=CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), labels=[f"{label}  (n={n})" for label, n in zip(CLASSES, support)])
    ax.set_xlabel("Patrón predicho")
    ax.set_ylabel("Patrón real")
    ax.set_title("Clasificación de defectos con validación por lotes", loc="left", fontweight="bold", pad=15)
    for i, j in np.ndindex(matrix.shape):
        if matrix[i, j]:
            rate = rates[i, j]
            label = f"{100 * rate:.1f}%" if rate >= 0.001 else "<0.1%"
            ax.text(j, i, label, ha="center", va="center",
                    color="white" if rate > 0.55 else "#17324d")
    fig.savefig(SUMMARY_DIR / "confusion_oof.png", dpi=150)


def export_selection(candidates, split):
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    rows, models = [], {}
    for model, path in candidates:
        result = load_result(path)
        key = result["experiment_id"]
        rows.append(ranking_row(result))
        models[key] = (model, result)
    ranking = pd.DataFrame(rows).sort_values(
        ["f1_macro_mean", "f1_macro_std", "experiment_id"], ascending=[False, True, True])
    ranking.to_csv(SUMMARY_DIR / "ranking.csv", index=False)
    model, best = models[ranking.iloc[0]["experiment_id"]]

    predictions = cross_val_predict(model, split.X_train, split.y_train, cv=split.cv)
    cases = split.meta_train[["origIndex", "lotName", "fold"]].copy()
    cases["actual"] = split.y_train
    cases["predicted"] = predictions
    for feature in ["extra_centroid_dist", "geom_eccentricity"]:
        cases[feature] = split.X_train[feature]
    matrices = []
    per_fold = []
    for fold in FOLDS:
        matrix = np.array(best["folds"][str(fold)]["confusion_matrix"])
        mask = cases["fold"].eq(fold)
        repeated = confusion_matrix(cases.loc[mask, "actual"], cases.loc[mask, "predicted"],
                                    labels=CLASSES)
        if not np.array_equal(matrix, repeated):
            raise ValueError(f"Validation predictions do not match the saved confusion matrix for fold {fold}.")
        matrices.append(matrix)
        per_fold.append(class_table(matrix).assign(fold=fold))
    cases.to_csv(SUMMARY_DIR / "predictions_oof.csv", index=False)
    pooled = np.sum(matrices, axis=0)
    plot_confusion(pooled)
    class_table(pooled).to_csv(SUMMARY_DIR / "classes_oof.csv", index=False)
    pd.concat(per_fold).to_csv(SUMMARY_DIR / "classes_by_fold.csv", index=False)
    pd.DataFrame(pooled, index=CLASSES, columns=CLASSES).to_csv(
        SUMMARY_DIR / "confusion_oof.csv", index_label="actual/predicted")

    save_result(
        SUMMARY_DIR / "selection.json",
        {
            "criterion": "Mean validation macro F1 across folds 1 to 4",
            "tie_break": "Lowest population standard deviation, then experiment ID",
            "model": best["model"],
            "parameters": best["parameters"],
            "scaler": best["scaler"],
            "scaler_parameters": best["scaler_parameters"],
            "experiment_id": best["experiment_id"],
            "training_signature": best["training_signature"],
            "feature_names": split.X_train.columns.tolist(),
            "classes": CLASSES,
            "folds": list(FOLDS),
            "f1_macro_mean": float(ranking.iloc[0]["f1_macro_mean"]),
            "sklearn_version": sklearn.__version__,
            "candidates": len(ranking),
        },
    )
    print(ranking.groupby("model", sort=False).head(1)[
        ["model", "scaler", "f1_macro_mean", "f1_macro_std", "recall_macro_mean"]].to_string(
            index=False, 
            header=["Model", "Preprocessor", "Mean macro F1", "Macro F1 SD", "Mean macro recall"]))
    print("Selection saved to", SUMMARY_DIR / "selection.json")



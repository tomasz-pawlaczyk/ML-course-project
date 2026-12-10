"""
Step 3 of the binary task: compares classification algorithms with a small hyperparameter grid each.
Settings are chosen by PR AUC (threshold-free) in 4-fold cross-validation on folds 1-4; fold 0 is not used.
Saves results after every model, so an interrupted run continues where it stopped (use --fresh to start over).

author: Tomasz Pawlaczyk
"""

import os
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer, precision_score
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "code" / "data_preprocessing"))
from wafer_load_and_scale import load_split, make_pipeline  # noqa: E402
from binary_metrics import evaluate_binary, metrics_table  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TABLE_FILE = OUTPUT_DIR / "step3_model_comparison.csv"
SCORES_FILE = OUTPUT_DIR / "step3_oof_scores.npz"
LOG_FILE = OUTPUT_DIR / "step3_model_comparison_log.txt"
RANDOM_STATE = 42

# (model, grid, parallel jobs); models that use all cores themselves get 1,
# the RBF approximation gets 2 because each job holds a large transformed copy of the data
MODELS = {
    "Naive Bayes": (GaussianNB(),
                    {"model__var_smoothing": [1e-9, 1e-6, 1e-3]}, -1),
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"model__C": [0.01, 0.1, 1, 10]}, -1),
    "Linear SVM": (LinearSVC(dual=False),
                   {"model__C": [0.01, 0.1, 1]}, -1),
    "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                      {"model__max_depth": [5, 10, 20, None],
                       "model__min_samples_leaf": [1, 20, 100]}, -1),
    "Gradient Boosting": (HistGradientBoostingClassifier(max_iter=300, random_state=RANDOM_STATE),
                          {"model__learning_rate": [0.05, 0.1],
                           "model__max_leaf_nodes": [31, 63]}, 1),
    # exact RBF SVM is too slow for ~136k wafers, so the kernel is approximated with Nystroem
    "SVM RBF (Nystroem)": (Pipeline([("rbf", Nystroem(n_components=1000, random_state=RANDOM_STATE)),
                                     ("svm", LinearSVC(dual=False))]),
                           {"model__rbf__gamma": [0.01, 0.05],
                            "model__svm__C": [0.1, 1]}, 2),
    "KNN": (KNeighborsClassifier(),
            {"model__n_neighbors": [15, 51, 101]}, -1),
    "Random Forest": (RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
                      {"model__max_depth": [20, None],
                       "model__min_samples_leaf": [1, 5]}, 1),
}

# remove names from this list to skip models
MODELS_TO_RUN = list(MODELS)

SCORING = {"pr_auc": "average_precision",
           "f2": make_scorer(fbeta_score, beta=2, zero_division=0),
           "recall": "recall",
           "precision": make_scorer(precision_score, zero_division=0)}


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


def scores_of(pipe, X, y, cv, n_jobs):
    """Out-of-fold scores: probability of a defect, or the SVM decision value if there is no probability."""
    if hasattr(pipe, "predict_proba"):
        try:
            return cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=n_jobs)[:, 1], 0.5
        except AttributeError:
            pass
    return cross_val_predict(pipe, X, y, cv=cv, method="decision_function", n_jobs=n_jobs), 0.0


def load_previous(n_wafers):
    """Results of models finished in an earlier, interrupted run."""
    if "--fresh" in sys.argv or not (TABLE_FILE.exists() and SCORES_FILE.exists()):
        return [], {}
    table = pd.read_csv(TABLE_FILE)
    saved = np.load(SCORES_FILE)
    if len(saved["y"]) != n_wafers:
        print("[info] saved results come from different data, starting over")
        return [], {}
    rows = [r for r in table.to_dict("records") if r["model"] in saved.files]
    return rows, {r["model"]: saved[r["model"]] for r in rows}


def save(summary, oof_scores, y, meta):
    pd.DataFrame(summary).to_csv(TABLE_FILE, index=False)
    # wafer ids are kept so later steps can link scores back to wafers, lots and defect types
    np.savez(SCORES_FILE, y=y.to_numpy(), failure_type=meta["failureType"].to_numpy(),
             orig_index=meta["origIndex"].to_numpy(), lot=meta["lotName"].to_numpy().astype(str),
             **oof_scores)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    sys.stdout = Tee(LOG_FILE)
    print(f"\n===== run started {datetime.now():%Y-%m-%d %H:%M} =====")

    split = load_split("binary")
    X, y = split.X_train, split.y_train
    print(f"Training wafers (folds 1-4): {len(y):,}, features: {X.shape[1]}, defect share: {y.mean():.1%}\n")

    summary, oof_scores = load_previous(len(y))
    if summary:
        print(f"[resume] already done: {', '.join(r['model'] for r in summary)}\n")

    for name in MODELS_TO_RUN:
        if name in oof_scores:
            continue
        model, grid, n_jobs = MODELS[name]
        n_configs = int(np.prod([len(v) for v in grid.values()]))
        print(f"[{datetime.now():%H:%M}] {name}: {n_configs} settings x 4 folds ...", flush=True)
        start = time.time()

        search = GridSearchCV(make_pipeline(model), grid, cv=split.cv, scoring=SCORING,
                              refit=False, n_jobs=n_jobs)
        search.fit(X, y)
        res = pd.DataFrame(search.cv_results_)
        best = res.loc[res["rank_test_pr_auc"].idxmin()]

        # the winning setting is rerun once to keep its out-of-fold scores for step 5
        pipe = make_pipeline(model).set_params(**best["params"])
        scores, threshold = scores_of(pipe, X, y, split.cv, n_jobs)
        oof_scores[name] = scores

        minutes = (time.time() - start) / 60
        summary.append({
            "model": name,
            "best settings": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in best["params"].items()),
            "PR_AUC": best["mean_test_pr_auc"], "PR_AUC_std": best["std_test_pr_auc"],
            "F2@default": best["mean_test_f2"], "F2_std": best["std_test_f2"],
            "recall@default": best["mean_test_recall"],
            "precision@default": best["mean_test_precision"],
            "default threshold": threshold,
            "minutes": minutes,
        })
        save(summary, oof_scores, y, split.meta_train)
        print(f"    best: {summary[-1]['best settings']}  PR AUC {best['mean_test_pr_auc']:.3f} "
              f"(+/- {best['std_test_pr_auc']:.3f})  [{minutes:.1f} min, saved]", flush=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    table = pd.DataFrame(summary).sort_values("PR_AUC", ascending=False)
    print("\nCross-validation results, mean of 4 folds (sorted by PR AUC):")
    print(table.drop(columns="default threshold").round(3).to_string(index=False))

    oof_metrics = {r["model"]: evaluate_binary(y, (oof_scores[r["model"]] >= r["default threshold"]).astype(int),
                                               oof_scores[r["model"]])
                   for r in table.to_dict("records")}
    print("\nOut-of-fold metrics of each best model at the default threshold:")
    print(metrics_table(oof_metrics).round(3).to_string())
    print(f"\n[{datetime.now():%H:%M}] saved table, scores and log to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

"""
Step 4 of the binary task: tests four ways of handling the 85/15 class imbalance (none, class weights,
undersampling, SMOTE) for Gradient Boosting and Logistic Regression. Only training folds are changed;
validation folds keep the real proportions. Hypothesis: balancing shifts the scores, not the ranking (PR AUC).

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
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import fbeta_score, make_scorer, precision_recall_curve, precision_score
from sklearn.model_selection import GridSearchCV, cross_val_predict

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "code" / "data_preprocessing"))
from wafer_load_and_scale import load_split, make_pipeline  # noqa: E402
from binary_metrics import evaluate_binary, metrics_table  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
TABLE_FILE = OUTPUT_DIR / "step4_class_imbalance.csv"
FOLDS_FILE = OUTPUT_DIR / "step4_per_fold.csv"
SCORES_FILE = OUTPUT_DIR / "step4_oof_scores.npz"
LOG_FILE = OUTPUT_DIR / "step4_class_imbalance_log.txt"
RANDOM_STATE = 42
N_FOLDS = 4

# grids extended past the edge where the step 3 winners were found;
# early stopping lets a smaller learning rate use more boosting rounds
MODELS = {
    "Gradient Boosting": (
        lambda: HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, random_state=RANDOM_STATE),
        {"model__learning_rate": [0.02, 0.05, 0.1], "model__max_leaf_nodes": [63, 127]}, 1),
    "Logistic Regression": (
        lambda: LogisticRegression(max_iter=5000),
        {"model__C": [1, 10, 100, 1000]}, -1),
}

# class weights change the model, the two samplers change the training data (inside the pipeline only)
STRATEGIES = {
    "none": (None, None),
    "class weights": ("balanced", None),
    "undersampling": (None, lambda: RandomUnderSampler(random_state=RANDOM_STATE)),
    "SMOTE": (None, lambda: SMOTE(random_state=RANDOM_STATE)),
}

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


def build(model_name, strategy):
    make_model, _, _ = MODELS[model_name]
    class_weight, make_sampler = STRATEGIES[strategy]
    model = make_model()
    if class_weight:
        model.set_params(class_weight=class_weight)
    return make_pipeline(model, sampler=make_sampler() if make_sampler else None)


def best_f2_threshold(y, scores):
    """Threshold with the highest F2 on the out-of-fold scores (optimistic, only to compare strategies)."""
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    i = int(np.argmax(f2[:-1]))
    return thresholds[i], f2[i], recall[i], precision[i]


def load_previous(n_wafers):
    """Results of runs finished earlier, so an interrupted run continues (use --fresh to start over)."""
    if "--fresh" in sys.argv or not all(f.exists() for f in (TABLE_FILE, FOLDS_FILE, SCORES_FILE)):
        return [], [], {}
    saved = np.load(SCORES_FILE)
    if len(saved["y"]) != n_wafers:
        print("[info] saved results come from different data, starting over")
        return [], [], {}
    summary = [r for r in pd.read_csv(TABLE_FILE).to_dict("records") if r["run"] in saved.files]
    done = {r["run"] for r in summary}
    folds = [r for r in pd.read_csv(FOLDS_FILE).to_dict("records") if r["run"] in done]
    return summary, folds, {run: saved[run] for run in done}


def save(summary, folds, oof_scores, y, meta):
    pd.DataFrame(summary).to_csv(TABLE_FILE, index=False)
    pd.DataFrame(folds).to_csv(FOLDS_FILE, index=False)
    np.savez(SCORES_FILE, y=y.to_numpy(), failure_type=meta["failureType"].to_numpy(),
             orig_index=meta["origIndex"].to_numpy(), lot=meta["lotName"].to_numpy().astype(str),
             **oof_scores)


def paired_vs_none(folds):
    """Per-fold difference to the "none" strategy of the same model: same folds, so differences are paired."""
    table = pd.DataFrame(folds)
    rows = []
    for model, part in table.groupby("model", sort=False):
        base = part[part["strategy"] == "none"].set_index("fold")
        for strategy, other in part.groupby("strategy", sort=False):
            if strategy == "none" or base.empty:
                continue
            diff = other.set_index("fold")[["PR_AUC", "F2", "recall", "precision"]] - base[["PR_AUC", "F2", "recall", "precision"]]
            rows.append({"model": model, "strategy": strategy,
                         "dPR_AUC mean": diff["PR_AUC"].mean(), "dPR_AUC min": diff["PR_AUC"].min(),
                         "dPR_AUC max": diff["PR_AUC"].max(),
                         "folds better": f"{int((diff['PR_AUC'] > 0).sum())}/{len(diff)}",
                         "dF2@0.5": diff["F2"].mean(), "drecall@0.5": diff["recall"].mean(),
                         "dprecision@0.5": diff["precision"].mean()})
    return pd.DataFrame(rows)


def plot(summary, folds, oof_scores, y):
    table, per_fold = pd.DataFrame(summary), pd.DataFrame(folds)
    colors = {"none": "#4C72B0", "class weights": "#DD8452", "undersampling": "#55A868", "SMOTE": "#C44E52"}
    models = list(dict.fromkeys(table["model"]))

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    width = 0.2
    for i, strategy in enumerate(STRATEGIES):
        part = table[table["strategy"] == strategy].set_index("model").reindex(models)
        x = np.arange(len(models)) + (i - 1.5) * width
        axes[0].bar(x, part["PR_AUC"], width, color=colors[strategy], label=strategy)
        points = per_fold[per_fold["strategy"] == strategy]
        for j, model in enumerate(models):
            values = points[points["model"] == model]["PR_AUC"]
            axes[0].plot(np.full(len(values), x[j]), values, "k.", ms=4)
        for j, model in enumerate(models):
            row = table[(table["model"] == model) & (table["strategy"] == strategy)]
            if row.empty:
                continue
            marker = "o" if j == 0 else "s"
            axes[1].plot(row["recall@0.5"], row["precision@0.5"], marker, color=colors[strategy], ms=9, mec="k")
            axes[1].plot(row["recall@best"], row["precision@best"], marker, color=colors[strategy], ms=9,
                         mfc="none", mew=2)
    axes[0].set_xticks(np.arange(len(models)), models)
    axes[0].set_ylim(max(0.0, table["PR_AUC"].min() - 0.02), 1.0)
    axes[0].set_ylabel("PR AUC (bars = mean, dots = single folds)")
    axes[0].set_title("Ranking quality per strategy")
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    axes[1].set_title("Filled = threshold 0.5, empty = best-F2 threshold\n(circle = Gradient Boosting, square = Logistic Regression)",
                      fontsize=10)
    axes[1].grid(alpha=0.3)

    for strategy in STRATEGIES:
        run = f"{models[0]} | {strategy}"
        if run in oof_scores:
            precision, recall, _ = precision_recall_curve(y, oof_scores[run])
            axes[2].plot(recall, precision, color=colors[strategy], label=strategy)
    axes[2].set_xlim(0.8, 1.0)
    axes[2].set_ylim(0.8, 1.0)
    axes[2].set_xlabel("recall")
    axes[2].set_ylabel("precision")
    axes[2].set_title(f"{models[0]}: precision-recall curves (zoom)")
    axes[2].grid(alpha=0.3)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step4_class_imbalance.png", dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    sys.stdout = Tee(LOG_FILE)
    print(f"\n===== run started {datetime.now():%Y-%m-%d %H:%M} =====")

    split = load_split("binary")
    X, y = split.X_train, split.y_train
    print(f"Training wafers (folds 1-4): {len(y):,}, features: {X.shape[1]}, defect share: {y.mean():.1%}\n")

    summary, folds, oof_scores = load_previous(len(y))
    if summary:
        print(f"[resume] already done: {', '.join(r['run'] for r in summary)}\n")

    for model_name, (_, grid, n_jobs) in MODELS.items():
        for strategy in STRATEGIES:
            run = f"{model_name} | {strategy}"
            if run in oof_scores:
                continue
            n_configs = int(np.prod([len(v) for v in grid.values()]))
            print(f"[{datetime.now():%H:%M}] {run}: {n_configs} settings x {N_FOLDS} folds ...", flush=True)
            start = time.time()

            search = GridSearchCV(build(model_name, strategy), grid, cv=split.cv, scoring=SCORING,
                                  refit=False, n_jobs=n_jobs)
            search.fit(X, y)
            res = pd.DataFrame(search.cv_results_)
            best = res.loc[res["rank_test_pr_auc"].idxmin()]

            # per-fold values of the winning setting, for paired comparisons later
            for k in range(N_FOLDS):
                folds.append({"run": run, "model": model_name, "strategy": strategy, "fold": k,
                              "PR_AUC": best[f"split{k}_test_pr_auc"], "F2": best[f"split{k}_test_f2"],
                              "recall": best[f"split{k}_test_recall"],
                              "precision": best[f"split{k}_test_precision"]})

            pipe = build(model_name, strategy).set_params(**best["params"])
            scores = cross_val_predict(pipe, X, y, cv=split.cv, method="predict_proba", n_jobs=n_jobs)[:, 1]
            oof_scores[run] = scores
            threshold, f2, recall, precision = best_f2_threshold(y, scores)

            minutes = (time.time() - start) / 60
            summary.append({
                "run": run, "model": model_name, "strategy": strategy,
                "best settings": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in best["params"].items()),
                "PR_AUC": best["mean_test_pr_auc"], "PR_AUC_std": best["std_test_pr_auc"],
                "F2@0.5": best["mean_test_f2"], "recall@0.5": best["mean_test_recall"],
                "precision@0.5": best["mean_test_precision"],
                "best threshold": threshold, "F2@best": f2, "recall@best": recall, "precision@best": precision,
                "minutes": minutes,
            })
            save(summary, folds, oof_scores, y, split.meta_train)
            print(f"    best: {summary[-1]['best settings']}  PR AUC {best['mean_test_pr_auc']:.4f} "
                  f"(+/- {best['std_test_pr_auc']:.4f})  F2@0.5 {best['mean_test_f2']:.3f}  "
                  f"best threshold {threshold:.3f}  [{minutes:.1f} min, saved]", flush=True)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 50)
    table = pd.DataFrame(summary)
    print("\nCross-validation results, mean of 4 folds (@0.5 = default threshold; "
          "@best = best-F2 threshold on out-of-fold scores, optimistic):")
    print(table.drop(columns="run").round(4).to_string(index=False))

    print("\nPaired difference to 'none' on the same folds (positive = strategy better):")
    print(paired_vs_none(folds).round(4).to_string(index=False))

    oof_metrics = {r["run"]: evaluate_binary(y, (oof_scores[r["run"]] >= 0.5).astype(int), oof_scores[r["run"]])
                   for r in summary}
    print("\nOut-of-fold metrics at threshold 0.5:")
    print(metrics_table(oof_metrics).round(3).to_string())

    plot(summary, folds, oof_scores, y)
    print(f"\n[{datetime.now():%H:%M}] saved tables, scores, figure and log to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

"""
Step 7 of the binary task: the one-time final test on fold 0. Gradient Boosting (no rebalancing) with the
settings from step 4 is trained on folds 1-4 and evaluated on fold 0 with the thresholds from step 5.
Logistic Regression is tested the same way as a linear reference. Uncertainty: bootstrap over lots of fold 0.

author: Tomasz Pawlaczyk
"""

import ast
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "code" / "data_preprocessing"))
from wafer_load_and_scale import load_split, make_pipeline  # noqa: E402
from binary_metrics import evaluate_binary, metrics_table  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
STEP4_TABLE = OUTPUT_DIR / "step4_class_imbalance.csv"
STEP4_SCORES = OUTPUT_DIR / "step4_oof_scores.npz"
STEP5_THRESHOLDS = OUTPUT_DIR / "step5_thresholds.json"
LOG_FILE = OUTPUT_DIR / "step7_final_test_log.txt"
RANDOM_STATE = 42
N_BOOTSTRAP = 1000

MAIN_RUN, REFERENCE_RUN = "Gradient Boosting | none", "Logistic Regression | none"
MODELS = {
    MAIN_RUN: lambda: HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, random_state=RANDOM_STATE),
    REFERENCE_RUN: lambda: LogisticRegression(max_iter=5000),
}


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


def settings_from_step4(run):
    """Best settings of a run, read from the step 4 table, e.g. "learning_rate=0.02, max_leaf_nodes=63"."""
    row = pd.read_csv(STEP4_TABLE).set_index("run").loc[run]
    params = {}
    for item in row["best settings"].split(", "):
        key, value = item.split("=")
        params[f"model__{key}"] = ast.literal_eval(value)
    return params, float(row["best threshold"])


def bootstrap_by_lot(y, scores, threshold, lots):
    """95% intervals: lots of fold 0 are drawn with replacement, so wafers of one lot stay together."""
    rng = np.random.default_rng(RANDOM_STATE)
    unique, index = np.unique(lots, return_inverse=True)
    members = [np.where(index == i)[0] for i in range(len(unique))]
    rows = []
    for _ in range(N_BOOTSTRAP):
        sample = np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))])
        m = evaluate_binary(y[sample], (scores[sample] >= threshold).astype(int), scores[sample])
        rows.append({k: m[k] for k in ("F2", "recall", "precision", "specificity", "MCC", "PR_AUC")})
    table = pd.DataFrame(rows)
    return pd.DataFrame({"2.5%": table.quantile(0.025), "97.5%": table.quantile(0.975)})


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    sys.stdout = Tee(LOG_FILE)
    print(f"\n===== run started {datetime.now():%Y-%m-%d %H:%M} =====")

    split = load_split("binary")
    print(f"Training: folds 1-4, {len(split.y_train):,} wafers | final test: fold 0, {len(split.y_test):,} wafers, "
          f"defect share {split.y_test.mean():.1%}\n")

    with open(STEP5_THRESHOLDS) as f:
        gb_thresholds = {k: v for k, v in json.load(f).items() if k != "model"}
    oof = np.load(STEP4_SCORES, allow_pickle=True)

    test_scores, all_results, cv_results = {}, {}, {}
    for run, make_model in MODELS.items():
        params, best_threshold = settings_from_step4(run)
        thresholds = gb_thresholds if run == MAIN_RUN else {"default 0.5": 0.5, "max F2": best_threshold}
        print(f"[{datetime.now():%H:%M}] training {run} with {params} ...", flush=True)

        pipe = make_pipeline(make_model()).set_params(**params).fit(split.X_train, split.y_train)
        scores = pipe.predict_proba(split.X_test)[:, 1]
        test_scores[run] = scores
        if run == MAIN_RUN:
            # kept for step 8 (feature importance on fold 0)
            joblib.dump(pipe, OUTPUT_DIR / "step7_final_model.pkl")

        for name, t in thresholds.items():
            label = f"{run.split(' |')[0]} | {name} (t={t:.3f})"
            all_results[label] = evaluate_binary(split.y_test, (scores >= t).astype(int), scores)
            cv_results[label] = evaluate_binary(oof["y"], (oof[run] >= t).astype(int), oof[run])

    pd.set_option("display.width", 250)
    test_table = metrics_table(all_results)
    print("\nFinal test on fold 0:")
    print(test_table.round(3).to_string())

    # the same thresholds on the cross-validation scores; a small gap means the model generalizes to new lots
    columns = ["F2", "recall", "precision", "specificity", "MCC", "PR_AUC"]
    gap = test_table[columns] - metrics_table(cv_results)[columns]
    print("\nFold 0 minus cross-validation (folds 1-4), same thresholds (negative = worse on the test):")
    print(gap.round(4).to_string())

    main_t = gb_thresholds["max F2"]
    y_test, gb = split.y_test.to_numpy(), test_scores[MAIN_RUN]
    lots = split.meta_test["lotName"].to_numpy()
    print(f"\n95% intervals for {MAIN_RUN}, threshold {main_t:.3f} "
          f"(bootstrap over {len(np.unique(lots))} lots, {N_BOOTSTRAP} repeats):")
    print(bootstrap_by_lot(y_test, gb, main_t, lots).round(4).to_string())

    types = split.meta_test["failureType"].to_numpy()
    per_type = pd.DataFrame({
        "wafers in test": pd.Series(types).value_counts(),
        "test @0.5": {c: (gb[types == c] >= 0.5).mean() for c in np.unique(types)},
        f"test @{main_t:.3f}": {c: (gb[types == c] >= main_t).mean() for c in np.unique(types)},
        f"CV @{main_t:.3f}": {c: (oof[MAIN_RUN][oof["failure_type"] == c] >= main_t).mean()
                              for c in np.unique(types)},
    }).sort_values(f"test @{main_t:.3f}", ascending=False)
    print("\nShare flagged as defect per true type, Gradient Boosting (for 'none' = false alarm rate):")
    print(per_type.round(3).to_string())

    # figure: PR curves test vs CV, confusion matrix, recall per type
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"width_ratios": [1.2, 0.8, 1.2]})
    ax = axes[0]
    for run, color in ((MAIN_RUN, "#4C72B0"), (REFERENCE_RUN, "#C44E52")):
        name = run.split(" |")[0]
        p, r, _ = precision_recall_curve(y_test, test_scores[run])
        ax.plot(r, p, color=color, label=f"{name}, fold 0 (PR AUC {average_precision_score(y_test, test_scores[run]):.3f})")
        p, r, _ = precision_recall_curve(oof["y"], oof[run])
        ax.plot(r, p, color=color, ls=":", label=f"{name}, folds 1-4 CV")
    for name, t in gb_thresholds.items():
        m = evaluate_binary(y_test, (gb >= t).astype(int))
        ax.plot(m["recall"], m["precision"], "o", ms=8, mec="k", label=f"GB fold 0, t={t:.3f} ({name})")
    ax.set_xlim(0.8, 1.0)
    ax.set_ylim(0.8, 1.0)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("Precision-recall: final test vs cross-validation")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(alpha=0.3)

    ax = axes[1]
    m = all_results[next(k for k in all_results if k.startswith("Gradient Boosting | max F2"))]
    matrix = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    ax.imshow(matrix, cmap="Blues", norm=matplotlib.colors.LogNorm())
    for (i, j), value in np.ndenumerate(matrix):
        share = value / matrix[i].sum()
        ax.text(j, i, f"{value:,}\n({share:.1%} of row)", ha="center", va="center",
                color="white" if i == j else "black", fontsize=10)
    ax.set_xticks([0, 1], ["predicted none", "predicted defect"])
    ax.set_yticks([0, 1], ["true none", "true defect"])
    ax.set_title(f"Gradient Boosting on fold 0, t={main_t:.3f}")

    ax = axes[2]
    shown = per_type.drop(index="none")
    x = np.arange(len(shown))
    for i, col in enumerate(shown.columns[1:]):
        ax.bar(x + (i - 1) * 0.27, shown[col], 0.27, label=col)
    ax.set_xticks(x, [f"{c}\n({n})" for c, n in zip(shown.index, shown["wafers in test"])], fontsize=8)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("recall")
    ax.set_title("Recall per true defect type, Gradient Boosting")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step7_final_test.png", dpi=150)
    plt.close(fig)

    test_table.to_csv(OUTPUT_DIR / "step7_final_test.csv")
    per_type.to_csv(OUTPUT_DIR / "step7_recall_per_type.csv")
    np.savez(OUTPUT_DIR / "step7_test_scores.npz", y=y_test, failure_type=types, lot=lots.astype(str),
             orig_index=split.meta_test["origIndex"].to_numpy(), **test_scores)
    print(f"\n[{datetime.now():%H:%M}] saved tables, test scores, final model and figure to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

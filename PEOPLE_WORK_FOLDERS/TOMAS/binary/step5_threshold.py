"""
Step 5 of the binary task: chooses the decision threshold of Gradient Boosting (no rebalancing) on its
out-of-fold scores from step 4. Two rules: maximum F2, and the highest threshold that keeps recall >= 0.95.
Honesty check: the threshold is chosen on 3 folds and evaluated on the 4th. Fold 0 is still not used.

author: Tomasz Pawlaczyk
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "code" / "data_preprocessing"))
from wafer_load_and_scale import load_split  # noqa: E402
from binary_metrics import evaluate_binary, metrics_table  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
SCORES_FILE = OUTPUT_DIR / "step4_oof_scores.npz"
RUN = "Gradient Boosting | none"
TARGET_RECALL = 0.95
PLATEAU = 0.005          # thresholds whose F2 is within this distance of the best count as "equally good"


def threshold_max_f2(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f2[:-1]))])


def threshold_min_recall(y, scores, target=TARGET_RECALL):
    """Highest threshold (= fewest false alarms) that still finds at least `target` of the defects."""
    _, recall, thresholds = precision_recall_curve(y, scores)
    ok = np.where(recall[:-1] >= target)[0]
    return float(thresholds[ok.max()])


RULES = {"max F2": threshold_max_f2, f"recall >= {TARGET_RECALL}": threshold_min_recall}


def curves(y, scores, grid):
    """F2, recall and precision for every threshold in the grid."""
    rows = []
    for t in grid:
        m = evaluate_binary(y, (scores >= t).astype(int))
        rows.append({"threshold": t, "F2": m["F2"], "recall": m["recall"], "precision": m["precision"]})
    return pd.DataFrame(rows)


def main():
    data = np.load(SCORES_FILE, allow_pickle=True)
    y, scores, types = data["y"], data[RUN], data["failure_type"]

    # fold numbers are not in the scores file, so they are taken from the shared split (same wafer order)
    meta = load_split("binary").meta_train
    if not np.array_equal(meta["origIndex"].to_numpy(), data["orig_index"]):
        raise SystemExit("[error] wafer order differs from step 4, rerun step 4 first")
    fold = meta["fold"].to_numpy()
    print(f"Model: {RUN}, out-of-fold scores of {len(y):,} wafers (folds 1-4)\n")

    # 1. thresholds chosen on all four folds together
    thresholds = {"default 0.5": 0.5, **{name: rule(y, scores) for name, rule in RULES.items()}}
    results = {f"{name} (t={t:.3f})": evaluate_binary(y, (scores >= t).astype(int), scores)
               for name, t in thresholds.items()}
    print("Metrics on folds 1-4 for each threshold (chosen on the same data, slightly optimistic):")
    print(metrics_table(results).round(3).to_string())

    # 2. how flat the F2 curve is around its maximum: a wide plateau means the choice is not fragile
    grid = np.round(np.arange(0.01, 0.991, 0.01), 2)
    curve = curves(y, scores, grid)
    best_f2 = curve["F2"].max()
    plateau = curve[curve["F2"] >= best_f2 - PLATEAU]["threshold"]
    print(f"\nF2 stays within {PLATEAU} of its maximum ({best_f2:.3f}) for thresholds "
          f"{plateau.min():.2f}-{plateau.max():.2f}")

    # 3. honesty check: choose the threshold on 3 folds, evaluate it on the 4th
    rows = []
    for k in np.unique(fold):
        tr, va = fold != k, fold == k
        for name, rule in RULES.items():
            t = rule(y[tr], scores[tr])
            held_out = evaluate_binary(y[va], (scores[va] >= t).astype(int))
            best_here = evaluate_binary(y[va], (scores[va] >= rule(y[va], scores[va])).astype(int))
            rows.append({"rule": name, "held-out fold": int(k), "threshold": t,
                         "F2": held_out["F2"], "recall": held_out["recall"], "precision": held_out["precision"],
                         "F2 if tuned on this fold": best_here["F2"]})
    honest = pd.DataFrame(rows)
    honest["F2 lost"] = honest["F2 if tuned on this fold"] - honest["F2"]
    print("\nThreshold chosen on 3 folds, evaluated on the 4th:")
    print(honest.round(4).to_string(index=False))
    print("\nMean over the 4 held-out folds:")
    print(honest.groupby("rule", sort=False)[["threshold", "F2", "recall", "precision", "F2 lost"]]
          .agg(["mean", "std"]).round(4).to_string())

    # 4. which defect types the lower threshold recovers (binary error analysis, the model does not know types)
    per_type = pd.DataFrame({name: {c: (scores[types == c] >= t).mean() for c in np.unique(types)}
                             for name, t in thresholds.items()})
    per_type.insert(0, "wafers", pd.Series(types).value_counts())
    per_type = per_type.sort_values(list(thresholds)[0], ascending=False)
    print("\nShare of wafers flagged as defect, per true type (for 'none' = false alarm rate):")
    print(per_type.round(3).to_string())

    # figure: metrics vs threshold, per-fold F2 curves, recall per type
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax = axes[0]
    for col, color in (("F2", "black"), ("recall", "#DD8452"), ("precision", "#4C72B0")):
        ax.plot(curve["threshold"], curve[col], color=color, label=col)
    ax.axvspan(plateau.min(), plateau.max(), color="grey", alpha=0.15, label=f"F2 within {PLATEAU} of max")
    for (name, t), ls in zip(thresholds.items(), (":", "--", "-.")):
        ax.axvline(t, color="grey", ls=ls, label=f"{name}: {t:.3f}")
    ax.set_ylim(0.8, 1.0)
    ax.set_xlabel("threshold (score above it = defect)")
    ax.set_title("Metrics vs threshold (folds 1-4 together)")
    ax.legend(fontsize=8, loc="lower center")
    ax.grid(alpha=0.3)

    ax = axes[1]
    for k in np.unique(fold):
        c = curves(y[fold == k], scores[fold == k], grid)
        ax.plot(c["threshold"], c["F2"], label=f"validation fold {k}")
    ax.axvline(thresholds["max F2"], color="grey", ls="--")
    ax.set_ylim(0.88, 0.96)
    ax.set_xlabel("threshold")
    ax.set_ylabel("F2")
    ax.set_title("F2 vs threshold in each fold separately")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[2]
    shown = per_type.drop(index="none")
    x = np.arange(len(shown))
    for i, name in enumerate(thresholds):
        ax.bar(x + (i - 1) * 0.27, shown[name], 0.27, label=name)
    ax.set_xticks(x, [f"{c}\n({n})" for c, n in zip(shown.index, shown["wafers"])], fontsize=8)
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("recall")
    ax.set_title("Recall per true defect type for each threshold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step5_threshold.png", dpi=150)
    plt.close(fig)

    honest.to_csv(OUTPUT_DIR / "step5_threshold_held_out.csv", index=False)
    per_type.to_csv(OUTPUT_DIR / "step5_recall_per_type.csv")
    with open(OUTPUT_DIR / "step5_thresholds.json", "w") as f:
        json.dump({"model": RUN, **thresholds}, f, indent=2)
    print(f"\nSaved thresholds (for the final test in step 7), tables and figure to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

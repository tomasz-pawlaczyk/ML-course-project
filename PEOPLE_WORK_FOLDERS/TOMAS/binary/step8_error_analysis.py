"""
Step 8 of the binary task: error analysis of the final model on fold 0 (no training, nothing is tuned here).
Feature importance by permutation, errors versus wafer size and defect amount, errors per lot,
and wafer-map galleries: suspicious lots, confident mistakes and an overview figure for the paper.

author: Tomasz Pawlaczyk
"""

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
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.append(str(ROOT / "code" / "data_preprocessing"))
from wafer_load_and_scale import FILES, PREFIXES, TEST_FOLD, feature_columns  # noqa: E402

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
MAPS_DIR = OUTPUT_DIR / "step8_maps"
LOG_FILE = OUTPUT_DIR / "step8_error_analysis_log.txt"
RUN = "Gradient Boosting | none"
RANDOM_STATE = 42

# lots that looked suspicious in earlier steps (fold 0 test and folds 1-4 cross-validation)
LOTS_TO_INSPECT = ["lot18041", "lot15569"]
N_TOP_ERROR_LOTS = 5          # lots of fold 0 with the most errors, shown as galleries too
CONFIDENT_MISS = 0.02         # defect wafers scored at or below this: the model is sure there is nothing
CONFIDENT_ALARM = 0.9         # normal wafers scored at or above this: the model is sure there is a defect
N_REPEATS = 5                 # permutation repeats per feature
TYPE_ORDER = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Random", "Scratch", "Near-full"]

# 0 = no die, 1 = good die, 2 = defective die
WAFER_CMAP = ListedColormap(["white", "#D9D9D9", "#B2182B"])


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


def meaning(feature):
    """Short plain-language description of a feature column."""
    zones = {"top": "top edge zone", "bottom": "bottom edge zone", "left": "left edge zone", "right": "right edge zone"}
    if feature.startswith("dens_inner_"):
        return f"defective share, inner cell {feature[-4:]}"
    if feature.startswith("dens_"):
        return f"defective share, {zones[feature[5:]]}"
    if feature.startswith("radon_mean_"):
        return f"Radon profile mean, point {int(feature[-2:])}/20"
    if feature.startswith("radon_std_"):
        return f"Radon profile spread over angles, point {int(feature[-2:])}/20"
    return {"geom_area": "size of the largest defect cluster",
            "geom_perimeter": "outline length of the largest cluster",
            "geom_major_axis": "length of the largest cluster",
            "geom_minor_axis": "width of the largest cluster",
            "geom_eccentricity": "elongation of the largest cluster",
            "geom_solidity": "compactness of the largest cluster",
            "extra_centroid_dist": "distance of defects' centre from wafer centre",
            "extra_region_density": "number of separate defect clusters per die"}.get(feature, "")


def load_data():
    """Fold 0 with features and maps, scores of the final model, and maps + scores of the lots to inspect."""
    df = pd.read_pickle(FILES["binary"])
    test = df[df["fold"] == TEST_FOLD].reset_index(drop=True)

    scores = np.load(OUTPUT_DIR / "step7_test_scores.npz", allow_pickle=True)
    if not np.array_equal(scores["orig_index"], test["origIndex"].to_numpy()):
        raise SystemExit("[error] wafer order differs from step 7, rerun step 7 first")
    test["score"] = scores[RUN]

    # scores for wafers of folds 1-4 come from cross-validation (each from a model that did not see it)
    oof = np.load(OUTPUT_DIR / "step4_oof_scores.npz", allow_pickle=True)
    cv_score = pd.Series(oof[RUN], index=oof["orig_index"])
    cv = df[df["fold"] != TEST_FOLD]
    cv = cv[cv["lotName"].isin(LOTS_TO_INSPECT)].copy()
    cv["score"] = cv["origIndex"].map(cv_score)

    for frame in (test, cv):
        frame["dies"] = [int((m > 0).sum()) for m in frame["waferMap"]]
        frame["defect_share"] = [float((m == 2).sum()) / max(int((m > 0).sum()), 1) for m in frame["waferMap"]]
    return test, cv


def gallery(rows, title, path, threshold, ncols=8):
    """Grid of wafer maps; red frame = model wrong, green frame = model right."""
    rows = rows.reset_index(drop=True)
    if rows.empty:
        print(f"[info] nothing to draw for {path.name}")
        return
    nrows = max(1, int(np.ceil(len(rows) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.9, nrows * 2.15 + 0.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for i, r in rows.iterrows():
        ax = axes.ravel()[i]
        ax.imshow(r["waferMap"], cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
        wrong = (r["score"] >= threshold) != bool(r["isPattern"])
        ax.set_title(f"{r['failureType']}\nscore {r['score']:.3f}", fontsize=8,
                     color="#B2182B" if wrong else "black")
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_edgecolor("#B2182B" if wrong else "#2CA02C")
            side.set_linewidth(2.5)
    fig.suptitle(f"{title}\n(grey = good die, red = defective die; frame: red = model wrong, green = right; "
                 f"threshold {threshold:.3f})", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def overview(test, threshold, path):
    """For each defect type 3 detected and 3 missed wafers; last row: normal wafers, correct and false alarms."""
    rng = np.random.default_rng(RANDOM_STATE)
    caught = test["score"] >= threshold
    types = [t for t in TYPE_ORDER if t in set(test["failureType"])] + ["none"]
    fig, axes = plt.subplots(len(types), 6, figsize=(11, 1.95 * len(types)))
    for row, t in enumerate(types):
        of_type = test["failureType"] == t
        groups = (of_type & ~caught, of_type & caught) if t == "none" else (of_type & caught, of_type & ~caught)
        for half, mask in enumerate(groups):
            idx = np.flatnonzero(mask.to_numpy())
            pick = rng.choice(idx, min(3, len(idx)), replace=False) if len(idx) else []
            for k in range(3):
                ax = axes[row, half * 3 + k]
                ax.set_xticks([])
                ax.set_yticks([])
                if k < len(pick):
                    r = test.iloc[pick[k]]
                    ax.imshow(r["waferMap"], cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
                    ax.set_title(f"score {r['score']:.2f}", fontsize=7)
                else:
                    ax.axis("off")
        recall = caught[of_type].mean()
        label = f"none\n(alarm rate {recall:.1%})" if t == "none" else f"{t}\n(recall {recall:.2f})"
        axes[row, 0].set_ylabel(label, fontsize=9)
    fig.text(0.28, 0.995, "defect types: detected  |  none: correctly passed", ha="center", va="top", fontsize=10)
    fig.text(0.75, 0.995, "defect types: missed  |  none: false alarm", ha="center", va="top", fontsize=10,
             color="#B2182B")
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    MAPS_DIR.mkdir(exist_ok=True)
    sys.stdout = Tee(LOG_FILE)
    print(f"\n===== run started {datetime.now():%Y-%m-%d %H:%M} =====")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)

    with open(OUTPUT_DIR / "step5_thresholds.json") as f:
        threshold = json.load(f)["max F2"]
    test, cv_lots = load_data()
    y = test["isPattern"].astype(int).to_numpy()
    caught = (test["score"] >= threshold).to_numpy()
    test["outcome"] = np.select([(y == 1) & caught, (y == 1) & ~caught, (y == 0) & caught],
                                ["TP (found)", "FN (missed)", "FP (false alarm)"], "TN (passed)")
    print(f"Fold 0: {len(test):,} wafers, threshold {threshold:.3f}")
    print(test["outcome"].value_counts().to_string(), "\n")

    # 1. permutation importance: how much PR AUC drops when one feature (or one group) is shuffled
    print(f"[{datetime.now():%H:%M}] permutation importance ({N_REPEATS} repeats per feature) ...", flush=True)
    model = joblib.load(OUTPUT_DIR / "step7_final_model.pkl")
    features = feature_columns(test)
    X = test[features]
    base = average_precision_score(y, model.predict_proba(X)[:, 1])
    result = permutation_importance(model, X, y, scoring="average_precision", n_repeats=N_REPEATS,
                                    random_state=RANDOM_STATE, n_jobs=1)
    importance = pd.DataFrame({"feature": features, "meaning": [meaning(f) for f in features],
                               "PR_AUC drop": result.importances_mean, "std": result.importances_std})
    importance = importance.sort_values("PR_AUC drop", ascending=False)
    print(f"PR AUC of the final model on fold 0: {base:.4f}. Top 15 features (drop in PR AUC when shuffled):")
    print(importance.head(15).round(4).to_string(index=False))

    # shuffling a whole group at once shows what the group carries together (correlated features hide each other)
    rng = np.random.default_rng(RANDOM_STATE)
    group_rows = []
    for group, prefix in PREFIXES.items():
        cols = [c for c in features if c.startswith(prefix)]
        drops = []
        for _ in range(N_REPEATS):
            shuffled = X.copy()
            shuffled[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(base - average_precision_score(y, model.predict_proba(shuffled)[:, 1]))
        group_rows.append({"group": group, "features": len(cols), "PR_AUC drop": np.mean(drops),
                           "sum of single-feature drops": importance[importance["feature"].isin(cols)]["PR_AUC drop"].sum()})
    groups = pd.DataFrame(group_rows).sort_values("PR_AUC drop", ascending=False)
    print("\nWhole group shuffled at once:")
    print(groups.round(4).to_string(index=False))

    # 2. errors versus how much of the wafer is defective and how many dies it has
    defects = test[y == 1]
    share_bins = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.0]
    by_share = defects.groupby(pd.cut(defects["defect_share"], share_bins), observed=True).agg(
        wafers=("score", "size"), recall=("score", lambda s: (s >= threshold).mean()))
    print("\nDefect wafers: recall by share of defective dies on the wafer:")
    print(by_share.round(3).to_string())

    die_bins = [0, 300, 600, 1000, 2000, 5000, 100000]
    by_dies = test.groupby(pd.cut(test["dies"], die_bins), observed=True).apply(
        lambda g: pd.Series({"wafers": len(g),
                             "recall": (g.loc[g["isPattern"] == 1, "score"] >= threshold).mean(),
                             "false alarm rate": (g.loc[g["isPattern"] == 0, "score"] >= threshold).mean()}),
        include_groups=False)
    print("\nAll wafers: results by wafer size (number of dies on the map):")
    print(by_dies.round(3).to_string())

    none = test[y == 0]
    none_bins = [0, 0.01, 0.02, 0.05, 0.1, 1.0]
    by_none = none.groupby(pd.cut(none["defect_share"], none_bins, include_lowest=True), observed=True).agg(
        wafers=("score", "size"), false_alarm_rate=("score", lambda s: (s >= threshold).mean()))
    print("\nNormal wafers: false alarm rate by share of defective dies:")
    print(by_none.round(3).to_string())

    compare = defects.assign(found=defects["score"] >= threshold).groupby(["failureType", "found"])[
        ["defect_share", "geom_area", "geom_eccentricity", "extra_region_density"]].median().unstack("found")
    print("\nMedian feature values of found vs missed defect wafers, per type "
          "(geom_area = size of largest defect cluster, geom_eccentricity = its elongation, "
          "extra_region_density = separate clusters per die):")
    print(compare.round(4).to_string())

    # 3. errors per lot
    test["error"] = test["outcome"].isin(["FN (missed)", "FP (false alarm)"])
    lots = test.groupby("lotName").agg(wafers=("error", "size"), errors=("error", "sum"),
                                       missed=("outcome", lambda s: (s == "FN (missed)").sum()),
                                       false_alarms=("outcome", lambda s: (s == "FP (false alarm)").sum()),
                                       labels=("failureType", lambda s: ", ".join(f"{k} {v}" for k, v in s.value_counts().items())))
    lots = lots.sort_values("errors", ascending=False)
    top = lots.head(int(len(lots) * 0.05))
    print(f"\nErrors: {int(lots['errors'].sum())} in {int((lots['errors'] > 0).sum())} of {len(lots)} lots; "
          f"top 5% of lots hold {top['errors'].sum() / lots['errors'].sum():.0%} of them. Lots with most errors:")
    print(lots.head(10).to_string())

    # 4. confident mistakes: the model is sure, the label says the opposite
    confident = test[((y == 1) & (test["score"] <= CONFIDENT_MISS)) | ((y == 0) & (test["score"] >= CONFIDENT_ALARM))]
    print(f"\nConfident mistakes: {int(((y == 1) & (test['score'] <= CONFIDENT_MISS)).sum())} defect wafers with "
          f"score <= {CONFIDENT_MISS}, {int(((y == 0) & (test['score'] >= CONFIDENT_ALARM)).sum())} normal wafers "
          f"with score >= {CONFIDENT_ALARM}")
    print(confident.groupby("failureType").agg(wafers=("score", "size"), lots=("lotName", "nunique"),
                                               median_defect_share=("defect_share", "median")).to_string())

    # 5. wafer-map galleries
    print(f"\n[{datetime.now():%H:%M}] drawing wafer maps ...", flush=True)
    for lot in LOTS_TO_INSPECT:
        source = test if lot in set(test["lotName"]) else cv_lots
        rows = source[source["lotName"] == lot]
        if rows.empty:
            print(f"[info] {lot} not found, skipped")
            continue
        where = "fold 0 test" if source is test else "folds 1-4, cross-validation scores"
        gallery(rows, f"{lot} ({where}): {len(rows)} wafers", MAPS_DIR / f"lot_{lot}.png", threshold)
    for lot in lots.index[:N_TOP_ERROR_LOTS]:
        if lot not in LOTS_TO_INSPECT:
            gallery(test[test["lotName"] == lot], f"{lot} (fold 0): one of the lots with most errors",
                    MAPS_DIR / f"lot_{lot}.png", threshold)

    misses = test[(y == 1) & (test["score"] <= CONFIDENT_MISS)].sort_values(["failureType", "score"])
    gallery(misses, f"Defect wafers the model is sure are normal (score <= {CONFIDENT_MISS}), fold 0",
            MAPS_DIR / "confident_misses.png", threshold, ncols=10)
    alarms = test[(y == 0) & (test["score"] >= CONFIDENT_ALARM)].sort_values("score", ascending=False)
    gallery(alarms, f"Normal-labeled wafers the model is sure are defective (score >= {CONFIDENT_ALARM}), fold 0",
            MAPS_DIR / "confident_false_alarms.png", threshold, ncols=10)
    scratches = test[(test["failureType"] == "Scratch") & (test["score"] < threshold)].sort_values("score")
    gallery(scratches.head(40), "Missed Scratch wafers (lowest scores first), fold 0",
            MAPS_DIR / "missed_scratch.png", threshold, ncols=10)
    overview(test, threshold, OUTPUT_DIR / "step8_overview_maps.png")

    # 6. summary figure: importance, recall vs defect share, recall vs wafer size
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    top_features = importance.head(15).iloc[::-1]
    colors = {p: c for p, c in zip(PREFIXES.values(), ("#4C72B0", "#DD8452", "#55A868", "#C44E52"))}
    axes[0].barh(top_features["feature"], top_features["PR_AUC drop"], xerr=top_features["std"],
                 color=[colors[next(p for p in colors if f.startswith(p))] for f in top_features["feature"]])
    axes[0].set_xlabel("drop in PR AUC when the feature is shuffled")
    axes[0].set_title("Most important single features (fold 0)")
    axes[0].legend(handles=[Patch(color=colors[p], label=n) for n, p in PREFIXES.items()], fontsize=8,
                   loc="lower right")
    axes[0].tick_params(axis="y", labelsize=8)

    labels = [f"{iv.left:.0%}-{iv.right:.0%}\n(n={n})" for iv, n in zip(by_share.index, by_share["wafers"])]
    axes[1].bar(labels, by_share["recall"], color="#4C72B0")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_xlabel("share of defective dies on the wafer")
    axes[1].set_ylabel("recall")
    axes[1].set_title("Defect wafers: found share vs amount of defects")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(alpha=0.3, axis="y")

    labels = [f"{iv.left}-{iv.right}\n(n={int(n)})" for iv, n in zip(by_dies.index, by_dies["wafers"])]
    x = np.arange(len(labels))
    axes[2].bar(x - 0.2, by_dies["recall"], 0.4, label="recall (defect wafers)", color="#4C72B0")
    ax2 = axes[2].twinx()
    ax2.bar(x + 0.2, by_dies["false alarm rate"], 0.4, label="false alarm rate (normal wafers)", color="#C44E52")
    axes[2].set_xticks(x, labels, fontsize=8)
    axes[2].set_ylim(0, 1.02)
    ax2.set_ylim(0, max(0.1, by_dies["false alarm rate"].max() * 1.3))
    axes[2].set_ylabel("recall")
    ax2.set_ylabel("false alarm rate")
    axes[2].set_xlabel("dies on the wafer map")
    axes[2].set_title("Results vs wafer size")
    handles = [Patch(color="#4C72B0", label="recall (defect wafers, left axis)"),
               Patch(color="#C44E52", label="false alarm rate (normal wafers, right axis)")]
    axes[2].legend(handles=handles, loc="upper center", fontsize=8, bbox_to_anchor=(0.5, -0.17), ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "step8_error_analysis.png", dpi=150)
    plt.close(fig)

    importance.to_csv(OUTPUT_DIR / "step8_feature_importance.csv", index=False)
    groups.to_csv(OUTPUT_DIR / "step8_group_importance.csv", index=False)
    lots.to_csv(OUTPUT_DIR / "step8_errors_per_lot.csv")
    confident.drop(columns=["waferMap"] + features).to_csv(OUTPUT_DIR / "step8_confident_mistakes.csv", index=False)
    print(f"\n[{datetime.now():%H:%M}] saved tables and figures to {OUTPUT_DIR}, wafer maps to {MAPS_DIR}")


if __name__ == "__main__":
    main()

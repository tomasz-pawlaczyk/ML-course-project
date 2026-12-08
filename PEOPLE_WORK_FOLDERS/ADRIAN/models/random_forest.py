import sys
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from train import run_family
from wafer_load_and_scale import make_pipeline


def configurations():
    grids = [
        {"n_estimators": [100, 300], "class_weight": [None, "balanced_subsample"]},
        {"n_estimators": [160], "class_weight": ["balanced_subsample"],
         "max_features": ["log2", "sqrt", 0.25], "min_samples_leaf": [1, 2]},
        {"n_estimators": [160], "class_weight": ["balanced_subsample"],
         "max_features": ["sqrt"], "max_depth": [16, 24]},
        {"n_estimators": [160], "class_weight": ["balanced_subsample"],
         "max_features": ["sqrt"], "criterion": ["entropy"]},
    ]
    grids.extend([
        {"n_estimators": [160], "min_samples_leaf": [2, 3, 4], "criterion": ["entropy"],
         "class_weight": ["balanced_subsample"]},
        {"n_estimators": [160], "min_samples_leaf": [3, 4], "class_weight": ["balanced_subsample"]},
        {"n_estimators": [300], "min_samples_leaf": [2, 3], "class_weight": ["balanced_subsample"]},
        {"n_estimators": [160], "min_samples_leaf": [2], "class_weight": [None, "balanced"]},
    ])
    grids.append({"n_estimators": [160], "min_samples_leaf": [1, 2],
                  "max_features": [0.4, 0.6], "class_weight": ["balanced_subsample"]})
    for params in ParameterGrid(grids):
        forest = RandomForestClassifier(random_state=42, n_jobs=4, **params)
        yield make_pipeline(forest, scaler=None)


def main():
    run_family(configurations())


if __name__ == "__main__":
    main()

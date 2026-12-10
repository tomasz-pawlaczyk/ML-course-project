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
        {"n_estimators": 100},
        {"n_estimators": 100, "class_weight": "balanced_subsample"},
        {"n_estimators": 160, "class_weight": "balanced_subsample"},
        {"n_estimators": 160, "class_weight": "balanced_subsample", "min_samples_leaf": 2},
        {"n_estimators": 160, "class_weight": "balanced_subsample", "min_samples_leaf": 2,
         "max_features": 0.4},
    ]  
    for params in grids:
        forest = RandomForestClassifier(random_state=42, n_jobs=4, **params)
        yield make_pipeline(forest, scaler=None)


def main():
    run_family(configurations())


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import ParameterGrid

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from train import run_family
from wafer_load_and_scale import make_pipeline


def configurations():
    grids = [
        {},
        {"max_depth": 12, "min_samples_leaf": 5},
        {"max_depth": 12, "min_samples_leaf": 5, "criterion": "entropy"},
        {"min_samples_leaf": 3, "criterion": "entropy"},
        {"min_samples_leaf": 3, "criterion": "entropy", "ccp_alpha": 0.0005},
    ]
    for params in grids:
        yield make_pipeline(DecisionTreeClassifier(random_state=42, **params), scaler=None)


def main():
    run_family(configurations())


if __name__ == "__main__":
    main()
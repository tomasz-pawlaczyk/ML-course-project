import sys
from pathlib import Path

from sklearn.dummy import DummyClassifier

ROOT = Path(__file__).resolve().parents[3]
TRAIN_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "code" / "data_preprocessing"))
sys.path.insert(0, str(TRAIN_DIR))

from train import run_family
from wafer_load_and_scale import make_pipeline


def configurations():
    for strategy in ("most_frequent", "stratified", "uniform"):
        yield make_pipeline(DummyClassifier(strategy=strategy, random_state=42), scaler=None)


def main():
    run_family(configurations())


if __name__ == "__main__":
    main()